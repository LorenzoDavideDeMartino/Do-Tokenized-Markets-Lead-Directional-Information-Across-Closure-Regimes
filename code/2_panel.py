"""Stage 2: build the panel of closure windows.

One row per token and per weekend. For each Friday, the closure is split into
three windows, in New York time:

    X_ext    Friday 16:00 -> 20:00   extended session, a conventional venue still quotes
    X_we     Friday 20:00 -> Sunday 18:00   no conventional venue quotes the share
    X_sun    Sunday 18:00 -> 20:00   CME index futures have reopened

The pure weekend window ends at 18:00 on Sunday because CME futures reopen then:
from that moment a conventional venue prices market risk again. Separating X_ext
from X_we matters because tokenized venues derive their off-hours prices from the
US extended sessions, so during those hours the token relays information rather
than producing it.

The target is the reopening gap of the underlying share, Monday open over Friday
close. Mondays with earnings or an ex-dividend date are flagged: their gap is
mechanical rather than informational.

Output: resultats/panel.csv
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (RAW, PROCESSED, RESULTS, NY, UNDERLYING, CRYPTO_LINKED,
                    FRI_CLOSE_RTH, FRI_CLOSE_EXT, SUN_CME_OPEN, HALF_DAY_FRIDAYS)

# Hourly candles (Bybit and Yahoo) are stamped with the time they open: the
# candle stamped 20:00 closes at 21:00. The price at time t is therefore the
# close of the candle that ends at t, i.e. the one stamped t - 1 hour.
BAR = pd.Timedelta(hours=1)

os.makedirs(RESULTS, exist_ok=True)

MIN_TRADES_PER_WINDOW = 20     # below this, the window has no usable price


# ---------------------------------------------------------------- tokens
def load_token(sym: str) -> pd.DataFrame | None:
    """Minute bars if they exist, hourly candles otherwise."""
    for path, source in ((f"{PROCESSED}/minute_{sym}.csv", "minute"),
                         (f"{RAW}/bybit_{sym}_60.csv", "hourly")):
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["ts"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(NY)
            if "trades" not in df.columns:
                df["trades"] = np.nan
            df.attrs["source"] = source
            return df.sort_values("ts")
    return None


def last_trade_at(df: pd.DataFrame, when: pd.Timestamp):
    """Last bar with trades that has closed by `when`, or None."""
    seg = df[(df["ts"] + BAR <= when) & (df["volume"] > 0)]
    return None if seg.empty else seg.iloc[-1]


def window_stats(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    seg = df[(df["ts"] >= start) & (df["ts"] + BAR <= end)]    # bars wholly inside
    active = seg[seg["volume"] > 0]
    if active.empty:
        return {"n_bars": 0, "n_trades": 0, "volume": 0.0, "realized_vol": np.nan}
    r = np.log(active["close"]).diff().dropna()
    return {
        "n_bars": len(active),
        "n_trades": float(active["trades"].sum()) if active["trades"].notna().any() else np.nan,
        "volume": float(active["volume"].sum()),
        "realized_vol": float(r.std()) if len(r) > 2 else np.nan,
    }


def token_return(df: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    a, b = last_trade_at(df, t0), last_trade_at(df, t1)
    if a is None or b is None or a["close"] <= 0:
        return np.nan
    return float(b["close"]) / float(a["close"]) - 1


# ---------------------------------------------------------------- controls
def load_control(name: str) -> pd.DataFrame | None:
    path = f"{RAW}/ctrl_{name}_60.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(NY)
    df = df.rename(columns={"Close": "close", "Volume": "volume"})
    return df.sort_values("ts")


def load_usdt_kraken() -> pd.DataFrame | None:
    """USDT/USD from Kraken: 30 days only, used to cross-check the Yahoo series."""
    for path in (f"{RAW}/kraken_USDTZUSD_60.csv", f"{RAW}/kraken_USDTUSD_60.csv"):
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["ts"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(NY)
            return df.sort_values("ts")
    return None


def control_return(df: pd.DataFrame | None, t0, t1) -> float:
    if df is None:
        return np.nan
    a = df[df["ts"] + BAR <= t0]
    b = df[df["ts"] + BAR <= t1]
    if a.empty or b.empty:
        return np.nan
    p0, p1 = float(a.iloc[-1]["close"]), float(b.iloc[-1]["close"])
    return p1 / p0 - 1 if p0 > 0 else np.nan


# ---------------------------------------------------------------- underlying
def load_underlying(sym: str) -> pd.DataFrame | None:
    path = f"{RAW}/ref_{sym}_1d.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.set_index("date").sort_index()


def load_events() -> pd.DataFrame:
    path = f"{RAW}/events.csv"
    if not os.path.exists(path):
        return pd.DataFrame(columns=["symbol", "type", "date"])
    ev = pd.read_csv(path)
    ev["date"] = pd.to_datetime(ev["date"]).dt.normalize()
    return ev


# ---------------------------------------------------------------- panel
def build(sym: str, events: pd.DataFrame, controls: dict) -> pd.DataFrame:
    tok = load_token(sym)
    und = load_underlying(UNDERLYING[sym])
    if tok is None or und is None:
        return pd.DataFrame()

    fridays = sorted({t.date() for t in tok["ts"] if t.dayofweek == 4})
    rows = []
    for fri in fridays:
        fri_close = pd.Timestamp(f"{fri} {FRI_CLOSE_RTH}:00", tz=NY)
        fri_ext_close = pd.Timestamp(f"{fri} {FRI_CLOSE_EXT}:00", tz=NY)
        # Built from the calendar date, not by adding hours, so that the
        # boundaries stay at 18:00 and 20:00 on daylight-saving weekends.
        sunday = (pd.Timestamp(fri) + pd.Timedelta(days=2)).date()
        sun_cme_open = pd.Timestamp(f"{sunday} {SUN_CME_OPEN}:00", tz=NY)
        sun_end = pd.Timestamp(f"{sunday} {FRI_CLOSE_EXT}:00", tz=NY)

        pure = window_stats(tok, fri_ext_close, sun_cme_open)
        if pure["n_bars"] < 3:
            continue
        if not np.isnan(pure["n_trades"]) and pure["n_trades"] < MIN_TRADES_PER_WINDOW:
            continue

        fri_day = pd.Timestamp(fri)
        if fri_day not in und.index:
            continue
        later = und.index[und.index > fri_day]
        if len(later) == 0 or (later[0] - fri_day).days > 5:
            continue
        reopen = later[0]

        sym_events = events[events["symbol"] == UNDERLYING[sym]]

        rows.append({
            "series": sym,
            "underlying": UNDERLYING[sym],
            "crypto_linked": sym in CRYPTO_LINKED,
            "friday": str(fri),
            "reopen_date": reopen.strftime("%Y-%m-%d"),
            "source": tok.attrs.get("source", "?"),

            # signal, split by window
            "X_ext": token_return(tok, fri_close, fri_ext_close),
            "X_we": token_return(tok, fri_ext_close, sun_cme_open),
            "X_sun": token_return(tok, sun_cme_open, sun_end),
            "X_total": token_return(tok, fri_close, sun_end),

            # target
            "gap": float(und.loc[reopen, "Open"]) / float(und.loc[fri_day, "Close"]) - 1,
            "intraday": float(und.loc[reopen, "Close"]) / float(und.loc[reopen, "Open"]) - 1,

            # controls
            "btc_we": control_return(controls.get("BTC-USD"), fri_ext_close, sun_cme_open),
            "usdt_we": control_return(controls.get("USDT"), fri_ext_close, sun_cme_open),
            "usdt_we_kraken": control_return(controls.get("USDT_KRAKEN"), fri_ext_close, sun_cme_open),
            "es_sun": control_return(controls.get("ESF"), sun_cme_open, sun_end),
            "nq_sun": control_return(controls.get("NQF"), sun_cme_open, sun_end),

            # liquidity and data quality
            "n_bars_we": pure["n_bars"],
            "n_trades_we": pure["n_trades"],
            "volume_we": pure["volume"],
            "rv_we": pure["realized_vol"],
            "monday_event": bool((sym_events["date"] == reopen).any()),
            "half_day_friday": str(fri) in HALF_DAY_FRIDAYS,
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== 2_panel ===")
    events = load_events()
    controls = {
        "BTC-USD": load_control("BTC-USD"),
        "ESF": load_control("ESF"),
        "NQF": load_control("NQF"),
        "USDT": load_control("USDT-USD"),       # main source, two years of hourly data
        "USDT_KRAKEN": load_usdt_kraken(),      # cross-check only
    }
    for name, df in controls.items():
        if df is None:
            print(f"  control {name:12s}: MISSING")
        else:
            print(f"  control {name:12s}: {len(df):6d} bars, "
                  f"{df['ts'].min():%Y-%m-%d} -> {df['ts'].max():%Y-%m-%d}")

    parts = []
    for sym in UNDERLYING:
        p = build(sym, events, controls)
        if p.empty:
            print(f"  {sym:12s} no window")
            continue
        parts.append(p)
        print(f"  {sym:12s} {len(p):3d} windows, {p['source'].iloc[0]} data")

    if not parts:
        print("\nNo data. Run code/1_collecte.py first.")
        return

    panel = pd.concat(parts, ignore_index=True)
    panel.to_csv(f"{RESULTS}/panel.csv", index=False)

    print(f"\n{len(panel)} observations, {panel['friday'].nunique()} weekends, "
          f"{panel['series'].nunique()} tokens")
    print(f"{int(panel['monday_event'].sum())} with a corporate event on the reopening day "
          f"(excluded from the main tests)")

    print("\nControl coverage:")
    for c in ["btc_we", "usdt_we", "es_sun", "nq_sun"]:
        n = int(panel[c].notna().sum())
        share = n / len(panel)
        warning = "" if share >= 0.9 else "   <-- INSUFFICIENT COVERAGE"
        print(f"  {c:9s} {n:4d}/{len(panel)} ({100*share:5.1f} %){warning}")

    print("\nUSDT cross-check, Yahoo (main source) against Kraken:")
    both = panel.dropna(subset=["usdt_we", "usdt_we_kraken"]).drop_duplicates("friday")
    if len(both) < 3:
        print(f"  not possible: only {len(both)} weekend(s) covered by both sources")
    else:
        diff = (both["usdt_we"] - both["usdt_we_kraken"]).abs()
        corr = both["usdt_we"].corr(both["usdt_we_kraken"])
        print(f"  common weekends        {len(both)}")
        print(f"  mean absolute gap      {100*diff.mean():.4f} %")
        print(f"  max absolute gap       {100*diff.max():.4f} %")
        print(f"  correlation            {corr:.3f}" if pd.notna(corr) else
              "  correlation            undefined (no variation)")

    print(f"\nWritten: {RESULTS}/panel.csv")


if __name__ == "__main__":
    main()
