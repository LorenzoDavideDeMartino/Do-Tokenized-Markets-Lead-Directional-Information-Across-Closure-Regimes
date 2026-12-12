"""Stage 1: download the data.

Modes
    python code/1_collecte.py discover   check which tokens Bybit's public archive holds
    python code/1_collecte.py klines     hourly candles from Bybit and Kraken (fast)
    python code/1_collecte.py refs       underlying shares (daily, and hourly with extended
                                         hours), futures, Bitcoin, USDT, events
    python code/1_collecte.py ticks      Bybit tick data, aggregated to minutes (slow)
    python code/1_collecte.py all        everything, in that order
    python code/1_collecte.py daily      daily top-up: Kraken only keeps 30 days hourly

Every mode merges with what is already on disk and drops duplicates, so it can
be re-run safely. No API key is needed.

Parts of this file were written with the help of Claude (Anthropic), at the
author's request, then reviewed and run by the author. See the declaration of
tools in the appendix of the paper.
"""

from __future__ import annotations

import gzip
import io
import os
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from config import (RAW, PROCESSED, UNDERLYING, TOKENS, KRAKEN_XSTOCKS,
                    KRAKEN_OTHER, REFS_DAILY, REFS_HOURLY)

for folder in (RAW, PROCESSED):
    os.makedirs(folder, exist_ok=True)

TIMEOUT = 60
PAUSE = 0.35          # seconds between requests, to stay polite with public servers

BYBIT_PUBLIC = "https://public.bybit.com/spot"
BYBIT_API = "https://api.bybit.com/v5/market"
KRAKEN_API = "https://api.kraken.com/0/public"


def log(msg: str = "") -> None:
    print(msg, flush=True)


def utc(ts) -> str:
    return pd.to_datetime(ts, unit="s", utc=True).strftime("%Y-%m-%d %H:%M")


def to_unix_seconds(ts: pd.Series) -> pd.Series:
    """Unix seconds, whatever the internal resolution of the timestamps.

    pandas 2 may store datetimes at second rather than nanosecond resolution.
    Casting to integers and dividing by 10**9 then returns 1, which reads as
    1 January 1970. Subtracting the epoch avoids the problem.
    """
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ts = pd.to_datetime(ts, utc=True)
    return ((ts - epoch) // pd.Timedelta(seconds=1)).astype("int64")


def save(df: pd.DataFrame, path: str, key: str = "time") -> int:
    """Merge with the existing file, drop duplicates, sort, write."""
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df = df.drop_duplicates(subset=[key]).sort_values(key)
    df.to_csv(path, index=False)
    return len(df)


# ======================================================================
# A. Bybit public archive: tick data
# ======================================================================
def parse_listing(text: str) -> tuple[list[str], list[str]]:
    """Extract (directories, files) from a directory listing.

    Servers format links differently ("AAPLXUSDT/", "/spot/AAPLXUSDT/", or
    S3-style XML), so every link is collected and only its last path segment
    is kept.
    """
    links = re.findall(r'href=["\']([^"\']+)["\']', text)
    links += re.findall(r"<Key>([^<>]+)</Key>", text)
    links += re.findall(r"<Prefix>([^<>]+)</Prefix>", text)

    dirs, files = set(), set()
    for link in links:
        link = link.split("?")[0]
        segments = [s for s in link.split("/") if s]
        if not segments:
            continue
        last = segments[-1]
        if last.endswith(".csv.gz"):
            files.add(last)
            if len(segments) >= 2:
                dirs.add(segments[-2])
        elif link.endswith("/") or "." not in last:
            dirs.add(last)
    return sorted(dirs), sorted(files)


def fetch(url: str) -> str:
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def bybit_list_symbols(verbose: bool = False) -> list[str]:
    """Trading pairs listed in the public archive."""
    attempts = [
        f"{BYBIT_PUBLIC}/",
        "https://public.bybit.com/?delimiter=/&prefix=spot/",
        "https://public.bybit.com/spot/?delimiter=/",
    ]
    last_response = ""
    for url in attempts:
        try:
            last_response = fetch(url)
        except Exception as exc:
            if verbose:
                log(f"    {url} -> {str(exc)[:60]}")
            continue
        dirs, _ = parse_listing(last_response)
        pairs = [d for d in dirs if re.match(r"^[A-Z0-9.]{2,12}USDT$", d)]
        if pairs:
            if verbose:
                log(f"    listing read from {url}")
            return sorted(pairs)
    if verbose and last_response:
        log("    No pair recognised. Start of the server response:")
        log("    " + last_response[:300].replace("\n", " "))
    return []


def bybit_list_files(symbol: str) -> list[str]:
    attempts = [
        f"{BYBIT_PUBLIC}/{symbol}/",
        f"https://public.bybit.com/?delimiter=/&prefix=spot/{symbol}/",
    ]
    for url in attempts:
        try:
            _, files = parse_listing(fetch(url))
        except Exception:
            continue
        if files:
            return files
    return []


def find_column(columns, *candidates) -> str | None:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    for c in columns:                       # partial match as a fallback
        for cand in candidates:
            if cand in c.lower():
                return c
    return None


def bybit_parse_ticks(blob: bytes) -> pd.DataFrame:
    """Read a Bybit trade file without assuming exact column names."""
    with gzip.open(io.BytesIO(blob), "rt") as fh:
        df = pd.read_csv(fh)
    tcol = find_column(df.columns, "timestamp", "time", "ts")
    pcol = find_column(df.columns, "price")
    qcol = find_column(df.columns, "size", "qty", "volume", "amount")
    if not all([tcol, pcol, qcol]):
        raise RuntimeError(f"unexpected columns: {list(df.columns)}")

    t = pd.to_numeric(df[tcol], errors="coerce")
    unit = "ms" if t.max() > 1e12 else "s"     # Bybit files use either unit
    return pd.DataFrame({
        "ts": pd.to_datetime(t, unit=unit, utc=True),
        "price": pd.to_numeric(df[pcol], errors="coerce"),
        "qty": pd.to_numeric(df[qcol], errors="coerce"),
    }).dropna()


def bybit_aggregate_minute(ticks: pd.DataFrame) -> pd.DataFrame:
    """One-minute bars that keep the number of trades.

    Non-zero volume can come from a single trade. The trade count is what
    separates an active market from one that moved once.
    """
    g = ticks.set_index("ts").groupby(pd.Grouper(freq="1min"))
    bars = g.agg(open=("price", "first"), high=("price", "max"),
                 low=("price", "min"), close=("price", "last"),
                 volume=("qty", "sum"), trades=("price", "size"))
    bars = bars.dropna(subset=["close"])
    bars["dollar_volume"] = bars["volume"] * bars["close"]
    bars = bars.reset_index()
    bars["time"] = to_unix_seconds(bars["ts"])
    return bars.drop(columns=["ts"])


def bybit_ticks(symbols: list[str] | None = None, max_files: int | None = None) -> None:
    symbols = symbols or TOKENS
    for sym in symbols:
        try:
            files = bybit_list_files(sym)
        except Exception as exc:
            log(f"  {sym:12s} listing unavailable: {str(exc)[:70]}")
            continue
        if not files:
            log(f"  {sym:12s} no file listed, the archive layout may have changed")
            continue
        if max_files:
            files = files[-max_files:]

        out_path = f"{PROCESSED}/minute_{sym}.csv"
        done_days = set()
        if os.path.exists(out_path):
            seen = pd.read_csv(out_path, usecols=["time"])
            done_days = set(pd.to_datetime(seen["time"], unit="s", utc=True)
                            .dt.strftime("%Y-%m-%d").unique())

        added = 0
        for f in files:
            day = re.search(r"(\d{4}-\d{2}-\d{2})", f)
            if day and day.group(1) in done_days:
                continue
            try:
                blob = requests.get(f"{BYBIT_PUBLIC}/{sym}/{f}", timeout=TIMEOUT).content
                save(bybit_aggregate_minute(bybit_parse_ticks(blob)), out_path)
                added += 1
            except Exception as exc:
                log(f"  {sym:12s} {f}: {str(exc)[:60]}")
            time.sleep(PAUSE)
        total = len(pd.read_csv(out_path)) if os.path.exists(out_path) else 0
        log(f"  {sym:12s} {added:4d} new days, {total:7d} minute bars")


# ======================================================================
# B. Hourly candles from the Bybit and Kraken APIs
# ======================================================================
def bybit_klines(symbol: str, interval: str = "60") -> pd.DataFrame:
    """Page backwards through Bybit's kline endpoint, 1000 candles at a time."""
    out, end = [], None
    for _ in range(40):
        params = {"category": "spot", "symbol": symbol, "interval": interval, "limit": 1000}
        if end:
            params["end"] = end
        rows = requests.get(f"{BYBIT_API}/kline", params=params, timeout=TIMEOUT) \
                       .json().get("result", {}).get("list", [])
        if not rows:
            break
        out.extend(rows)
        oldest = int(rows[-1][0])
        if end is not None and oldest >= end:
            break
        end = oldest - 1
        time.sleep(PAUSE)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out, columns=["ms", "open", "high", "low", "close", "volume", "turnover"])
    df["time"] = df["ms"].astype("int64") // 1000
    for c in ["open", "high", "low", "close", "volume", "turnover"]:
        df[c] = pd.to_numeric(df[c])
    return df.drop(columns=["ms"])


def kraken_ohlc(pair: str, interval: int, tokenized: bool) -> pd.DataFrame:
    params = {"pair": pair, "interval": interval}
    if tokenized:
        params["asset_class"] = "tokenized_asset"     # required for xStocks
    res = requests.get(f"{KRAKEN_API}/OHLC", params=params, timeout=TIMEOUT).json()
    if res.get("error"):
        raise RuntimeError(res["error"])
    key = [k for k in res["result"] if k != "last"][0]
    df = pd.DataFrame(res["result"][key],
                      columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    return df.apply(pd.to_numeric)


def klines_all() -> None:
    log("  Bybit, hourly candles")
    for sym in TOKENS:
        try:
            df = bybit_klines(sym)
            if df.empty:
                log(f"  {sym:12s} not on Bybit")
                continue
            n = save(df, f"{RAW}/bybit_{sym}_60.csv")
            log(f"  {sym:12s} {len(df):6d} bars, from {utc(df['time'].min())} -> {n}")
        except Exception as exc:
            log(f"  {sym:12s} FAILED: {str(exc)[:70]}")
        time.sleep(PAUSE)

    log("  Kraken, 240 then 60 minutes")
    for token in KRAKEN_XSTOCKS:
        for interval in (240, 60):
            try:
                save(kraken_ohlc(f"{token}/USD", interval, tokenized=True),
                     f"{RAW}/kraken_{token}_{interval}.csv")
            except Exception as exc:
                log(f"  {token:8s} {interval:4d} FAILED: {str(exc)[:60]}")
            time.sleep(1.1)
    for pair in KRAKEN_OTHER:
        for interval in (240, 60):
            try:
                save(kraken_ohlc(pair, interval, tokenized=False),
                     f"{RAW}/kraken_{pair}_{interval}.csv")
            except Exception as exc:
                log(f"  {pair:10s} {interval:4d} FAILED: {str(exc)[:60]}")
            time.sleep(1.1)
    log("  Kraken done")


# ======================================================================
# C. Underlying shares, controls and corporate events (Yahoo Finance)
# ======================================================================
def find_date_column(px: pd.DataFrame):
    """Locate the timestamp column by name, never by position."""
    for c in px.columns:
        if str(c).lower() in ("datetime", "date", "index"):
            return c
    for c in px.columns:
        if pd.api.types.is_datetime64_any_dtype(px[c]):
            return c
    return None


def refs_extended() -> None:
    """Hourly bars of the underlying shares, extended hours included.

    Used for stock_ext, the share's own move after Friday's close. Yahoo keeps
    730 days of hourly data and reports no volume outside regular hours, so
    the prices cannot be filtered on activity.
    """
    import yfinance as yf
    log("  Underlying shares, hourly with extended hours")
    for sym in sorted(set(UNDERLYING.values())):
        try:
            px = yf.Ticker(sym).history(period="730d", interval="1h", prepost=True)
            if px.empty:
                log(f"  {sym:6s} empty")
                continue
            px = px.reset_index()
            tcol = find_date_column(px)
            if tcol is None:
                log(f"  {sym:6s} FAILED: no date column in {list(px.columns)}")
                continue
            ts = pd.to_datetime(px[tcol], utc=True, errors="coerce")
            px = px.loc[ts.notna()].copy()
            px["time"] = to_unix_seconds(ts.dropna()).to_numpy()
            px[["time", "Open", "High", "Low", "Close", "Volume"]] \
                .to_csv(f"{RAW}/ext_{sym}_60.csv", index=False)
            log(f"  {sym:6s} {len(px):5d} hourly bars, "
                f"{pd.to_datetime(px['time'].min(), unit='s'):%Y-%m-%d} -> "
                f"{pd.to_datetime(px['time'].max(), unit='s'):%Y-%m-%d}")
        except Exception as exc:
            log(f"  {sym:6s} FAILED: {str(exc)[:60]}")
        time.sleep(0.4)


def refs() -> None:
    try:
        import yfinance as yf
    except ImportError:
        log("  yfinance missing: pip install yfinance")
        return

    log("  Underlying shares, daily")
    for sym in REFS_DAILY:
        try:
            px = yf.Ticker(sym).history(period="3y", interval="1d")
            if px.empty:
                log(f"  {sym:6s} empty")
                continue
            px = px.reset_index()
            px["date"] = pd.to_datetime(px.iloc[:, 0]).dt.strftime("%Y-%m-%d")
            px[["date", "Open", "High", "Low", "Close", "Volume"]] \
                .to_csv(f"{RAW}/ref_{sym}_1d.csv", index=False)
            log(f"  {sym:6s} {len(px):5d} days")
        except Exception as exc:
            log(f"  {sym:6s} FAILED: {str(exc)[:60]}")
        time.sleep(0.4)

    log("  Hourly controls: futures, Bitcoin, USDT")
    for sym in REFS_HOURLY:
        try:
            px = yf.Ticker(sym).history(period="730d", interval="1h")
            if px.empty:
                log(f"  {sym:8s} empty")
                continue
            px = px.reset_index()
            if isinstance(px.columns, pd.MultiIndex):
                px.columns = [c[0] if isinstance(c, tuple) else c for c in px.columns]

            tcol = find_date_column(px)
            if tcol is None:
                log(f"  {sym:8s} FAILED: no date column in {list(px.columns)}")
                continue

            ts = pd.to_datetime(px[tcol], utc=True, errors="coerce")
            px = px.loc[ts.notna()].copy()
            px["time"] = to_unix_seconds(ts.dropna()).to_numpy()

            # Refuse to write a file whose dates are clearly wrong.
            min_year = pd.to_datetime(px["time"], unit="s").dt.year.min()
            if min_year < 2000:
                log(f"  {sym:8s} FAILED: invalid timestamps (year {min_year}), column {tcol}")
                continue

            px[["time", "Open", "High", "Low", "Close", "Volume"]] \
                .to_csv(f"{RAW}/ctrl_{sym.replace('=', '')}_60.csv", index=False)
            log(f"  {sym:8s} {len(px):5d} hourly bars, "
                f"{pd.to_datetime(px['time'].min(), unit='s'):%Y-%m-%d} -> "
                f"{pd.to_datetime(px['time'].max(), unit='s'):%Y-%m-%d}")
        except Exception as exc:
            log(f"  {sym:8s} FAILED: {str(exc)[:60]}")
        time.sleep(0.4)

    refs_extended()

    log("  Corporate events: earnings and ex-dividend dates")
    rows = []
    for sym in sorted(set(UNDERLYING.values())):
        try:
            tk = yf.Ticker(sym)
            try:
                earnings = tk.get_earnings_dates(limit=24)
                if earnings is not None and len(earnings):
                    for d in pd.to_datetime(earnings.index).tz_localize(None):
                        rows.append({"symbol": sym, "type": "earnings",
                                     "date": d.strftime("%Y-%m-%d")})
            except Exception:
                pass
            dividends = tk.dividends
            if dividends is not None and len(dividends):
                for d in pd.to_datetime(dividends.index).tz_localize(None):
                    rows.append({"symbol": sym, "type": "ex_dividend",
                                 "date": d.strftime("%Y-%m-%d")})
        except Exception as exc:
            log(f"  {sym:6s} events unavailable: {str(exc)[:50]}")
        time.sleep(0.4)
    if rows:
        pd.DataFrame(rows).drop_duplicates().to_csv(f"{RAW}/events.csv", index=False)
        log(f"  {len(rows)} events saved")


# ======================================================================
def discover() -> None:
    log("Tokens of the panel found in Bybit's public archive:")
    try:
        listed = bybit_list_symbols(verbose=True)
        present = [s for s in TOKENS if s in listed]
        missing = [s for s in TOKENS if s not in listed]
        log(f"  {len(listed)} pairs in the archive, {len(present)}/{len(TOKENS)} panel tokens")
        if missing:
            log(f"  MISSING from the archive: {', '.join(missing)}")
        if present:
            files = bybit_list_files(present[0])
            log(f"  {present[0]}: {len(files)} files, from {files[0]} to {files[-1]}")
    except Exception as exc:
        log(f"  FAILED: {exc}")
        log("  If this is a network error, check access to public.bybit.com.")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    log(f"=== 1_collecte, mode {mode}, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC ===")

    if mode == "discover":
        discover()
    elif mode == "ticks":
        bybit_ticks()
    elif mode == "klines":
        klines_all()
    elif mode == "refs":
        refs()
    elif mode == "all":
        discover(); log(); klines_all(); log(); refs(); log(); bybit_ticks()
    elif mode == "daily":
        klines_all()
        bybit_ticks(max_files=5)
    else:
        log("Modes: discover | ticks | klines | refs | all | daily")
        return

    log(f"\nRaw files: {len(os.listdir(RAW))} | processed: {len(os.listdir(PROCESSED))}")


if __name__ == "__main__":
    main()
