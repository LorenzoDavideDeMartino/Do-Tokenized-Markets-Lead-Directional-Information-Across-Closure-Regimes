# Stage 2: turn the raw files into one table with one row per token and weekend.
#
# For every Friday on which a token traded, the closure of the US exchange is
# cut into windows (New York time), and the token's return is measured in each:
#
#   X_ext     Friday 16:00 -> Friday 20:00     the share still trades after hours
#   X_we      Friday 20:00 -> Sunday 18:00     the pure weekend, nothing else trades
#   X_sun     Sunday 18:00 -> Sunday 20:00     the index futures have reopened
#   X_total   Friday 16:00 -> Sunday 20:00     the three windows together
#   X_late    Sunday 20:00 -> 04:00            the night before the reopening (described only)
#   X_pre     04:00 -> 09:00                   the pre-market of the share (described only)
#
# The target is the reopening gap of the share: open of the next trading day
# divided by Friday's close, minus one. The same row also holds the public
# information known before the reopening (Bitcoin, USDT, the futures, the share
# after hours), how liquid the token was over the weekend, and the facts used
# later to exclude a row (see common.py).
#
# The ten tokens come from Bybit. The three ETF tokens (SPYx, QQQx, GLDx) come
# from Kraken and are built the same way, with venue = "Kraken". They are only
# used in a check, not in the main analysis.
#
# Reads data/brut/, writes resultats/panel.csv. Written with the help of Claude
# (Anthropic), at the author's request, then reviewed and run by the author.

import os

import pandas as pd

from config import (RAW, RESULTS, NEW_YORK, SHARE_OF_TOKEN, FUND_OF_ETF_TOKEN, PUBLIC_SERIES, LAST_FRIDAY,
                    FRIDAY_CLOSE, EXTENDED_SESSION_END, FUTURES_REOPEN, SUNDAY_EVENING_END,
                    PREMARKET_OPEN, LAST_HOUR_BEFORE_OPEN, HALF_DAY_FRIDAYS, MIN_ACTIVE_HOURS)

os.makedirs(RESULTS, exist_ok=True)

# An hourly candle is stamped with the hour at which it opens: the candle
# stamped 19:00 runs from 19:00 to 20:00. The price "at 20:00" is therefore the
# close of the last candle that has ended by 20:00.
ONE_HOUR = pd.Timedelta(hours=1)


def read_hourly(path):
    # Raw hourly files store time in Unix seconds. We convert it to New York time
    # and give the price columns the same lower-case names in every file.
    candles = pd.read_csv(path).rename(columns={"Close": "close", "Volume": "volume"})
    candles["start"] = pd.to_datetime(candles["time"], unit="s", utc=True).dt.tz_convert(NEW_YORK)
    candles["end"] = candles["start"] + ONE_HOUR
    return candles.sort_values("start")


def read_daily(share):
    prices = pd.read_csv(f"{RAW}/ref_{share}_1d.csv")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.set_index("date")


def at(day, hour):
    # A moment in New York time, for example at(friday, 16) is Friday 16:00.
    return pd.Timestamp(f"{day} {hour}:00", tz=NEW_YORK)


def price_at(candles, moment, traded_only):
    # Close of the last candle that has ended by `moment`. For the tokens we only
    # look at candles with trades, so that a price is a real trade.
    ended = candles[candles["end"] <= moment]
    if traded_only:
        ended = ended[ended["volume"] > 0]
    return ended["close"].iloc[-1]


def token_return(candles, start, end):
    return price_at(candles, end, traded_only=True) / price_at(candles, start, traded_only=True) - 1


def public_return(candles, start, end):
    # Bitcoin, USDT and the futures always trade, so no filter on trades.
    return price_at(candles, end, traded_only=False) / price_at(candles, start, traded_only=False) - 1


def hours_since_last_trade(candles, moment):
    # How old the token's price at `moment` is: 0 if the candle that ends at
    # `moment` had trades, 3 if the last trade happened three candles earlier.
    traded = candles[(candles["volume"] > 0) & (candles["end"] <= moment)]
    return (moment - traded["end"].iloc[-1]) / ONE_HOUR


def active_hours(candles, start, end):
    # Number of hourly candles with trades that lie entirely inside the window.
    inside = candles[(candles["start"] >= start) & (candles["end"] <= end)]
    return int((inside["volume"] > 0).sum())


def share_after_hours_return(share_hourly, friday):
    # The share's own move over Friday's extended session, read from Yahoo's
    # hourly bars. Start: the last bar of the regular session (stamped 15:30,
    # it ends at 16:00). End: the last after-hours bar that has ended by 20:00.
    # Yahoo reports no volume after hours, so we cannot filter on trades.
    day = share_hourly[share_hourly["start"].dt.date == friday]
    regular = day[day["start"] < at(friday, FRIDAY_CLOSE)]
    after_hours = day[(day["start"] >= at(friday, FRIDAY_CLOSE))
                      & (day["end"] <= at(friday, EXTENDED_SESSION_END))]
    return after_hours["close"].iloc[-1] / regular["close"].iloc[-1] - 1


def rows_for_token(token, share, venue, candles, events, public):
    daily = read_daily(share)
    share_hourly = read_hourly(f"{RAW}/ext_{share}_60.csv")
    event_days = set(events.loc[events["symbol"] == share, "date"])
    first_trade_day = candles.loc[candles["volume"] > 0, "start"].min().tz_localize(None).normalize()

    fridays = sorted({moment.date() for moment in candles["start"] if moment.dayofweek == 4})
    rows = []
    for friday in fridays:
        friday_day = pd.Timestamp(friday)
        sunday = friday + pd.Timedelta(days=2)

        # Skip the weekends after the data freeze, a Friday without a session
        # (Good Friday) and a Friday whose reopening day is not in the data yet.
        later_days = daily.index[daily.index > friday_day]
        if str(friday) > LAST_FRIDAY or friday_day not in daily.index or len(later_days) == 0:
            continue
        # The reopening day is the next trading day: a Monday, or a Tuesday after a holiday.
        reopen = later_days[0]

        # A pure weekend with too few traded hours gives no usable price.
        hours_traded = active_hours(candles, at(friday, EXTENDED_SESSION_END), at(sunday, FUTURES_REOPEN))
        if hours_traded < MIN_ACTIVE_HOURS:
            continue

        rows.append({
            "token": token,
            "share": share,
            "venue": venue,
            "friday": str(friday),
            "reopen_date": reopen.strftime("%Y-%m-%d"),

            # The token's return in each window
            "X_ext": token_return(candles, at(friday, FRIDAY_CLOSE), at(friday, EXTENDED_SESSION_END)),
            "X_we": token_return(candles, at(friday, EXTENDED_SESSION_END), at(sunday, FUTURES_REOPEN)),
            "X_sun": token_return(candles, at(sunday, FUTURES_REOPEN), at(sunday, SUNDAY_EVENING_END)),
            "X_total": token_return(candles, at(friday, FRIDAY_CLOSE), at(sunday, SUNDAY_EVENING_END)),
            "X_late": token_return(candles, at(sunday, SUNDAY_EVENING_END), at(reopen.date(), PREMARKET_OPEN)),
            "X_pre": token_return(candles, at(reopen.date(), PREMARKET_OPEN), at(reopen.date(), LAST_HOUR_BEFORE_OPEN)),

            # The target, and the share's move during the reopening day (to look for a reversal)
            "gap": daily.loc[reopen, "Open"] / daily.loc[friday_day, "Close"] - 1,
            "open_to_close": daily.loc[reopen, "Close"] / daily.loc[reopen, "Open"] - 1,

            # Public information known before the reopening
            "stock_ext": share_after_hours_return(share_hourly, friday),
            "btc_we": public_return(public["BTC-USD"], at(friday, EXTENDED_SESSION_END), at(sunday, FUTURES_REOPEN)),
            "usdt_we": public_return(public["USDT-USD"], at(friday, EXTENDED_SESSION_END), at(sunday, FUTURES_REOPEN)),
            "es_sun": public_return(public["ES=F"], at(sunday, FUTURES_REOPEN), at(sunday, SUNDAY_EVENING_END)),
            "nq_sun": public_return(public["NQ=F"], at(sunday, FUTURES_REOPEN), at(sunday, SUNDAY_EVENING_END)),

            # Liquidity of the token over the pure weekend: traded hours, age of the
            # prices at its two ends, and value traded (USDT on Bybit, USD on Kraken)
            "active_hours_we": hours_traded,
            "price_age_fri20": hours_since_last_trade(candles, at(friday, EXTENDED_SESSION_END)),
            "price_age_sun18": hours_since_last_trade(candles, at(sunday, FUTURES_REOPEN)),
            "turnover_we": candles.loc[(candles["start"] >= at(friday, EXTENDED_SESSION_END))
                                       & (candles["end"] <= at(sunday, FUTURES_REOPEN)), "turnover"].sum(),

            # Facts used to exclude a row (see load_clean_sample in common.py)
            "event_on_reopening_day": reopen in event_days,
            "half_day_friday": str(friday) in HALF_DAY_FRIDAYS,
            # US trading sessions from the token's first trade to this Friday, both included
            "sessions_since_listing": int(((daily.index >= first_trade_day) & (daily.index <= friday_day)).sum()),
        })
    return rows


def main():
    events = pd.read_csv(f"{RAW}/events.csv", parse_dates=["date"])
    public = {ticker: read_hourly(f"{RAW}/ctrl_{name}_60.csv") for ticker, name in PUBLIC_SERIES.items()}

    rows = []
    for token, share in SHARE_OF_TOKEN.items():
        token_rows = rows_for_token(token, share, "Bybit", read_hourly(f"{RAW}/bybit_{token}_60.csv"), events, public)
        print(f"  {token:10s} {len(token_rows)} weekends")
        rows += token_rows
    for token, fund in FUND_OF_ETF_TOKEN.items():
        token_rows = rows_for_token(token, fund, "Kraken", read_hourly(f"{RAW}/kraken_{token}_60.csv"), events, public)
        print(f"  {token:10s} {len(token_rows)} weekends (Kraken, check only)")
        rows += token_rows

    panel = pd.DataFrame(rows)
    panel.to_csv(f"{RESULTS}/panel.csv", index=False)
    print(f"\n{len(panel)} rows, {panel['friday'].nunique()} weekends. Written: {RESULTS}/panel.csv")


if __name__ == "__main__":
    main()
