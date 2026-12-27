# Stage 2: turn the raw price files into one table with one row per token and weekend.
#
# The closure of the US exchange is cut into windows (New York time), and the return of the token is measured in each of them:
#
#   token_return_extended_session    Friday 16:00 to Friday 20:00     the share still trades after hours          (X_ext in the paper)
#   token_return_weekend             Friday 20:00 to Sunday 18:00     the pure weekend, no venue quotes the share (X_we)
#   token_return_sunday_evening      Sunday 18:00 to Sunday 20:00     the index futures trade again               (X_sun)
#   token_return_friday_to_sunday    Friday 16:00 to Sunday 20:00     the three windows together                  (X_tot)
#   token_return_sunday_night        Sunday 20:00 to 04:00            described only, never used as a predictor   (X_late)
#   token_return_premarket           04:00 to 09:00                   described only, never used as a predictor   (X_pre)
#
# The target is the reopening gap of the share: the open of the next trading day divided by Friday's close, minus one.
# Reads the raw files of data/frozen/ and writes results/panel.csv. PIPELINE.md describes each step.

import os

import pandas as pd

from settings import (DATA_FOLDER, RESULTS_FOLDER, NEW_YORK, SHARE_OF_TOKEN, FUND_OF_ETF_TOKEN, PUBLIC_SERIES, LAST_FRIDAY, FRIDAY_CLOSE,
                      EXTENDED_SESSION_END, FUTURES_REOPEN, SUNDAY_EVENING_END, PREMARKET_OPEN, LAST_HOUR_BEFORE_OPEN, HALF_DAY_FRIDAYS,
                      MIN_HOURS_WITH_TRADES)

ONE_HOUR = pd.Timedelta(hours=1)


def read_hourly_prices(file_name):
    # The raw files store the opening time of each candle in Unix seconds (UTC). We convert it to New York time.
    candles = pd.read_csv(f"{DATA_FOLDER}/{file_name}").rename(columns={"Close": "close", "Volume": "volume"})
    candles["start"] = pd.to_datetime(candles["time"], unit="s", utc=True).dt.tz_convert(NEW_YORK)
    candles["end"] = candles["start"] + ONE_HOUR
    return candles.sort_values("start")


def read_daily_prices(share):
    # Daily prices of the share, with the date as index. They give Friday's close and the next open.
    daily_prices = pd.read_csv(f"{DATA_FOLDER}/ref_{share}_1d.csv", parse_dates=["date"])
    return daily_prices.set_index("date")


def new_york_time(day, hour):
    # A full hour of a day in New York. pandas handles daylight saving time.
    return pd.Timestamp(f"{day} {hour}:00", tz=NEW_YORK)


def last_price(candles, moment):
    # The candle stamped 19:00 runs from 19:00 to 20:00, so the price "at 20:00" is the close of the last candle that has ended by 20:00.
    # Using the candle stamped 20:00 would read the price one hour too late.     # <- AI (Claude): this look-ahead error was found and corrected
    return candles.loc[candles["end"] <= moment, "close"].iloc[-1]


def return_between(candles, start, end):
    # Return between two moments, for example 0.02 when the price has gained 2%.
    return last_price(candles, end) / last_price(candles, start) - 1


def hours_since_last_trade(candles, moment):
    # Age of the price at this moment. 0 means that the token still traded in the hour before.
    last_trade = candles.loc[candles["end"] <= moment, "end"].iloc[-1]
    return (moment - last_trade) / ONE_HOUR


def share_after_hours(share_candles, friday):
    # The move of the share itself on Friday evening: from the last regular bar (it ends at 16:00) to the last bar that has ended by 20:00.
    # In winter the file has no bar after 19:00, so we also return the time at which the last bar ends.
    friday_candles = share_candles[share_candles["start"].dt.date == friday]
    is_regular = friday_candles["start"] < new_york_time(friday, FRIDAY_CLOSE)
    is_over_by_20h = friday_candles["end"] <= new_york_time(friday, EXTENDED_SESSION_END)
    regular_close = friday_candles.loc[is_regular, "close"].iloc[-1]
    last_evening_bar = friday_candles[~is_regular & is_over_by_20h].iloc[-1]
    return last_evening_bar["close"] / regular_close - 1, last_evening_bar["end"]


def futures_prices_are_missing(public_candles, sunday_18h, sunday_20h):
    # On a few Sundays the file has no futures price between 18:00 and 20:00. Both ends then use Friday's price, and the return is 0.
    # This column marks these weekends, and stage 3 repeats the main comparison without them.     # <- AI (Claude): hole found in its review
    def has_no_price(candles):
        return not ((candles["start"] >= sunday_18h) & (candles["end"] <= sunday_20h)).any()
    return has_no_price(public_candles["ES=F"]) or has_no_price(public_candles["NQ=F"])


def build_rows_of_token(token, share, venue, token_candles, events, public_candles):
    # One row for each weekend of one token. A weekend is skipped when the share or the token did not really trade.
    daily_prices = read_daily_prices(share)
    share_candles = read_hourly_prices(f"ext_{share}_60.csv")
    event_days = set(events.loc[events["symbol"] == share, "date"])

    # Only the candles with trades give a real price for a token. The public series need no such filter.
    traded_candles = token_candles[token_candles["volume"] > 0]
    first_trading_day = traded_candles["start"].min().tz_localize(None).normalize()

    rows = []
    candle_starts = token_candles["start"]
    fridays = candle_starts[candle_starts.dt.dayofweek == 4].dt.date.unique()       # Monday is 0, so Friday is 4
    for friday in sorted(fridays):
        if LAST_FRIDAY is not None and str(friday) > LAST_FRIDAY:
            continue                                            # after the end of the frozen sample
        friday_date = pd.Timestamp(friday)
        following_sessions = daily_prices.index[daily_prices.index > friday_date]
        if friday_date not in daily_prices.index or len(following_sessions) == 0:
            continue                                            # no session on that Friday (Good Friday), or not reopened yet
        reopening_date = following_sessions[0]                  # a Monday, or a Tuesday after a holiday
        sunday = friday + pd.Timedelta(days=2)

        # The boundaries of the windows. They are built from the calendar dates, so they follow daylight saving time.
        friday_16h = new_york_time(friday, FRIDAY_CLOSE)
        friday_20h = new_york_time(friday, EXTENDED_SESSION_END)
        sunday_18h = new_york_time(sunday, FUTURES_REOPEN)
        sunday_20h = new_york_time(sunday, SUNDAY_EVENING_END)
        reopening_04h = new_york_time(reopening_date.date(), PREMARKET_OPEN)
        reopening_09h = new_york_time(reopening_date.date(), LAST_HOUR_BEFORE_OPEN)

        weekend_candles = token_candles[(token_candles["start"] >= friday_20h) & (token_candles["end"] <= sunday_18h)]
        hours_with_trades = int((weekend_candles["volume"] > 0).sum())
        if hours_with_trades < MIN_HOURS_WITH_TRADES:
            continue                                            # too few trades to give a usable weekend price
        share_return_friday_evening, share_last_bar_end = share_after_hours(share_candles, friday)

        rows.append({
            "token": token,
            "share": share,
            "venue": venue,
            "friday": str(friday),
            "reopening_date": reopening_date.strftime("%Y-%m-%d"),

            # The signal: the return of the token in each window
            "token_return_extended_session": return_between(traded_candles, friday_16h, friday_20h),
            "token_return_weekend": return_between(traded_candles, friday_20h, sunday_18h),
            "token_return_sunday_evening": return_between(traded_candles, sunday_18h, sunday_20h),
            "token_return_friday_to_sunday": return_between(traded_candles, friday_16h, sunday_20h),
            "token_return_sunday_night": return_between(traded_candles, sunday_20h, reopening_04h),
            "token_return_premarket": return_between(traded_candles, reopening_04h, reopening_09h),

            # The target, and the move of the share during the reopening day
            "reopening_gap": daily_prices.loc[reopening_date, "Open"] / daily_prices.loc[friday_date, "Close"] - 1,
            "reopening_day_return": daily_prices.loc[reopening_date, "Close"] / daily_prices.loc[reopening_date, "Open"] - 1,

            # Public information that is known before the reopening
            "share_return_after_hours": share_return_friday_evening,
            "bitcoin_return_weekend": return_between(public_candles["BTC-USD"], friday_20h, sunday_18h),
            "usdt_return_weekend": return_between(public_candles["USDT-USD"], friday_20h, sunday_18h),
            # The futures are closed from Friday 17:00 to Sunday 18:00, so their price "at 18:00" is the last one of Friday.
            "sp500_futures_return_sunday": return_between(public_candles["ES=F"], sunday_18h, sunday_20h),
            "nasdaq_futures_return_sunday": return_between(public_candles["NQ=F"], sunday_18h, sunday_20h),

            # Used only in the checks of stage 3, step 7
            "bitcoin_return_sunday_evening": return_between(public_candles["BTC-USD"], sunday_18h, sunday_20h),
            "futures_prices_missing": futures_prices_are_missing(public_candles, sunday_18h, sunday_20h),
            "share_last_price_hour": share_last_bar_end.hour,
            "token_return_until_share_stops": return_between(traded_candles, friday_16h, share_last_bar_end),

            # How well the token traded over the weekend
            "weekend_hours_with_trades": hours_with_trades,
            "price_age_friday_20h": hours_since_last_trade(traded_candles, friday_20h),
            "price_age_sunday_18h": hours_since_last_trade(traded_candles, sunday_18h),
            "weekend_value_traded": weekend_candles["turnover"].sum(),          # in USDT on Bybit, in US dollars on Kraken

            # Facts used later to exclude a row (see load_clean_sample in shared_functions.py)
            "event_on_reopening_day": reopening_date in event_days,
            "half_day_friday": str(friday) in HALF_DAY_FRIDAYS,
            "sessions_since_listing": int(((daily_prices.index >= first_trading_day) & (daily_prices.index <= friday_date)).sum()),
        })
    return rows


def main():
    # Builds the rows of the ten Bybit tokens, then those of the three Kraken tokens, and writes them in one file.
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    events = pd.read_csv(f"{DATA_FOLDER}/events.csv", parse_dates=["date"])
    public_candles = {ticker: read_hourly_prices(f"ctrl_{name}_60.csv") for ticker, name in PUBLIC_SERIES.items()}

    rows = []
    for venue, share_of_token in (("Bybit", SHARE_OF_TOKEN), ("Kraken", FUND_OF_ETF_TOKEN)):
        for token, share in share_of_token.items():
            token_candles = read_hourly_prices(f"{venue.lower()}_{token}_60.csv")
            token_rows = build_rows_of_token(token, share, venue, token_candles, events, public_candles)
            print(f"  {venue:6s} {token:10s} {len(token_rows)} weekends")
            rows += token_rows

    panel = pd.DataFrame(rows)
    panel.to_csv(f"{RESULTS_FOLDER}/panel.csv", index=False)
    print(f"\n{len(panel)} rows, {panel['friday'].nunique()} weekends. Written: {RESULTS_FOLDER}/panel.csv (data from {DATA_FOLDER}/)")


if __name__ == "__main__":
    main()
