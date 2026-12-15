# Stage 1: download the raw data into data/brut/.
#
#   python code/1_collecte.py tokens    hourly candles of the ten tokens (Bybit) and the three ETF tokens (Kraken)
#   python code/1_collecte.py shares    shares, ETFs, public information and events (Yahoo Finance)
#   python code/1_collecte.py           both
#
# No account or API key is needed. Running it again adds the new hours and
# weeks. They are not used unless LAST_FRIDAY in config.py is moved.
# Written with the help of Claude (Anthropic), at the author's request, then
# reviewed and run by the author (see the appendix of the paper).

import os
import sys
import time

import pandas as pd
import requests
import yfinance as yf

from config import RAW, TOKENS, ETF_TOKENS, SHARES, PUBLIC_SERIES

os.makedirs(RAW, exist_ok=True)


def unix_seconds(timestamps):
    # Number of seconds since 1 January 1970 (UTC), the format of every raw file.
    timestamps = pd.to_datetime(timestamps, utc=True)
    return (timestamps - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)


def add_to_file(new_rows, path):
    # Keep the rows already on disk, add the new ones, drop repeated hours.
    if os.path.exists(path):
        new_rows = pd.concat([pd.read_csv(path), new_rows], ignore_index=True)
    new_rows = new_rows.drop_duplicates(subset="time").sort_values("time")
    new_rows.to_csv(path, index=False)
    return len(new_rows)


def download_token(token):
    # Bybit returns at most 1000 hourly candles per request, newest first, so we
    # ask again and again for the 1000 hours before the oldest one received.
    url = "https://api.bybit.com/v5/market/kline"
    candles = []
    end = None
    while True:
        params = {"category": "spot", "symbol": token, "interval": "60", "limit": 1000}
        if end is not None:
            params["end"] = end
        page = requests.get(url, params=params, timeout=60).json()["result"]["list"]
        candles += page
        if len(page) < 1000:                # a short page means we reached the listing date
            break
        end = int(page[-1][0]) - 1          # one millisecond before the oldest candle
        time.sleep(0.35)                    # stay polite with the public server

    table = pd.DataFrame(candles, columns=["ms", "open", "high", "low", "close", "volume", "turnover"])
    table = table.astype(float)
    table["time"] = table["ms"].astype("int64") // 1000     # candle opening time, in seconds
    return table.drop(columns="ms")


def download_kraken_token(token):
    # Kraken's candle API only keeps the last 720 hours, so we download every
    # trade since the listing instead (1000 trades per request, each request
    # starting where the previous one ended) and build the hourly candles
    # ourselves. An hour without trades gets no candle.
    url = "https://api.kraken.com/0/public/Trades"
    trades = []
    since = 0
    while True:
        params = {"pair": f"{token}/USD", "since": since, "asset_class": "tokenized_asset"}
        result = requests.get(url, params=params, timeout=60).json()["result"]
        page = result[next(key for key in result if key != "last")]
        trades += page
        if len(page) < 1000:                # a short page means we reached the present
            break
        since = result["last"]
        time.sleep(1.1)                     # Kraken allows about one request per second

    table = pd.DataFrame([trade[:3] for trade in trades], columns=["price", "volume", "time"]).astype(float)
    table["hour"] = (table["time"] // 3600 * 3600).astype("int64")
    table["value"] = table["price"] * table["volume"]
    candles = table.groupby("hour").agg(close=("price", "last"), volume=("volume", "sum"),
                                        turnover=("value", "sum"), trades=("price", "size"))
    return candles.reset_index().rename(columns={"hour": "time"})


def download_hourly_from_yahoo(ticker, include_after_hours=False):
    # Yahoo Finance keeps two years (730 days) of hourly prices.
    prices = yf.Ticker(ticker).history(period="730d", interval="1h", prepost=include_after_hours)
    prices["time"] = unix_seconds(prices.index)
    return prices[["time", "Open", "High", "Low", "Close", "Volume"]]


def download_events(share):
    # Earnings releases and ex-dividend dates: on those days the gap is mechanical.
    ticker = yf.Ticker(share)
    earnings = ticker.get_earnings_dates(limit=24)      # None for an ETF, which has no earnings
    rows = [] if earnings is None else [{"symbol": share, "type": "earnings", "date": day.strftime("%Y-%m-%d")}
                                        for day in earnings.index]
    rows += [{"symbol": share, "type": "ex_dividend", "date": day.strftime("%Y-%m-%d")}
             for day in ticker.dividends.index]
    return rows


def collect_tokens():
    print("Bybit, hourly candles of the tokens")
    for token in TOKENS:
        n_rows = add_to_file(download_token(token), f"{RAW}/bybit_{token}_60.csv")
        print(f"  {token:10s} {n_rows} hours on disk")
    print("Kraken, every trade of the ETF tokens, grouped into hourly candles")
    for token in ETF_TOKENS:
        candles = download_kraken_token(token)
        candles.to_csv(f"{RAW}/kraken_{token}_60.csv", index=False)
        print(f"  {token:10s} {len(candles)} hours with trades")


def collect_shares():
    print("Yahoo Finance, daily prices of the shares (Friday close and reopening open)")
    for share in SHARES:
        daily = yf.Ticker(share).history(period="3y", interval="1d")
        daily["date"] = daily.index.strftime("%Y-%m-%d")
        daily[["date", "Open", "High", "Low", "Close", "Volume"]].to_csv(f"{RAW}/ref_{share}_1d.csv", index=False)
        print(f"  {share:6s} {len(daily)} days")
        time.sleep(0.4)

    print("Yahoo Finance, hourly prices of the shares with the after-hours session")
    for share in SHARES:
        hourly = download_hourly_from_yahoo(share, include_after_hours=True)
        hourly.to_csv(f"{RAW}/ext_{share}_60.csv", index=False)
        print(f"  {share:6s} {len(hourly)} hours")
        time.sleep(0.4)

    print("Yahoo Finance, hourly public information: Bitcoin, USDT, ES and NQ futures")
    for ticker, file_name in PUBLIC_SERIES.items():
        hourly = download_hourly_from_yahoo(ticker)
        hourly.to_csv(f"{RAW}/ctrl_{file_name}_60.csv", index=False)
        print(f"  {ticker:9s} {len(hourly)} hours")
        time.sleep(0.4)

    print("Yahoo Finance, earnings and ex-dividend dates")
    events = []
    for share in SHARES:
        events += download_events(share)
        time.sleep(0.4)
    pd.DataFrame(events).drop_duplicates().to_csv(f"{RAW}/events.csv", index=False)
    print(f"  {len(events)} events")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("tokens", "all"):
        collect_tokens()
    if what in ("shares", "all"):
        collect_shares()
