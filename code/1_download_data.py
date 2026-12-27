# Stage 1: download fresh prices into data/live/. The paper does not need this stage: its data are frozen in data/frozen/.
#
# It only runs when USE_LIVE_DATA is True in settings.py, and it never writes into data/frozen/.
# The first run starts from a copy of the frozen files and adds the new hours to them, because Yahoo Finance only keeps
# two years of hourly prices: a download from scratch would slowly lose the first weekends of the project.
#
# All the sources are public and need no account and no API key: Bybit, Kraken and Yahoo Finance.

import os
import shutil
import sys
import time

import pandas as pd
import requests
import yfinance as yf

from settings import USE_LIVE_DATA, FROZEN_DATA_FOLDER, LIVE_DATA_FOLDER, SHARE_OF_TOKEN, FUND_OF_ETF_TOKEN, PUBLIC_SERIES

SHARES_AND_FUNDS = list(SHARE_OF_TOKEN.values()) + list(FUND_OF_ETF_TOKEN.values())


def start_from_frozen_files():
    # The first download starts from a copy of the frozen files. They stay untouched, and no old weekend is lost.
    if not os.path.exists(LIVE_DATA_FOLDER):
        shutil.copytree(FROZEN_DATA_FOLDER, LIVE_DATA_FOLDER)
        print(f"Copied {FROZEN_DATA_FOLDER}/ to {LIVE_DATA_FOLDER}/ as a starting point")


def add_new_hours(new_prices, file_name):
    # Adds the new hours to the file. When an hour is in both, the new download wins: the last hour on disk was often incomplete.
    path = f"{LIVE_DATA_FOLDER}/{file_name}"
    all_prices = pd.concat([pd.read_csv(path), new_prices], ignore_index=True)
    all_prices = all_prices.drop_duplicates(subset="time", keep="last").sort_values("time")
    all_prices.to_csv(path, index=False)
    print(f"  {file_name:28s} {len(all_prices)} hours")


def download_bybit_token(token):
    # Bybit returns at most 1000 hourly candles per request, the newest first.
    # We ask again and again for the 1000 hours before the oldest one received.     # <- AI (Claude): the only way to get the full history
    # Documentation of the API: https://bybit-exchange.github.io/docs/v5/market/kline
    candles = []
    request = {"category": "spot", "symbol": token, "interval": "60", "limit": 1000}
    while True:
        page = requests.get("https://api.bybit.com/v5/market/kline", params=request, timeout=60).json()["result"]["list"]
        candles += page
        if len(page) < 1000:                        # a short page means that we reached the listing date
            break
        request["end"] = int(page[-1][0]) - 1       # one millisecond before the oldest candle received
        time.sleep(0.35)                            # stay polite with the public server

    prices = pd.DataFrame(candles, columns=["milliseconds", "open", "high", "low", "close", "volume", "turnover"]).astype(float)
    prices["time"] = prices["milliseconds"].astype("int64") // 1000        # opening time of the candle, in Unix seconds
    return prices.drop(columns="milliseconds")


def download_kraken_token(token):
    # Kraken only keeps the last 720 hourly candles, which is too short for this project.
    # We download every trade since the listing and build the hourly candles ourselves.     # <- AI (Claude): way around the 720 hours
    # Documentation of the API: https://docs.kraken.com/api/docs/rest-api/get-recent-trades
    trades = []
    request = {"pair": f"{token}/USD", "since": 0, "asset_class": "tokenized_asset"}
    while True:
        answer = requests.get("https://api.kraken.com/0/public/Trades", params=request, timeout=60).json()["result"]
        pair_name = [key for key in answer if key != "last"][0]     # the answer has two parts, the trades of the pair and "last"
        page = answer[pair_name]
        trades += page
        if len(page) < 1000:                        # a short page means that we reached the present
            break
        request["since"] = answer["last"]           # the next request starts where this one ended
        time.sleep(1.1)                             # Kraken allows about one request per second

    trades = pd.DataFrame([trade[:3] for trade in trades], columns=["price", "volume", "time"]).astype(float)
    trades["hour"] = (trades["time"] // 3600 * 3600).astype("int64")
    trades["value"] = trades["price"] * trades["volume"]
    candles = trades.groupby("hour").agg(close=("price", "last"), volume=("volume", "sum"),
                                         turnover=("value", "sum"), trades=("price", "size"))
    return candles.reset_index().rename(columns={"hour": "time"})       # an hour without trades has no candle


def download_tokens():
    print("Bybit, hourly candles of the ten tokens")
    for token in SHARE_OF_TOKEN:
        add_new_hours(download_bybit_token(token), f"bybit_{token}_60.csv")
    print("Kraken, hourly candles of the three ETF tokens, built from every trade (this takes a few minutes)")
    for token in FUND_OF_ETF_TOKEN:
        add_new_hours(download_kraken_token(token), f"kraken_{token}_60.csv")


def download_yahoo_hours(ticker, with_extended_session=False):
    # Course, Lecture 4 (Stock_prediction_ML_Lecture4.ipynb): prices from Yahoo Finance with yfinance.
    # The course takes daily prices. We take hourly prices, which Yahoo Finance only keeps for two years (730 days).
    prices = yf.Ticker(ticker).history(period="730d", interval="1h", prepost=with_extended_session)
    utc_times = pd.to_datetime(prices.index, utc=True)
    prices["time"] = (utc_times - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)      # Unix seconds, as on Bybit
    return prices[["time", "Open", "High", "Low", "Close", "Volume"]]


def download_event_dates(share):
    # Earnings releases and ex-dividend dates. The proposal leaves these days out (see load_clean_sample in shared_functions.py).
    ticker = yf.Ticker(share)
    earnings_dates = ticker.get_earnings_dates(limit=24)
    events = []
    if earnings_dates is not None:          # a fund has no earnings
        events += [{"symbol": share, "type": "earnings", "date": day.strftime("%Y-%m-%d")} for day in earnings_dates.index]
    events += [{"symbol": share, "type": "ex_dividend", "date": day.strftime("%Y-%m-%d")} for day in ticker.dividends.index]
    return events


def download_shares_and_public_information():
    print("Yahoo Finance, daily prices, hourly prices with the extended session, and events of the shares and funds")
    all_events = [pd.read_csv(f"{LIVE_DATA_FOLDER}/events.csv")]
    for share in SHARES_AND_FUNDS:
        daily_prices = yf.Ticker(share).history(period="3y", interval="1d")
        daily_prices["date"] = daily_prices.index.strftime("%Y-%m-%d")
        daily_prices[["date", "Open", "High", "Low", "Close", "Volume"]].to_csv(f"{LIVE_DATA_FOLDER}/ref_{share}_1d.csv", index=False)
        add_new_hours(download_yahoo_hours(share, with_extended_session=True), f"ext_{share}_60.csv")
        all_events.append(pd.DataFrame(download_event_dates(share)))
        time.sleep(0.4)
    pd.concat(all_events).drop_duplicates().to_csv(f"{LIVE_DATA_FOLDER}/events.csv", index=False)

    print("Yahoo Finance, hourly prices of Bitcoin, USDT and the ES and NQ futures")
    for ticker, name in PUBLIC_SERIES.items():
        add_new_hours(download_yahoo_hours(ticker), f"ctrl_{name}_60.csv")
        time.sleep(0.4)


if __name__ == "__main__":
    if not USE_LIVE_DATA:
        sys.exit("Nothing to download: the project uses the frozen data. Set USE_LIVE_DATA = True in code/settings.py to get fresh prices.")
    start_from_frozen_files()
    download_tokens()
    download_shares_and_public_information()
