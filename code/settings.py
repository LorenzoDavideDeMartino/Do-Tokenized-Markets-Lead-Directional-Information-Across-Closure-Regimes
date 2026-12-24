# Settings shared by every script: which data are used, the tokens, the hours of each window, and the exclusion rules.
#
# Every script is run from the root of the repository, so the folders below are relative to it.
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).
#
# How to read the origin marks in the code:
#   "# Course, Lecture N"  the method, and often the scikit-learn call, follows the course material named on that line
#   "# <- AI (Claude)"     a technique or a safeguard proposed by Claude that is not in the course, with the reason for it
#   "# <- TA"              a check asked by the teaching assistant when she approved the proposal

import os


# ---------------------------------------------------------------- 1. Which data

# False: use the frozen files of data/frozen/. This is the version of the paper, and it needs no internet access.
# True: download fresh prices into data/live/ and analyse them. The frozen files and the results of the paper stay untouched.
USE_LIVE_DATA = False       # Course, Lecture 4: same switch as FETCH_LIVE_DATA in the notebook Stock_prediction_ML_Lecture4

FROZEN_DATA_FOLDER = "data/frozen"
LIVE_DATA_FOLDER = "data/live"

if USE_LIVE_DATA:
    DATA_FOLDER = LIVE_DATA_FOLDER
    RESULTS_FOLDER = "results_live"
    FIGURES_FOLDER = "results_live/figures"
    TABLES_FOLDER = "results_live/tables"
    LAST_FRIDAY = None              # every weekend that has reopened
else:
    DATA_FOLDER = FROZEN_DATA_FOLDER
    RESULTS_FOLDER = "results"
    FIGURES_FOLDER = "figures"
    TABLES_FOLDER = "paper/tables"
    LAST_FRIDAY = "2026-12-04"      # the last weekend of the paper: it reopened on 7 December, and the data were downloaded on 11 December


# ---------------------------------------------------------------- 2. The assets

# The ten tokens traded on Bybit, and the share that each one follows.
SHARE_OF_TOKEN = {
    "AAPLXUSDT": "AAPL", "AMZNXUSDT": "AMZN", "COINXUSDT": "COIN", "CRCLXUSDT": "CRCL", "GOOGLXUSDT": "GOOGL",
    "HOODXUSDT": "HOOD", "MCDXUSDT": "MCD", "METAXUSDT": "META", "NVDAXUSDT": "NVDA", "TSLAXUSDT": "TSLA",
}

# Three tokenized funds traded on Kraken (S&P 500, Nasdaq-100 and gold), used only in a check.
# Kraken quotes them in US dollars, and they trade at weekends only since December 2025.
FUND_OF_ETF_TOKEN = {"SPYx": "SPY", "QQQx": "QQQ", "GLDx": "GLD"}

# Public information: Yahoo Finance ticker -> name used in the file. ES and NQ are the S&P 500 and Nasdaq-100 futures.
PUBLIC_SERIES = {"BTC-USD": "BTC-USD", "USDT-USD": "USDT-USD", "ES=F": "ESF", "NQ=F": "NQF"}


# ---------------------------------------------------------------- 3. The windows of the closure

NEW_YORK = "America/New_York"   # all times in the project are New York times

FRIDAY_CLOSE = 16               # the regular session ends
EXTENDED_SESSION_END = 20       # the after-hours trading of the share ends
FUTURES_REOPEN = 18             # the index futures trade again on Sunday at 18:00
SUNDAY_EVENING_END = 20         # two hours after the futures reopen
PREMARKET_OPEN = 4              # the share trades again from 04:00 on the reopening day
LAST_HOUR_BEFORE_OPEN = 9       # the last full hourly candle before the 09:30 open ends at 09:00


# ---------------------------------------------------------------- 4. Which rows enter the analysis

SMALLEST_GAP = 1e-6             # below this the share reopened at Friday's close, so the gap has no sign
HALF_DAY_FRIDAYS = ["2025-11-28", "2026-11-27"]     # the exchange closed at 13:00 (add the next ones here for live data)
MIN_HOURS_WITH_TRADES = 3       # a weekend needs at least this many hourly candles with trades
MIN_SESSIONS_SINCE_LISTING = 10     # the market of a new token is still being set up during its first sessions


# ---------------------------------------------------------------- 5. Evaluation

RANDOM_SEED = 20261220          # one seed for every random draw, so that two runs give the same numbers
NUMBER_OF_DRAWS = 10000         # permutations and bootstrap draws
NUMBER_OF_CORES = max(1, (os.cpu_count() or 2) // 2)      # half of the computer; the results do not depend on it
TRAINING_SHARE = 0.8            # the first 80% of the weekends train the models, the last 20% test them
