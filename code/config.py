# Settings shared by every stage of the project.
#
# Every script is run from the root of the repository, so the folders below are
# relative to it. Written with the help of Claude (Anthropic), at the author's
# request, then reviewed and run by the author (see the appendix of the paper).

# Folders
RAW = "data/brut"        # downloaded files, never edited by hand
RESULTS = "resultats"    # tables written by the analysis

# All times in the project are New York times.
NEW_YORK = "America/New_York"

# One seed for every random draw (permutations, bootstrap, models).
SEED = 20261220

# The ten tokens traded on Bybit, and the share each one follows.
SHARE_OF_TOKEN = {
    "AAPLXUSDT": "AAPL", "AMZNXUSDT": "AMZN", "COINXUSDT": "COIN",
    "CRCLXUSDT": "CRCL", "GOOGLXUSDT": "GOOGL", "HOODXUSDT": "HOOD",
    "MCDXUSDT": "MCD", "METAXUSDT": "META", "NVDAXUSDT": "NVDA",
    "TSLAXUSDT": "TSLA",
}
TOKENS = list(SHARE_OF_TOKEN)

# Three tokenized funds traded on Kraken, used only in a check (Section 5 of
# the paper): the S&P 500, Nasdaq-100 and gold ETFs. Kraken quotes them in US
# dollars and they trade at weekends only since December 2025.
FUND_OF_ETF_TOKEN = {"SPYx": "SPY", "QQQx": "QQQ", "GLDx": "GLD"}
ETF_TOKENS = list(FUND_OF_ETF_TOKEN)

SHARES = list(SHARE_OF_TOKEN.values()) + list(FUND_OF_ETF_TOKEN.values())

# Hourly series used as public information: Yahoo Finance ticker -> file name.
# ES and NQ are the E-mini S&P 500 and Nasdaq-100 futures.
PUBLIC_SERIES = {"BTC-USD": "BTC-USD", "USDT-USD": "USDT-USD", "ES=F": "ESF", "NQ=F": "NQF"}

# Hours that cut the closure into windows (New York time).
FRIDAY_CLOSE = 16           # regular session ends
EXTENDED_SESSION_END = 20   # after-hours trading of the share ends
FUTURES_REOPEN = 18         # index futures trade again on Sunday at 18:00
SUNDAY_EVENING_END = 20     # end of the two hours after the futures reopen
PREMARKET_OPEN = 4          # the share trades again from 04:00 on the reopening day
LAST_HOUR_BEFORE_OPEN = 9   # the last full hourly candle before the 09:30 open ends at 09:00

# The data are frozen: the last weekend used is the one of Friday 4 December
# 2026 (reopening on 7 December), as downloaded on 11 December 2026. Later
# weekends are ignored even if the files hold them.
LAST_FRIDAY = "2026-12-04"

# Rules that decide which token-weekends enter the analysis.
# A gap smaller than this is a zero gap: the share reopened at Friday's close
# (the tiny residue comes from Yahoo's dividend adjustment). It has no sign.
ZERO_GAP = 1e-6
# On these Fridays the exchange closed at 13:00, so the extended-session window
# does not exist.
HALF_DAY_FRIDAYS = ["2025-11-28", "2026-11-27"]
# A pure-weekend window needs at least this many hourly candles with trades.
MIN_ACTIVE_HOURS = 3
# The first sessions after a token was listed are left out: its market was
# still being set up.
MIN_SESSIONS_LISTED = 10

# Out-of-sample evaluation: the first 80% of weekends train the model and the
# last 20% test it, and the walk-forward starts at the middle of the sample.
TRAIN_SHARE = 0.8
N_DRAWS = 10000             # permutations and bootstrap draws
