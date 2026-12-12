"""Shared settings for every stage of the project.

Anything used by more than one script lives here rather than being copied
(Requirement 4.9). Paths are relative to the repository root, from which
every script is run.

Parts of this file were written with the help of Claude (Anthropic), at the
author's request, then reviewed and run by the author. See the declaration of
tools in the appendix of the paper.
"""

# Folders
RAW = "data/brut"            # downloaded files, never edited by hand
PROCESSED = "data/traite"    # minute bars rebuilt from tick data
RESULTS = "resultats"        # tables written by the analysis

NY = "America/New_York"
SEED = 20261220

# The ten tokenized equities traded on Bybit, and the share each one tracks.
UNDERLYING = {
    "AAPLXUSDT": "AAPL", "AMZNXUSDT": "AMZN", "COINXUSDT": "COIN",
    "CRCLXUSDT": "CRCL", "GOOGLXUSDT": "GOOGL", "HOODXUSDT": "HOOD",
    "MCDXUSDT": "MCD", "METAXUSDT": "META", "NVDAXUSDT": "NVDA",
    "TSLAXUSDT": "TSLA",
}
TOKENS = list(UNDERLYING)

# Firms whose value moves with crypto prices. For them, weekend crypto news is
# genuine news, which has to be kept apart from the tokenization channel.
CRYPTO_LINKED = {"COINXUSDT", "CRCLXUSDT", "HOODXUSDT"}

# Second venue. Its API returns at most 720 candles, hence a short history.
KRAKEN_XSTOCKS = ["TSLAx", "QQQx", "SPYx", "NVDAx", "CRCLx",
                  "AAPLx", "HOODx", "MSTRx", "GLDx", "GOOGLx"]
KRAKEN_OTHER = ["PAXGUSD", "XAUTUSD", "USDTZUSD"]

# Yahoo Finance series: underlying shares (daily) and controls (hourly).
REFS_DAILY = sorted(set(UNDERLYING.values())) + ["SPY", "QQQ", "GLD"]
REFS_HOURLY = ["ES=F", "NQ=F", "BTC-USD", "GC=F", "USDT-USD"]

# Closure window boundaries, New York time.
FRI_CLOSE_RTH = 16    # regular session close
FRI_CLOSE_EXT = 20    # end of the extended session
SUN_CME_OPEN = 18     # CME index futures reopen on Sunday evening
PREMARKET_OPEN = 4    # US pre-market opens on the reopening day
LAST_BAR_BEFORE_OPEN = 9   # last full hourly candle ends at 09:00, before the 09:30 open

# A reopening gap smaller than this in absolute value is treated as zero: the
# share reopened at Friday's close, and the residue (around 1e-8) comes from
# Yahoo's dividend adjustment. A zero gap has no sign and is left out.
ZERO_GAP = 1e-6

# Fridays on which NYSE closed at 13:00 (day after Thanksgiving). The extended
# session then starts at 13:00, not 16:00, so X_ext is mismeasured and these
# weekends are left out. Extend the list if the sample grows.
HALF_DAY_FRIDAYS = ["2025-11-28", "2026-11-27"]

# A pure-weekend window needs at least this many hourly candles with trades to
# give a usable price. Bybit candles carry no trade count, so activity is
# measured in active candles rather than in trades.
MIN_ACTIVE_BARS = 3

# Weekends whose Friday comes before a token's 10th US trading session since
# its first trade on Bybit are left out: the market was still being set up.
MIN_SESSIONS_LISTED = 10
