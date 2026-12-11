"""Shared settings for every stage of the project.

Anything used by more than one script lives here rather than being copied
(Requirement 4.9). Paths are relative to the repository root, from which
every script is run.
"""

# Folders
RAW = "data/brut"            # downloaded files, never edited by hand
PROCESSED = "data/traite"    # minute bars rebuilt from tick data
RESULTS = "resultats"        # tables written by the analysis

NY = "America/New_York"
SEED = 20261220

# Weekends from this Friday on form the sealed confirmation sample. They were
# downloaded after every specification choice was made on the earlier weekends,
# and are analysed once only, after the specification is final.
HOLDOUT_START = "2026-11-06"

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
