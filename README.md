# Do Tokenized Markets Lead? Directional Information Across Closure Regimes

Lorenzo De Martino Davide, Advanced Data Analytics, HEC Lausanne, Autumn 2026.

## What this project does

Tokenized equities (Bybit xStocks, backed one-for-one by the real share) trade
around the clock, while the US exchange closes every evening and every weekend.
This project asks whether the token's return while the exchange is closed
predicts the sign of the reopening gap of the underlying share (Monday open over
Friday close), and whether that information comes from the weekend itself or
from Friday's extended trading session.

The closure is split into windows, in New York time:

| Window | From | To | Why it is separate |
|---|---|---|---|
| `X_ext` | Friday 16:00 | Friday 20:00 | the US extended session still quotes the share |
| `X_we` | Friday 20:00 | Sunday 18:00 | no conventional venue quotes the share |
| `X_sun` | Sunday 18:00 | Sunday 20:00 | CME index futures have reopened |

The sample covers 10 tokens and 71 weekends (710 observations), from July 2025
to December 2026. The analysis plan, and how the analysis departs from it, is in
[`analysis_plan.md`](analysis_plan.md).

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

No API key is needed. All the data used in the paper are already in `data/`, so
the analysis runs without internet access.

## How to run

From the repository root:

```
python run_all.py --analyse    # rebuild the panel and the analysis from the stored data
python run_all.py              # download fresh data first, then run the analysis
python run_all.py --full       # also download Bybit tick data
```

On Windows, `run.bat` does the same with a double-click.

Each stage can also be run on its own, in this order:

| Stage | Command | Reads | Writes |
|---|---|---|---|
| 1. Collection | `python code/1_collecte.py all` | internet | `data/brut/` |
| 2. Panel | `python code/2_panel.py` | `data/brut/` | `resultats/panel.csv` |
| 3. Analysis | `python code/3_analyse.py` | `resultats/panel.csv` | `resultats/identification.csv`, `resultats/per_token.csv`, `resultats/walk_forward.csv`, `resultats/intervals.csv`, `resultats/permutation.csv`, `resultats/rival_tests.csv` |
| 4. Methods | `python code/4_methods.py` | `resultats/panel.csv` | `resultats/methods.csv`, `resultats/lasso_selection.csv`, `resultats/tree_adaboost.csv`, `resultats/tree_rules.txt`, `resultats/by_size.csv` |

Stage 1 also has the modes `discover`, `klines`, `refs`, `ticks` and `daily`
(see the docstring of `code/1_collecte.py`).

The notebook [`notebooks/data_overview.ipynb`](notebooks/data_overview.ipynb)
presents the data: what each file contains, where it comes from, and whether the
tokens actually trade while the exchange is closed.

### Run time

The first line was measured. The other two are estimates, since they depend
mostly on download speed.

| Mode | Time |
|---|---|
| `--analyse` | about five minutes |
| standard | about 20 minutes, mostly downloads |
| `--full` | 1 to 3 hours the first time, because of the tick archive |

Every run appends its full output to `run_log.txt`. If a stage fails, the
following stages are not run and the log says which stage failed.

### Reproducibility

The permutation tests use a fixed seed (`SEED` in `code/config.py`). Running
`python run_all.py --analyse` on the stored data reproduces the tables in
`resultats/` exactly. Downloading fresh data adds the most recent weekends, so
the numbers will then differ.

## Repository structure

```
code/
  config.py          shared settings: paths, tokens, window boundaries, seed
  1_collecte.py      stage 1: download from Bybit, Kraken and Yahoo Finance
  2_panel.py         stage 2: one row per token and weekend
  3_analyse.py       stage 3: identification test and inference
  4_methods.py       stage 4: methods of the course (LASSO, ridge, tree, AdaBoost)
notebooks/
  data_overview.ipynb
data/
  brut/              raw downloaded files, never edited by hand
  traite/            minute bars rebuilt from tick data (filled by --full)
resultats/           tables written by stages 2 to 4
figures/             figures for the paper, produced by code
paper/               the paper
analysis_plan.md     analysis plan: what was planned, what is done, and why
run_all.py, run.bat  run every stage in order
```

## Data sources

| Files | Source | Content |
|---|---|---|
| `bybit_*` | Bybit public API and public data archive | hourly candles of the 10 tokenized equities |
| `kraken_*` | Kraken public API | the same tokens on a second venue, plus PAXG, XAUT and USDT. The API returns at most 720 candles, so these series are short. |
| `ref_*` | Yahoo Finance, through `yfinance` | daily prices of the underlying shares, SPY, QQQ and GLD |
| `ctrl_*` | Yahoo Finance, through `yfinance` | hourly ES and NQ futures, Bitcoin, gold futures and USDT |
| `events.csv` | Yahoo Finance, through `yfinance` | earnings and ex-dividend dates |

### Data licence and terms of use

All data come from free, public endpoints that require no account. They are
included in this repository only so that the results can be reproduced for
academic assessment. They remain the property of their providers and are subject
to their terms of use: [Bybit](https://www.bybit.com/en/terms-service/),
[Kraken](https://www.kraken.com/legal) and
[Yahoo](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html). They must
not be redistributed for commercial use. `yfinance` is an unofficial tool that
is not affiliated with Yahoo.

## Use of AI tools

Parts of the code were drafted with the help of Claude (Anthropic) and were then
reviewed, tested and modified by the author. This use is declared in the
appendix of the paper.
