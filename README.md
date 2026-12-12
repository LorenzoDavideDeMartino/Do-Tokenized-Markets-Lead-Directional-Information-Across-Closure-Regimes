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
to December 2026, and 657 observations over 68 weekends after the exclusions.
The analysis plan, and how the analysis departs from it, is in
[`analysis_plan.md`](analysis_plan.md).

**Main finding.** During Friday's extended session the token relays the share.
The pure-weekend return agrees with the sign of the gap in 56.3% of the cases
(permutation p = 0.032, 0.064 after a Holm adjustment over three windows), and
out of sample the tokens add at most about two points of accuracy to public
information (Bitcoin, index futures on Sunday evening, the share after hours).

**Deliverables.** The paper is [`paper/paper.pdf`](paper/paper.pdf) (source
`paper/main.tex`). The recording is linked here: RECORDING_LINK_TO_ADD.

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
| 4. Methods | `python code/4_methods.py` | `resultats/panel.csv` | `resultats/methods.csv`, `resultats/lasso_selection.csv`, `resultats/tree_adaboost.csv`, `resultats/tree_rules.txt`, `resultats/by_size.csv`, `resultats/probabilities.csv`, `resultats/pca.csv`, `resultats/pca_loadings.csv`, `resultats/pca_tests.csv` |
| 5. Figures and tables | `python code/5_figures.py` | `resultats/` | `figures/*.pdf`, `paper/tables/*.tex` |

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
  common.py          functions shared by stages 3 and 4 (sample, logistic, permutation, bootstrap)
  1_collecte.py      stage 1: download from Bybit, Kraken and Yahoo Finance
  2_panel.py         stage 2: one row per token and weekend
  3_analyse.py       stage 3: identification test and inference
  4_methods.py       stage 4: methods of the course (LASSO, ridge, tree, AdaBoost, GPC, PCA)
  5_figures.py       stage 5: the figures and tables of the paper
notebooks/
  data_overview.ipynb
data/
  brut/              raw downloaded files, never edited by hand
  traite/            minute bars rebuilt from tick data (filled by --full)
resultats/           tables written by stages 2 to 4
figures/             figures for the paper, written by stage 5
paper/               the paper: main.tex and one file per section, tables/ (written by
                     stage 5), references.bib and paper.pdf
analysis_plan.md     analysis plan: what was planned, what is done, and why
run_all.py, run.bat  run every stage in order
```

## Data sources

| Files | Source | Content |
|---|---|---|
| `bybit_*` | Bybit public API and public data archive | hourly candles of the 10 tokenized equities |
| `kraken_*` | Kraken public API | the same tokens on a second venue, plus PAXG, XAUT and USDT. The API returns at most 720 candles, so these series are short. |
| `ref_*` | Yahoo Finance, through `yfinance` | daily prices of the underlying shares, SPY, QQQ and GLD |
| `ext_*` | Yahoo Finance, through `yfinance` | hourly prices of the underlying shares with the extended session (`prepost=True`), for `stock_ext` |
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

## Building the paper

The paper uses the SIAM article class. Open the Overleaf template "Template for
SIAM Journals" (Open as Template), upload the content of `paper/` and the
`figures/` folder, and compile `main.tex`. Without the SIAM class files,
`main.tex` falls back to the article class with the same text block, so that a
draft compiles with any LaTeX installation (`pdflatex main.tex`, `bibtex main`,
then `pdflatex` twice, from `paper/`).

## Use of AI tools

Parts of the code and of the text were drafted with the help of Claude
(Anthropic), at the author's request, and were then reviewed, tested and
modified by the author. Each script says so in its header, and the use is
declared in the appendix of the paper.
