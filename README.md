# Do Tokenized Markets Lead? Directional Information Across Closure Regimes

Lorenzo Davide De Martino, Advanced Data Analytics, HEC Lausanne, Autumn 2026.

## What this project does

Tokenized equities (Bybit xStocks, backed one-for-one by the real share) trade around the clock, while the US exchange closes every evening and every weekend.
This project asks whether the return of the token while the exchange is closed predicts the sign of the reopening gap of the share (Monday's open over Friday's close),
and whether that information comes from the weekend itself or from Friday's extended trading session.

The closure is split into windows, in New York time:

| Window | In the paper | From | To | Why it is separate |
|---|---|---|---|---|
| Extended session | `X_ext` | Friday 16:00 | Friday 20:00 | the share still trades after hours |
| Pure weekend | `X_we` | Friday 20:00 | Sunday 18:00 | no conventional venue quotes the share |
| Sunday evening | `X_sun` | Sunday 18:00 | Sunday 20:00 | the index futures trade again |

The sample covers 10 tokens and 71 weekends (710 observations) from July 2025 to December 2026, and 657 observations on 68 weekends after the exclusions.

**Main finding.** During Friday's extended session the token relays the share.
The return of the pure weekend agrees with the sign of the gap in 56.3% of the cases (permutation p = 0.032, 0.064 after a Holm adjustment over three windows).
Out of sample, the tokens add about two points of accuracy (95% interval 0.0 to 4.8) to public information (Bitcoin, index futures, the share after hours).
This gain is fragile. It falls to 0.3 points without the seven weekends whose futures prices are missing in the Yahoo data.
Complementary analyses show that the weekend return is also related to the size of the gap, and that a sample of 68 weekends can only detect an agreement of about 58% or more reliably.

**Deliverables.** The paper is [`paper/do_tokenized_markets_lead.pdf`](paper/do_tokenized_markets_lead.pdf). The recording (14 minutes) is [`recording.mp4`](recording.mp4). It is also on YouTube: https://youtu.be/18Fgk35lrB0

## Quick start

Python 3.11 or later, and scikit-learn 1.8 to 1.10. The results were produced with Python 3.11 and scikit-learn 1.9.

```
pip install -r requirements.txt
python run_all.py
```

This rebuilds the panel, every result, the figure and the tables from the frozen data, without internet access and without any API key.
It takes about six minutes on a laptop with 8 logical cores, and needs no GPU, no paid service and no other special resource. On Nuvolos (1 CU, Python 3.12), it takes about five minutes.
Two runs give the same numbers, because every random draw uses the seed of `code/settings.py`.
On another operating system, a few log-loss and AUC values can differ in the last decimal shown, because of the rounding of the computer. The accuracies and the conclusions stay the same.
The terminal shows the main tables only. The full output of every stage is written to `run_log.txt`, and a script that is run alone, for example `python code/3_test_token_signal.py`, prints all its tables.
A stage can give a warning, kept in `run_log.txt`. It depends on the versions installed. In stage 3, a single fit does not fully converge, and another solver gives the same forecasts. The other messages only announce a change in a future version of a package.

## The data: frozen by default, live on request

**The results of the paper use fixed data.** They are in `data/frozen/`, they are part of this repository, and no script ever writes there.

| | |
|---|---|
| Downloaded on | 11 December 2026 (15 December 2026 for the three ETF tokens and their funds) |
| First and last weekend | Friday 11 July 2025 and Friday 4 December 2026 (the exclusions remove the first one, so the sample starts on 18 July 2025) |
| Why they are frozen | anyone can check the numbers of the paper, and Yahoo Finance only keeps two years of hourly prices, so the first weekends will no longer be downloadable from the summer of 2027 |

**To run the same analysis on fresh prices**, change one line of `code/settings.py` and run the project again:

```
USE_LIVE_DATA = True
```

`run_all.py` then starts with a download, which needs internet access and takes about eight minutes.
The first download copies the frozen files to `data/live/` and adds the new hours to them, and the results go to `results_live/`.
The frozen data and the results of the paper are left untouched. The new numbers will differ from the paper, because every weekend that has reopened since then is added.

| Files | Source | Content |
|---|---|---|
| `bybit_*` | Bybit public API | hourly prices of the ten tokenized shares, in USDT |
| `kraken_*` | Kraken public API | hourly prices of the ETF tokens SPYx, QQQx and GLDx, built from every trade, in US dollars (used only in a check) |
| `ref_*` | Yahoo Finance, through `yfinance` | daily prices of the shares and of the funds SPY, QQQ and GLD |
| `ext_*` | Yahoo Finance, through `yfinance` | hourly prices of the shares and funds, extended session included |
| `ctrl_*` | Yahoo Finance, through `yfinance` | hourly prices of the S&P 500 and Nasdaq-100 futures, Bitcoin and USDT |
| `events.csv` | Yahoo Finance, through `yfinance` | earnings and ex-dividend dates |

**Licence and terms of use.** All the data come from free, public endpoints that require no account. This repository gives no open licence on them.
They are included in this repository only so that the results can be reproduced for academic assessment. They must not be redistributed for commercial use.
They remain the property of their providers and are subject to their terms of use:
[Bybit](https://www.bybit.com/en/terms-service/), [Kraken](https://www.kraken.com/legal) and [Yahoo](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html).
`yfinance` is an unofficial tool that is not affiliated with Yahoo.

## The stages

Each stage is a separate script that reads what the previous one wrote. It can be run on its own from the root of the repository, for example `python code/2_build_panel.py`.

| Stage | Script | What it does | Writes |
|---|---|---|---|
| 1 | `code/1_download_data.py` | downloads fresh prices, only when `USE_LIVE_DATA` is `True` | `data/live/` |
| 2 | `code/2_build_panel.py` | turns the raw prices into one row per token and weekend | `results/panel.csv` |
| 3 | `code/3_test_token_signal.py` | sign agreement, permutation tests, nested logistic regressions, checks | twelve tables in `results/` |
| 4 | `code/4_compare_course_methods.py` | the other methods of the course on the same splits | tables in `results/` |
| 5 | `code/5_complementary_analyses.py` | where the models are wrong, size of the gap, power of the test, types of weekends | eight tables in `results/` |
| 6 | `code/6_make_figures_and_tables.py` | figure and tables of the paper | `figures/`, `paper/tables/` |

## Repository structure

```
run_all.py                       runs every stage in order
requirements.txt                 the Python packages
code/
  settings.py                    frozen or live data, tokens, hours of the windows, exclusion rules, seed
  shared_functions.py            the clean sample, the out-of-sample splits, the permutation test and the bootstrap
  1_download_data.py ... 6_make_figures_and_tables.py
notebooks/                       the project explained step by step, with its results (to read after the README)
  01_raw_data.ipynb                         the raw files, and whether the tokens trade at weekends
  02_from_prices_to_panel.ipynb             one row of the panel built by hand, and the exclusions
  03_does_the_token_predict_the_gap.ipynb   the permutation test, the regressions and the checks
  04_course_methods_and_errors.ipynb        the other methods of the course, the errors, the size of the gap, the power
data/frozen/                     the raw files of the paper, never modified
results/                         the tables written by the scripts
figures/                         the figure of the paper, written by stage 6
paper/                           the paper in PDF, and tables/ with its tables (written by stage 6)
recording.mp4                    the presentation of the project (14 minutes)
supplementary/                   optional reading, not needed to run the project
```

## Supplementary documentation

The paper and this README are enough to understand the project and to run it. Two short files give more details:

- [`supplementary/PIPELINE.md`](supplementary/PIPELINE.md): how the raw prices become the sample, and which file holds each result
- [`supplementary/analysis_plan.md`](supplementary/analysis_plan.md): the plan of the analysis, its hypotheses and what was left out

## Use of AI tools and of the course material

The code was drafted with Claude (Anthropic) at the author's request and Claude also helped with the text. DeepL translated text during the writing of the paper. The appendix of the paper declares this use.
Three marks in the code show where an idea comes from:

- `# Course, Lecture N`: the method is taught in the course file named on the line, and the comment says what is different here
- `<- AI (Claude)`: an idea proposed by Claude that is not in the course, with the reason for it
- `# <- TA`: a check asked by the teaching assistant
