# From raw data to results, step by step

This file describes every transformation of the data, in the order in which the
code applies it. Nothing happens in the code that is not written here. Numbers
in brackets are those of the data downloaded up to 11 December 2026.

```
data/brut/  --(2_panel.py)-->  resultats/panel.csv  --(common.py: exclusions)-->  sample of 657 rows
                                                       --(3_analyse.py)-->  tests of the paper
                                                       --(4_methods.py)-->  methods of the course
resultats/  --(5_figures.py)-->  figures/ and paper/tables/
```

## Stage 1. Download (`code/1_collecte.py`)

| File in `data/brut/` | Source | Content |
|---|---|---|
| `bybit_<TOKEN>_60.csv` | Bybit public API | hourly candles of the ten tokens, in USDT: open, high, low, close, volume, turnover |
| `kraken_<TOKEN>_60.csv` | Kraken public API | hourly candles of the ETF tokens SPYx, QQQx, GLDx, in USD, built from every trade: close (last trade of the hour), volume, turnover, trades. Used only in a check |
| `ref_<SHARE>_1d.csv` | Yahoo Finance | daily open and close of the ten shares and of the three ETFs (SPY, QQQ, GLD) |
| `ext_<SHARE>_60.csv` | Yahoo Finance | hourly prices of the shares and ETFs, after-hours session included |
| `ctrl_BTC-USD_60.csv`, `ctrl_USDT-USD_60.csv`, `ctrl_ESF_60.csv`, `ctrl_NQF_60.csv` | Yahoo Finance | hourly Bitcoin, USDT, E-mini S&P 500 and Nasdaq-100 futures |
| `events.csv` | Yahoo Finance | earnings and ex-dividend dates of the ten shares, ex-dividend dates of SPY and QQQ |

Every time is stored in Unix seconds (seconds since 1 January 1970, UTC). An
hourly candle is stamped with the hour at which it opens. Bybit only returns
1000 candles per request, so the code asks for the 1000 hours before the oldest
one received until it reaches the listing date. Bybit files are merged with what
is already on disk. Kraken's candle API keeps only the last 720 hours, so for the
ETF tokens the code downloads every trade since the listing and groups the
trades by hour. The files are never edited by hand.

The data are frozen: `LAST_FRIDAY = "2026-12-04"` in `code/config.py` is the last
weekend used, so downloading again does not change the results unless it is
moved.

## Stage 2. One row per token and weekend (`code/2_panel.py`)

1. **Time zone.** Every time is converted to New York time, so that the windows
   follow US market hours, daylight saving time included.
2. **Price at a moment.** The price "at 20:00" is the close of the last candle
   that has ended by 20:00 (the candle stamped 19:00). For a token, only candles
   with trades count, so a price is always a real trade. Bitcoin, USDT and the
   futures always trade, so no such filter is needed.
3. **Weekends.** Every Friday on which the token has a candle, up to
   `LAST_FRIDAY`, is a candidate. A Friday is skipped if the share did not trade
   that day (Good Friday) or if its reopening day is not in the data yet.
4. **Reopening day.** The next day with a daily price of the share: a Monday, or
   a Tuesday after a holiday (49 rows of the final sample).
5. **Liquidity rule.** The pure weekend (Friday 20:00 to Sunday 18:00) has 46
   hourly candles. If fewer than 3 of them have trades, the weekend is skipped
   for that token, because its weekend price would be stale.
6. **Token returns.** For a window from a to b, `price at b / price at a - 1`:

   | Column | Window (New York time) |
   |---|---|
   | `X_ext` | Friday 16:00 to 20:00, the share's after-hours session |
   | `X_we` | Friday 20:00 to Sunday 18:00, the pure weekend |
   | `X_sun` | Sunday 18:00 to 20:00, after the futures reopen |
   | `X_total` | Friday 16:00 to Sunday 20:00 |
   | `X_late` | Sunday 20:00 to 04:00 on the reopening day (described only) |
   | `X_pre` | 04:00 to 09:00 on the reopening day (described only) |

7. **Target.** `gap` = open of the reopening day / Friday close - 1, from the
   daily prices. `open_to_close` = close / open - 1 on the reopening day, used
   only to look for a reversal.
8. **Public information.** `btc_we` and `usdt_we` over the pure weekend,
   `es_sun` and `nq_sun` from Sunday 18:00 to 20:00. `stock_ext` is the share's
   own after-hours return: from the last regular hourly bar (stamped 15:30, ends
   at 16:00) to the last after-hours bar that has ended by 20:00.
9. **Liquidity.** `active_hours_we` (hours with trades in the pure weekend),
   `price_age_fri20` and `price_age_sun18` (hours since the last trade at the two
   ends of the pure weekend, 0 when the last hour had trades) and `turnover_we`
   (value traded over the pure weekend, USDT on Bybit, USD on Kraken).
10. **Facts used for the exclusions.** `event_on_reopening_day` (earnings or
   ex-dividend on the reopening day), `half_day_friday` (28 Nov 2025 and 27 Nov
   2026, when the exchange closed at 13:00), `sessions_since_listing` (US
   sessions from the token's first trade to this Friday).
11. **Venue.** `venue` is "Bybit" for the ten tokens and "Kraken" for the ETF tokens.

Result: `resultats/panel.csv`, 836 rows: 710 rows of the ten Bybit tokens on 71
weekends, and 126 rows of the ETF tokens (SPYx 46, QQQx 43, GLDx 37).

## The sample of every analysis (`load_clean_sample` in `code/common.py`)

The main analysis keeps the ten Bybit tokens (`venue == "Bybit"`). The ETF
tokens are added only for the checks of stage 3, step 9 (836 -> 778 rows after
the same exclusions).

| Step | Rows left |
|---|---|
| Panel | 710 |
| Without an earnings release or ex-dividend date on the reopening day (the gap is then mechanical) | 691 |
| Without zero gaps, `abs(gap) < 1e-6` (no sign) | 687 |
| Without the two half-day Fridays (no extended session) | 669 |
| Without the first 10 sessions after a token was listed | 657 (68 weekends) |

The outcome is `y = 1` if the gap is positive, 0 otherwise (52.7% of rows are 1).

## Stage 3. The tests of the paper (`code/3_analyse.py`)

1. **Sign agreement.** For a window, the share of rows in which the token's
   return and the gap have the same sign. Nothing is estimated.
2. **Permutation test by weekend.** The data are put in a table with one row
   per weekend and one column per token. The rows of the gap table are shuffled,
   so each weekend receives the ten gaps of another weekend, and the agreement
   is computed again. After 10,000 shuffles, the p-value is the share of
   shuffles with an agreement at least as high as the real one, counting the
   real one as a shuffle: (k + 1) / (10,000 + 1). Shuffling whole weekends keeps
   the link between the ten tokens of a weekend. -> `permutation.csv`
3. **Holm adjustment.** The p-values of the three main windows (`X_ext`, `X_we`,
   `X_total`) are sorted. The smallest is multiplied by 3, the next by 2, the
   last by 1, and an adjusted p-value is never below the previous one.
4. **Each token alone.** Same test for `X_we` token by token. In each shuffle the
   best agreement among the ten tokens is kept, and a token's p-value compares
   its agreement with that best-of-ten. -> `per_token.csv`
5. **Logistic regressions A to I.** The predictors of each specification are
   standardised with the mean and standard deviation of the training rows, then
   a logistic regression is fitted (scikit-learn, almost no penalty, C = 1000).
   The forecast is 1 when the predicted probability of a rise is above 50%.
6. **Out-of-sample evaluation.** Weekends always stay whole.
   - 80/20: the first 54 weekends (522 rows) train, the last 14 (135 rows) test.
     -> `identification.csv`, with the coefficients of each model.
   - Walk-forward: for each of the last 34 weekends, train on all weekends
     before it and predict it, which gives 330 forecasts. -> `walk_forward.csv`
   - Benchmark: the majority class, the outcome most frequent in the training
     rows, scored on the same rows as the model.
7. **Bootstrap intervals.** For two forecasts on the same rows, the accuracy
   difference is recomputed on 10,000 samples of whole weekends drawn with
   replacement. The 2.5% and 97.5% quantiles give the 95% interval. ->
   `intervals.csv`
8. **Rival explanations.** Each weekend, the mean over the tokens is subtracted
   from the token returns and from the gaps, and the two specific parts are
   compared with the permutation test. The reversal test counts the reopening
   days on which the open-to-close return goes against the gap. ->
   `rival_tests.csv`

9. **Checks asked by the teaching assistant** (added after the results had
   been read).
   - Token fixed effects: B, C, H and I fitted again with one 0/1 column per
     token (all tokens but one), with the same splits, benchmark and bootstrap,
     on the ten tokens and on the thirteen assets. -> `fixed_effects.csv`
   - Liquidity: the permutation test of `X_we` on the rows whose two prices come
     from a trade in the last hour, without the 20% least traded weekends of
     each token, and in each third of value traded (weekends ranked within each
     token). -> `liquidity_checks.csv`
   - ETF tokens: the same test on the thirteen assets together, the three ETF
     tokens together and each one alone. -> `etf_checks.csv`

## Stage 4. The methods of the course (`code/4_methods.py`)

All models use the eight predictors of specification I and the same splits,
benchmark and bootstrap as stage 3.

1. **Settings by cross-validation.** On the training rows only, five folds made
   of whole weekends (`GroupKFold`). LASSO and ridge choose their penalty among
   20 values on the log-loss. The tree (depth 1 to 3, at least 20 or 50 rows per
   leaf) and AdaBoost on stumps (50 or 200 rounds, learning rate 0.1 or 1) are
   chosen on the Brier score.
2. **Gaussian process classifier.** RBF kernel on standardised predictors, its
   scale and length set by the likelihood of the training rows.
3. **Scores.** Accuracy, and for the probabilities the Brier score
   (p - y)^2 and the log-loss, with bootstrap intervals of the differences. ->
   `methods.csv`, `probabilities.csv`
4. **What LASSO keeps.** The share of the 34 walk-forward fits in which each
   predictor has a non-zero coefficient. -> `lasso_selection.csv`
5. **Inside the tree.** Tree and AdaBoost fitted once on the 80/20 training
   part: chosen settings, rules and importances. -> `tree_rules.txt`, `tree_adaboost.csv`
6. **By size of the move (exploratory).** Rows split into five groups of equal
   size by the absolute size of the token's move, agreement and permutation
   p-value in each. -> `by_size.csv`
7. **PCA.** A table of `X_we` with one row per weekend and one column per token.
   A missing cell gets the mean of the other tokens that weekend. Each column is
   standardised and a PCA is fitted. The first component is turned back into
   returns, which splits each token's move into a common part and the rest, and
   both parts are tested against the gap with the permutation test. -> `pca.csv`,
   `pca_loadings.csv`, `pca_tests.csv`

## Stage 5. Figures and tables (`code/5_figures.py`)

Reads the files above and writes `figures/fig_permutation.pdf` (Figure 1),
`figures/fig_edges.pdf` (recording only), `figures/fig_size.pdf` (recording only),
`paper/tables/tab_specs.tex` and `paper/tables/tab_methods.tex`. No number of
the paper is typed by hand.

## Randomness

Every random draw starts from the seed 20261220, and each test creates its own
generator from it, so two runs give the same results to the last digit.
