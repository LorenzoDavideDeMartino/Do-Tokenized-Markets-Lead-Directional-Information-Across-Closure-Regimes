# From raw data to results, step by step

This file describes every transformation of the data, in the order in which the code applies it. Nothing happens in the code that is not written here.
The numbers are those of the frozen data (last weekend used: Friday 4 December 2026).

```
data/frozen/  --(2_build_panel.py)-->  results/panel.csv  --(shared_functions.py: exclusions)-->  sample of 657 rows
sample        --(3_test_token_signal.py)-->          tests of the paper                  --> results/
sample        --(4_compare_course_methods.py)-->     methods of the course               --> results/
sample        --(5_complementary_analyses.py)-->     errors, size, power, weekend types  --> results/
results/      --(6_make_figures_and_tables.py)-->    figures/ and paper/tables/
```

## Names used in the code and in the paper

The code uses full names. The paper uses a short notation, because it has to fit in equations and tables. All times are New York times.

| Column of `results/panel.csv` | In the paper | Meaning |
|---|---|---|
| `token_return_extended_session` | `X_ext` | token return, Friday 16:00 to 20:00, the extended session of the share |
| `token_return_weekend` | `X_we` | token return, Friday 20:00 to Sunday 18:00, the pure weekend |
| `token_return_sunday_evening` | `X_sun` | token return, Sunday 18:00 to 20:00, after the futures reopen |
| `token_return_friday_to_sunday` | `X_tot` | token return, Friday 16:00 to Sunday 20:00 |
| `token_return_sunday_night` | `X_late` | token return, Sunday 20:00 to 04:00 on the reopening day (described only) |
| `token_return_premarket` | `X_pre` | token return, 04:00 to 09:00 on the reopening day (described only) |
| `reopening_gap` | `gap` | open of the reopening day / Friday's close - 1, for the share |
| `gap_is_positive` | `y` | 1 if the gap is positive, 0 otherwise (created by `load_clean_sample`) |
| `reopening_day_return` | | close / open - 1 of the reopening day, for the share |
| `share_return_after_hours` | share after hours | the share's own return on Friday from 16:00 to its last price before 20:00 |
| `bitcoin_return_weekend`, `usdt_return_weekend` | Bitcoin, USDT | returns over the pure weekend |
| `sp500_futures_return_sunday`, `nasdaq_futures_return_sunday` | ES, NQ | returns of the index futures, from Friday's last price (usually 17:00) to Sunday 20:00 |
| `weekend_hours_with_trades` | | hours of the pure weekend in which the token traded (46 at most) |
| `price_age_friday_20h`, `price_age_sunday_18h` | | hours since the last trade of the token at the two ends of the pure weekend |
| `bitcoin_return_sunday_evening` | | return of Bitcoin, Sunday 18:00 to 20:00 (used only in a check) |
| `futures_prices_missing` | | true if the file has no futures price on Sunday from 18:00 to 20:00 |
| `share_last_price_hour` | | hour of the share's last price on Friday evening (20, mostly 19 in winter, rarely 17) |
| `token_return_until_share_stops` | | token return, Friday 16:00 to that hour (used only in a check) |
| `weekend_value_traded` | | value traded over the pure weekend, in USDT on Bybit and in US dollars on Kraken |

## Stage 1. Download (`code/1_download_data.py`), only for live data

The paper does not run this stage: its data are frozen in `data/frozen/`. The stage runs when `USE_LIVE_DATA = True` in `code/settings.py`, and it writes in `data/live/`.

| File | Source | Content |
|---|---|---|
| `bybit_<TOKEN>_60.csv` | Bybit public API | hourly candles of the ten tokens, in USDT: open, high, low, close, volume, turnover |
| `kraken_<TOKEN>_60.csv` | Kraken public API | hourly candles of the ETF tokens SPYx, QQQx, GLDx, in US dollars: close (last trade of the hour), volume, turnover, trades |
| `ref_<SHARE>_1d.csv` | Yahoo Finance | daily prices of the ten shares and of the three funds (SPY, QQQ, GLD) |
| `ext_<SHARE>_60.csv` | Yahoo Finance | hourly prices of the shares and funds, extended session included |
| `ctrl_BTC-USD_60.csv`, `ctrl_USDT-USD_60.csv`, `ctrl_ESF_60.csv`, `ctrl_NQF_60.csv` | Yahoo Finance | hourly Bitcoin, USDT, S&P 500 futures and Nasdaq-100 futures |
| `events.csv` | Yahoo Finance | earnings and ex-dividend dates of the ten shares, ex-dividend dates of SPY and QQQ |

1. **Times.** Every time is stored in Unix seconds (seconds since 1 January 1970, UTC). An hourly candle is stamped with the hour at which it opens.
2. **Bybit** returns 1000 candles per request, so the code asks for the 1000 hours before the oldest one received until it reaches the listing date.
3. **Kraken** only keeps the last 720 hourly candles, so the code downloads every trade since the listing and groups the trades by hour.
4. **Yahoo Finance** only keeps two years of hourly prices. The first live download therefore starts from a copy of the frozen files, and every download adds its new hours to the files. When an hour is in both, the new download wins, because the last hour on disk was often incomplete. The daily prices are replaced as a whole.

## Stage 2. One row per token and weekend (`code/2_build_panel.py`)

1. **Time zone.** Every time is converted to New York time, so that the windows follow US market hours, daylight saving time included.
2. **Price at a moment.** The price "at 20:00" is the close of the last candle that has ended by 20:00 (the candle stamped 19:00). For a token, only candles with trades count, so a price is always a real trade. The public series need no such filter.
3. **Weekends.** Every Friday on which the token has a candle, up to `LAST_FRIDAY`, is a candidate. A Friday is skipped if the share did not trade that day (Good Friday) or if its reopening day is not in the data yet.
4. **Reopening day.** The next day with a daily price of the share: a Monday, or a Tuesday after a holiday (49 rows of the final sample).
5. **Minimum of trades.** The pure weekend has 46 hourly candles, or 47 when the clocks go back. If fewer than 3 of them have trades, the weekend is skipped for that token, because its weekend price would be stale.
6. **Token returns.** For a window from a to b: price at b / price at a - 1. The six windows are in the table of names above.
7. **Target.** The reopening gap, from the daily prices. The return of the reopening day is only used to look for a reversal.
8. **Public information.** Bitcoin and USDT over the pure weekend, the two futures until Sunday 20:00, and the share after hours: from the last regular hourly bar (stamped 15:30, it ends at 16:00) to the last after-hours bar that has ended by 20:00. Three facts about these prices:
   - The futures are closed from Friday 17:00 to Sunday 18:00. Their price "at 18:00" is therefore the last one of Friday, and their return contains the whole move of the weekend.
   - Yahoo has no futures price on Sunday evening for 7 weekends of the final sample (69 rows). Both ends then use Friday's price, so the return is exactly 0. The column `futures_prices_missing` marks these rows.
   - Yahoo's hourly bars of the shares stop at 19:00 New York time in winter. In 211 rows of the final sample the share's last price is before 20:00, while the token is followed until 20:00.
9. **Liquidity.** Hours with trades, age of the two prices (0 when the last hour had trades) and value traded.
10. **Facts used for the exclusions.** `event_on_reopening_day` (earnings or ex-dividend), `half_day_friday` (28 November 2025 and 27 November 2026, when the exchange closed at 13:00), `sessions_since_listing` (US sessions from the token's first trade to this Friday).
11. **Venue.** "Bybit" for the ten tokens and "Kraken" for the ETF tokens.

Result: `results/panel.csv`, 836 rows. The ten Bybit tokens give 710 rows on 71 weekends, and the ETF tokens 126 rows (SPYx 46, QQQx 43, GLDx 37).

## The sample of every analysis (`load_clean_sample` in `code/shared_functions.py`)

The main analysis keeps the ten Bybit tokens. The ETF tokens are added only for the checks of stage 3, step 9 (836 rows, 778 after the same exclusions).

| Step | Rows left |
|---|---|
| Panel | 710 |
| Without an earnings release or an ex-dividend date on the reopening day | 691 |
| Without zero gaps, `abs(gap) < 1e-6` (they have no sign) | 687 |
| Without the two half-day Fridays (no extended session) | 669 |
| Without the weekends before the 10th session of a token | 657 (68 weekends) |

An earnings release moves the price for a known reason. The ex-dividend days are left out as a precaution, because Yahoo Finance already corrects its prices for dividends.

The outcome `gap_is_positive` is 1 in 52.7% of the rows.

## Stage 3. The tests of the paper (`code/3_test_token_signal.py`)

1. **Sign agreement.** For a window, the share of rows in which the return of the token and the gap have the same sign. Nothing is estimated.
2. **Permutation test by weekend** -> `sign_agreement_by_window.csv`. The data are put in a table with one row per weekend and one column per token. The rows of the gap table are shuffled, so each weekend receives the ten gaps of a weekend drawn at random, and the agreement is computed again. After 10,000 shuffles, the p-value is the share of shuffles with an agreement at least as high as the real one, counting the real one as a shuffle: (k + 1) / (10,000 + 1). Shuffling whole weekends keeps the link between the ten tokens of a weekend.
3. **Holm adjustment.** The p-values of the three main windows (extended session, pure weekend, Friday to Sunday) are sorted. The smallest is multiplied by 3, the next by 2, the last by 1, and an adjusted p-value is never below the previous one.
4. **Each token alone** -> `sign_agreement_by_token.csv`. Same test for the pure weekend, token by token. In each shuffle the best agreement among the ten tokens is kept, and the p-value of a token compares its agreement with that best of ten.
5. **Logistic regressions A to I.** The predictors are standardised with the mean and standard deviation of the training rows, then a logistic regression is fitted (scikit-learn, almost no penalty, C = 1000). The forecast is 1 when the predicted probability of a rise is above 50%.
6. **Out-of-sample evaluation.** Weekends always stay whole.
   - 80/20 -> `logistic_accuracy_test_part.csv`, with the coefficients. The first 54 weekends (522 rows) train, the last 14 (135 rows) test.
   - Walk-forward -> `logistic_accuracy_walk_forward.csv`. For each of the last 34 weekends, train on all the weekends before it and predict it, which gives 330 forecasts.
   - Benchmark: the majority class, the outcome most frequent in the training rows, scored on the same rows as the model.
7. **Bootstrap intervals** -> `logistic_accuracy_differences.csv`. For two forecasts on the same rows, the accuracy difference is recomputed on 10,000 samples of whole weekends drawn with replacement. The 2.5% and 97.5% quantiles give the 95% interval.
8. **Rival explanations** -> `rival_explanations.csv`. Each weekend, the mean over the tokens is subtracted from the token returns and from the gaps, and the two specific parts are compared with the permutation test. The reversal test counts the reopening days that go against their gap.
9. **Checks asked by the teaching assistant** (added after the results had been read).
   - Token fixed effects -> `check_token_fixed_effects.csv`. B, C, H and I fitted again with one 0/1 column per token (all tokens but one), on the ten tokens and on the thirteen assets.
   - Liquidity -> `check_liquidity.csv`. The permutation test of the pure weekend on the rows whose two prices come from a trade in the last hour, without the 20% least traded weekends of each token, and in each third of value traded (weekends ranked within each token).
   - ETF tokens -> `check_etf_tokens.csv`. The same test on the thirteen assets together, the three ETF tokens together and each one alone.

10. **Checks added after a review by Claude** (24 December 2026).
   - Gain of the tokens -> `check_gain_of_the_tokens.csv`. H and I in the walk-forward again, with one data choice changed at a time: without the weekends that have no futures price, with Bitcoin also followed from Sunday 18:00 to 20:00, with the token stopped on Friday at the last price of the share, and without the weekend that has the largest gaps (added on 26 December 2026). The walk-forward starts in the middle of the weekends, so without this weekend it starts one weekend earlier.
   - Pure weekend over time -> `check_weekend_agreement_over_time.csv`. The permutation test on the first 34 weekends, on the last 34 (those predicted in the walk-forward) and without the weekends that have no futures price. The cut in two halves is exploratory.
11. **The sample in numbers** -> `sample_description.csv`. The medians, the correlation and the counts quoted in the data section of the paper.

## Stage 4. The methods of the course (`code/4_compare_course_methods.py`)

All models use the eight predictors of specification I and the same splits, benchmark and bootstrap as stage 3.

1. **Settings by cross-validation.** On the training rows only, with five folds made of whole weekends (`GroupKFold`). LASSO and ridge choose their penalty among 20 values on the log-loss. The tree (depth 1 to 3, at least 20 or 50 rows per leaf) and AdaBoost on trees of depth 1 (50 or 200 rounds, learning rate 0.1 or 1) are chosen on the Brier score, and so are the k nearest neighbours (k = 15, 35 or 75), bagging (100 trees, at least 20 or 50 rows per leaf) and the neural network (one hidden layer of 8 neurons, penalty 1, 10 or 100).
2. **Gaussian process classifier.** RBF kernel on standardised predictors. Its scale and length maximise the likelihood of the training rows.
3. **Scores** -> `course_methods_accuracy.csv`, `course_methods_probability_scores.csv`. Accuracy, and for the probabilities the Brier score (p - y)^2 and the log-loss, with bootstrap intervals of the differences. The 330 walk-forward forecasts of every model are kept in `course_methods_forecasts.csv` for stage 5.
4. **What the penalties keep** -> `lasso_and_ridge_coefficients.csv`. The share of the 34 walk-forward fits in which LASSO gives each predictor a non-zero coefficient, and the coefficients fitted on the first 80% of the weekends.
5. **Inside the trees** -> `decision_tree_rules.txt`, `tree_and_adaboost_importance.csv`. Tree and AdaBoost fitted on the first 80% of the weekends: chosen settings, rules and importances.
6. **Principal components** -> `pca_explained_variance.csv`, `pca_loadings.csv`, `pca_tests.csv`. A table of the pure weekend returns with one row per weekend and one column per token. A missing cell gets the mean of the other tokens of that weekend. Each column is standardised and a PCA is fitted. The first component is turned back into returns, which splits each token's move into a common part and the rest, and both parts are tested against the gap with the permutation test.
7. **By size of the move (exploratory)** -> `sign_agreement_by_move_size.csv`. Rows split into five groups of equal size by the size of the token's move, with the agreement and the permutation p-value of each group.

## Stage 5. Complementary analyses (`code/5_complementary_analyses.py`)

Decided on 24 December 2026, after the results above had been read, and written in `analysis_plan.md` before being run.

1. **Classification scores** -> `classification_scores.csv`. For each model, on the 330 walk-forward forecasts: the four cells of the confusion matrix (the positive class is a rise), precision, recall, F1 and AUC.
2. **Errors of the logistic regression** -> `logistic_errors_by_group.csv`. Accuracy of the model with eight predictors by size of the gap (thirds), by direction, by confidence (thirds of the distance between the probability and 50%) and by token, with a bootstrap interval over weekends.
3. **Size of the gap** -> `pass_through_slopes.csv`. Linear regressions of the gap (not of its sign) on the token returns, then with public information, on all rows and without the 1% largest gaps. The intervals come from the bootstrap over weekends: each sample of weekends gives new slopes. In `pass_through_own_bitcoin_slopes.csv`, each share also has its own constant and its own Bitcoin slope (added after the review by Claude).
4. **Size of the gap, out of sample** -> `pass_through_out_of_sample.csv`. In the walk-forward, 1 - (sum of squared errors of the regression) / (sum of squared errors of the average past gap).
5. **Without the weekend that has the largest gaps** -> `check_without_largest_weekend.csv`. A regression minimises squared errors, so one date with very large gaps can decide the slope and the R squared. The weekend of 20 November 2026 is such a date (NVDA opened 33% higher). The sign agreement, the slopes and the out-of-sample R squared are computed with all the weekends, then without this one. The date is found by the code: it has the largest average size of the gaps. Added on 26 December 2026, after all the results had been read.
6. **Power of the permutation test** -> `power_of_permutation_test.csv`. For each strength b, 1000 artificial samples: signal = b x real gap + real token returns of another weekend, both in standard deviations. An empty cell stays empty. The table gives the average sign agreement and the share of samples in which the permutation test (1000 shuffles) has a p-value below 5%.
7. **Types of weekends** -> `weekend_types_bic.csv`, `weekend_types.csv`. Gaussian mixtures with 1 to 5 groups on three standardised numbers per weekend (Bitcoin return, average token return, spread between tokens). The BIC chooses the number of groups, then the table describes each group and its sign agreement.

## Stage 6. Figures and tables (`code/6_make_figures_and_tables.py`)

Reads the files above and writes `figures/fig_permutation.pdf` (Figure 1 of the paper), `figures/fig_edges.pdf` and `figures/fig_size.pdf` (recording only), and the four tables `tab_specs.tex`, `tab_size.tex`, `tab_checks.tex` and `tab_methods.tex` in `paper/tables/`. No result is typed by hand. Only the labels are, for example the number of weekends and the date of the largest weekend.

## Randomness

Every random draw starts from the seed 20261220, and each test creates its own generator from it, so two runs on the same computer give the same results to the last digit.
