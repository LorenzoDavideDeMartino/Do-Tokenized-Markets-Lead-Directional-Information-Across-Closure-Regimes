# From raw data to results

*Supplementary documentation. The paper and the README are enough to understand the project and to run it. This file is for a reader who wants to check a step.*

```
data/frozen/  ->  stage 2  ->  results/panel.csv  ->  exclusions  ->  657 rows  ->  stages 3 to 5  ->  results/
results/      ->  stage 6  ->  figures/ and paper/tables/
```

## Names in the code and in the paper

All times are New York times. The other columns of the panel serve the checks and the exclusions. They are built at the end of `code/2_build_panel.py`.

| Column of `results/panel.csv` | In the paper | Meaning |
|---|---|---|
| `token_return_extended_session` | `X_ext` | token, Friday 16:00 to 20:00 |
| `token_return_weekend` | `X_we` | token, Friday 20:00 to Sunday 18:00, the pure weekend |
| `token_return_sunday_evening` | `X_sun` | token, Sunday 18:00 to 20:00 |
| `token_return_friday_to_sunday` | `X_tot` | token, Friday 16:00 to Sunday 20:00 |
| `token_return_sunday_night` | `X_late` | token, Sunday 20:00 to 04:00 on the reopening day (described only) |
| `token_return_premarket` | `X_pre` | token, 04:00 to 09:00 on the reopening day (described only) |
| `reopening_gap` | `g` | share, open of the reopening day / Friday's close - 1 |
| `gap_is_positive` | `y` | 1 if the gap is positive, 0 otherwise |
| `share_return_after_hours` | share after hours | share, Friday 16:00 to its last price before 20:00 |
| `bitcoin_return_weekend`, `usdt_return_weekend` | Bitcoin, USDT | the pure weekend |
| `sp500_futures_return_sunday`, `nasdaq_futures_return_sunday` | ES, NQ | Friday's last price to Sunday 20:00 |

## From prices to one row per token and weekend (stage 2)

1. **Time.** Every time is converted to New York time, daylight saving time included.
2. **Price at a moment.** The price at 20:00 is the close of the last hourly candle that has ended by 20:00. For a token, only candles with trades count.
3. **Weekends.** Every Friday on which the share and the token traded. The reopening day is the next day with a price of the share, a Monday or a Tuesday after a holiday.
4. **Minimum of trades.** A weekend is skipped if the token traded in fewer than 3 hours of the pure weekend.
5. **Returns.** Price at the end of the window / price at its start - 1.
6. **Futures.** They are closed from Friday 17:00 to Sunday 18:00, so their return contains the whole weekend. Yahoo has no price on Sunday evening for 7 weekends (69 rows). Their return is then 0, and the column `futures_prices_missing` marks these rows.
7. **Share after hours.** Yahoo's hourly prices stop before 20:00 in 211 rows, mostly at 19:00 in winter.
8. **Trading activity.** The panel also keeps the hours with trades, the age of the two weekend prices and the value traded.

The panel has 836 rows: 710 for the ten Bybit tokens and 126 for the three ETF tokens of Kraken, which are used only in a check.

## The exclusions (`load_clean_sample` in `code/shared_functions.py`)

| Step | Rows left |
|---|---|
| Ten Bybit tokens | 710 |
| Without an earnings release or an ex-dividend date on the reopening day | 691 |
| Without zero gaps, which have no sign | 687 |
| Without the two half-day Fridays after Thanksgiving | 669 |
| Without the weekends before the 10th session of a new token | 657 (68 weekends) |

## Where each result is written

| Stage | Question | Files in `results/` |
|---|---|---|
| 3 | Does the token have the sign of the gap? | `sign_agreement_by_window.csv`, `sign_agreement_by_token.csv` |
| 3 | Does a logistic regression predict the sign out of sample? | `logistic_accuracy_test_part.csv`, `logistic_accuracy_walk_forward.csv`, `logistic_accuracy_differences.csv` |
| 3 | Is it only the common mood of the weekend, or an overreaction? | `rival_explanations.csv` |
| 3 | Do the results hold when one choice changes? | the files `check_*.csv`, except `check_without_largest_weekend.csv` |
| 3 | What does the sample look like? | `sample_description.csv` |
| 4 | Do the other methods of the course do better? | `course_methods_*.csv`, `lasso_and_ridge_coefficients.csv`, `decision_tree_rules.txt`, `tree_and_adaboost_importance.csv` |
| 4 | What do the tokens have in common? | `pca_*.csv` |
| 4 | Does a larger move say more? | `sign_agreement_by_move_size.csv` |
| 5 | Where is the model wrong? | `classification_scores.csv`, `logistic_errors_by_group.csv` |
| 5 | Does the token predict the size of the gap? | `pass_through_*.csv`, `check_without_largest_weekend.csv` |
| 5 | What could 68 weekends have missed? | `power_of_permutation_test.csv` |
| 5 | Are there types of weekends? | `weekend_types_bic.csv`, `weekend_types.csv` |

The methods are explained in Section 3 of the paper, and the comments of each script give the settings.
Every random draw starts from the seed 20261220, so two runs on the same computer give the same results.

## Fresh data (stage 1)

The paper does not use this stage. With `USE_LIVE_DATA = True` in `code/settings.py`, it downloads new prices to `data/live/`.
Bybit gives the hourly candles of the ten tokens. Kraken only keeps the last 720 candles, so the code downloads every trade and groups them by hour.
Yahoo Finance only keeps two years of hourly prices, so new hours are added to a copy of the frozen files.
