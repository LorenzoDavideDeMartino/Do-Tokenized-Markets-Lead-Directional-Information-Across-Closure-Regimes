# Analysis plan

**Project**: Do Tokenized Markets Lead? Directional Information Across Closure Regimes
**Author**: Lorenzo Davide De Martino

## Status of this document

This is an analysis plan, not a pre-registration. An earlier version of this
file was titled "pre-registration", but it was never dated before the data were
looked at, and the most recent 20% of weekends, meant as a sealed holdout, were
examined during the project. Every choice described below was therefore made
with knowledge of the data, which now run to 11 December 2026 (71 weekends).

The document records what was planned, what the code does, and why the two
differ. Section 7 lists every departure from the original plan. The history of
this file is in the git log (it was renamed from `preregistration.md`).

---

## 1. Sample

- Ten tokenized equities traded on Bybit, hourly candles, 71 weekends from
  July 2025 to the weekend of 4 December 2026 (710 token-weekend observations).
- **Split**: the logistic specifications are estimated on the oldest 80% of
  weekends and evaluated on the most recent 20% (135 observations on 14 dates). This test
  part is **not** a sealed holdout (see the status above). The main evidence is
  therefore the permutation test across all dates and the walk-forward
  evaluation (section 4).
- **Exclusions applied in the code**:
  - observations whose reopening day carries an earnings release or an
    ex-dividend date for the share (19 observations, leaving 691);
  - zero gaps, |gap| < 0.000001: the share reopened at Friday's close and the
    gap has no sign (4 observations, leaving 687);
  - the two Fridays on which NYSE closed at 13:00 (28 November 2025 and
    27 November 2026): the extended session then starts at 13:00, not 16:00,
    so `X_ext` would be mismeasured (18 observations, leaving 669);
  - weekends whose Friday comes before the token's 10th US trading session
    since its first trade on Bybit, while the market was being set up: the
    first weekend (11 July 2025) for all ten tokens and the second for MCD
    and TSLA (12 observations, leaving 657);
  - pure-weekend windows with fewer than 3 hourly candles carrying volume.
- **Kept**: the five long weekends on which the market reopens on Tuesday
  (Labor Day, Martin Luther King Day, Presidents' Day, Memorial Day), 50
  observations. The gap then spans one more day than the token's windows.

## 2. Variables

This document uses the short notation of the paper. The code uses full names, and `PIPELINE.md` gives the table that links the two.

| Name | Definition (New York time) |
|---|---|
| `X_ext` | token return, Friday 16:00 to 20:00 (US extended session) |
| `X_we` | token return, Friday 20:00 to Sunday 18:00 (no conventional venue quotes the share) |
| `X_sun` | token return, Sunday 18:00 to 20:00 (CME index futures have reopened) |
| `X_total` | token return, Friday 16:00 to Sunday 20:00 |
| `stock_ext` | the share's own return, Friday 16:00 to 20:00, from Yahoo hourly bars with extended hours (robustness) |
| `X_late` | token return, Sunday 20:00 to 04:00 on the reopening day (descriptive) |
| `X_pre` | token return, 04:00 to 09:00 on the reopening day, while the share trades in the pre-market (descriptive) |
| `gap` | open (reopening day) / close (Friday) − 1 of the underlying share |
| `y` | 1 if `gap` > 0, 0 otherwise |
| Controls | `btc_we`, `usdt_we` (Bitcoin and USDT over the pure weekend), `es_sun`, `nq_sun` (E-mini S&P 500 and Nasdaq-100 futures, from Friday's last price to Sunday 20:00) |

The pure weekend ends on Sunday at 18:00 because CME index futures reopen then.
`X_late` and `X_pre` cover the 13.5 hours between Sunday 20:00 and the open,
which the gap contains but the closure windows do not. They are reported to
show how the information builds up until the open, and are not predictors.

Hourly candles are stamped with the time they open. The price at a boundary is
therefore the close of the candle that ends at that boundary, and the Sunday
boundaries are set from the calendar date in New York time, so they stay at
18:00 and 20:00 on daylight-saving weekends.

## 3. Main hypothesis and specifications

**H1**: `X_we` predicts the sign of `gap` beyond the majority-class rate learned
on the past, and keeps its power once `X_ext` is controlled for.

- Logistic regression on standardised variables, compared with the majority
  class of the training weekends. The benchmark is the accuracy of that
  majority class on exactly the observations the model predicts, not its
  share in the training data (corrected on 11 December 2026: on the test part,
  rises were 53.3% of the training gaps but only 50.4% of the test gaps).
- Nested specifications: (A) `X_ext` alone, (B) `X_we` alone, (C) both,
  (D) both plus `btc_we` and `usdt_we`.
- If the edge of (B) disappears in (C), the predictive power came from Friday's
  extended session rather than from the weekend. That is a result, and it is
  reported as such.

**Robustness, coded**: (E) is (D) plus `X_sun`, `es_sun` and `nq_sun`. Once
index futures trade again on Sunday evening, does the token still add
anything? It was chosen before any accuracy with `X_sun` was looked at, and is
not part of the main identification. `es_sun` and `nq_sun` are almost
collinear (correlation 0.97), so their separate coefficients are not read.

**Robustness, coded**: (F) is `stock_ext` alone, the share's own return over
Friday's extended session (Yahoo hourly bars with extended hours), and (G) is
(C) plus `stock_ext`. Without it, the token could simply be copying the share's
after-hours price. Yahoo reports no volume outside regular hours, and the last
after-hours bar is often missing, so the window sometimes ends at 19:00.

**Robustness, coded, added after the other results had been read**: (H) is the
public information available before the reopening, `btc_we`, `usdt_we`,
`es_sun`, `nq_sun` and `stock_ext`, and (I) is (H) plus the three token windows
`X_ext`, `X_we` and `X_sun`. I − H measures what the tokens add to public
information. It follows from the question (do tokens lead, or relay what other
markets already show?), but it was added after a review of the results by Claude
(12 December 2026), so it is reported as such. The permutation test is
also run on `btc_we`, `es_sun`, `nq_sun` and `stock_ext`, as benchmarks for the
token windows.

**Methods of the course, coded** (`code/4_compare_course_methods.py`, same protocol):

- LASSO and ridge (Lecture 4): penalised logistic regressions on the eight
  candidate variables (those of (E) plus `stock_ext`), with the penalty chosen
  by 5-fold cross-validation over whole dates of the training part. Written to
  `results/course_methods_accuracy.csv` and `results/lasso_and_ridge_coefficients.csv`.
- A shallow decision tree and AdaBoost on stumps (Lecture 6), on the same eight
  variables, tuned by cross-validation over dates on the Brier score. Settings,
  tree rules and importances in `results/tree_and_adaboost_importance.csv` and
  `results/decision_tree_rules.txt`. The same question, whether the effect is
  non-linear, is also asked directly: sign agreement by fifth of the size of
  the token's move, in `results/sign_agreement_by_move_size.csv`. This table is exploratory,
  since five groups are looked at.

**Added after Claude's review of 12 December 2026** (coded in
`code/4_compare_course_methods.py`, results read after they were run):

- Gaussian process classification (Lecture 10), RBF kernel set by the marginal
  likelihood, on the eight predictors of specification I. Its purpose is
  calibrated probabilities, so every model is also scored on the Brier score and
  the log-loss (`results/course_methods_probability_scores.csv`), with 95% intervals of the
  differences from a bootstrap over dates. Result: walk-forward accuracy 61.2%,
  Brier 0.241, worse than the logistic regression (0.226).
- PCA (Lecture 11) of the standardised pure-weekend returns, one row per date
  (`results/pca_explained_variance.csv`, `pca_loadings.csv`, `pca_tests.csv`). The first
  component explains 48.5% of the variance and has a correlation of 0.74 with
  `btc_we`. The part of each token's move that it leaves out agrees with the
  share-specific gap in only 52.7% of the cases (p = 0.13).

After these two additions the analysis was declared frozen. Two exceptions were
made later, and both are described below: the checks of 15 December and the
complementary analyses of 24 December. The data are frozen too, as downloaded on 11 December 2026
(last weekend used: Friday 4 December). Downloading again on 12 December added
no usable weekend and left every result of stage 3 unchanged. `LAST_FRIDAY` in
`code/settings.py` makes this freeze explicit.

First exception, decided on 15 December 2026 after the teaching assistant
approved the proposal (and after the results had been read, so these are
checks, not tests fixed in advance). She asked for three things, now in
`code/3_test_token_signal.py`, step 6:

- Token fixed effects (`results/check_token_fixed_effects.csv`): B, C, H and I with one
  dummy per token. Walk-forward: H 60.3%, I 61.5%, I − H falls from +2.1 to
  +1.2 points [−1.8, +4.0].
- Liquidity (`results/check_liquidity.csv`): Bybit gives no bid-ask quotes,
  so the age of the weekend prices and the value traded are used instead. On
  the 460 rows whose two prices come from a trade in the last hour, `X_we`
  agrees in 56.8% (p = 0.091). By thirds of value traded: 55.7% to 57.5%.
- The ETF tokens SPYx, QQQx, GLDx of the approved proposal
  (`results/check_etf_tokens.csv`), rebuilt from Kraken's full trade history (the
  candle API keeps only 720 hours). They trade at weekends only since December
  2025: 121 rows on 45 weekends, agreement 57.9% (p = 0.048). All thirteen
  assets pooled: 56.5% (p = 0.021). The main analysis keeps the ten Bybit
  tokens.

**Complementary analyses, decided on 24 December 2026.** This section was written and committed before these analyses were run, so the git log shows the order.
They were still chosen with knowledge of all the results above, so they are complements and not independent tests.
Whatever they show, the main conclusions rest on the tests of sections 3 and 4.

1. **Where the models are wrong** (Lecture 6, `code/5_complementary_analyses.py`, step 1). Confusion matrix, precision, recall, F1 and AUC of every model on the 330 walk-forward forecasts.
   For the logistic regression with the eight predictors, the accuracy by size of the gap (thirds), by direction, by confidence of the model (thirds) and by token, with intervals over weekends.
   The groups are descriptive. No group is presented as a finding because it is the best of its table.
2. **Size of the gap** (Lecture 4, step 2). Linear regression of the gap on `X_we`, on `X_ext` and `X_we`, and on the eight predictors, with intervals from a bootstrap over weekends.
   This gives the slope announced in H4. A slope of 1 is a full pass-through. Each regression is also run without the 1% largest gaps, because a few of them can decide a slope.
   The out-of-sample R squared compares the walk-forward errors with those of the average past gap.
3. **Power** (step 3, not in the course). Artificial tokens with a known link to the real gaps show how often the permutation test finds a link of a given strength with 68 weekends.
   The usual target is 80%. This says what the sample could have missed. It does not change any p-value.
4. **Three more models of the course** (`code/4_compare_course_methods.py`): k nearest neighbours and bagging (Lecture 6), and a neural network with one hidden layer of 8 neurons (Lecture 7).
   Same eight predictors, splits, benchmark and bootstrap as the other models. Their settings are chosen by cross-validation over weekends on the Brier score.
   With these, nine models are compared, so the best accuracy of the table is partly luck.
5. **Types of weekends** (Lecture 12, step 4). Gaussian mixture on three numbers per weekend: the Bitcoin return, the average token return and the spread between tokens. The BIC chooses between 1 and 5 groups.
   The mixture was in the approved proposal, and section 6 used to rule it out because small groups cannot be compared precisely. This is still true. The mixture therefore only describes the weekends, and the agreement of a group with fewer than 10 weekends is not interpreted.

**Results of these analyses**, added after they were run on 24 December 2026:

1. Logistic regression: precision 61.9%, recall 71.4%, AUC 0.695. It is right in 50.9% of the smallest third of the gaps and 70.9% of the largest third, and in 79.1% of its most confident forecasts.
2. Slope of the gap on `X_we`: 0.69 [0.22, 1.29], and 0.50 [0.24, 0.76] without the 1% largest gaps. With the eight predictors: 0.45 [0.16, 0.80] and 0.37 [0.14, 0.63].
   Out of sample, the R squared is 7.1% [-18.5, 15.2] with `X_we` alone, 31.0% with public information and 31.8% with public information and the tokens.
3. An agreement of 58.2% is found in 82% of the simulations, and one of 56.7%, close to the 56.3% observed for `X_we`, in 65%.
   (Corrected on 27 December 2026. The first version counted the 23 empty cells of the table as correct forecasts, and gave 58.1% in 83% and 56.4% in 62%.)
4. Walk-forward accuracy: k nearest neighbours 61.5%, bagging 55.5%, neural network 62.4%, against 61.5% for the logistic regression. No difference is significant.
5. The BIC prefers three groups of 58, 8 and 2 weekends. Two of them are below the limit of 10 weekends, so the groups are not interpreted.

## 4. Inference

Two measures are used, and they are not interchangeable:

- **Sign agreement**: the token's sign is taken as the forecast of the gap's
  sign, with no model. It is the statistic of the permutation tests.
- **Model accuracy**: the share of correct forecasts of a logistic regression
  learned on past weekends. It is used for specifications (A) to (D) and the
  walk-forward. Because gaps are positive slightly more often than not, the
  model forecasts a positive gap unless the token falls by more than about
  0.17%, so the two measures differ on about 11% of the observations for `X_we`
  (model B fitted on the first 54 weekends, rows with a zero return left out).

- Permutation test across dates, 10,000 draws, seed 20261220, for every
  window, written to `results/sign_agreement_by_window.csv`. Each test has its own
  generator, so its result does not depend on the order of the tests. Whole dates are
  shuffled as blocks over all tokens, which keeps the correlation between tokens
  of the same weekend. The effective sample size is the number of dates, not the
  number of observations.
- Per token: the observed sign agreement of each token is compared with the
  permutation distribution of the maximum sign agreement across the ten tokens
  (10,000 draws, Westfall and Young). This corrects for testing ten tokens at
  once. The raw agreement is used, not a studentised one, because every token
  has 62 to 68 weekends after the exclusions.
- Every permutation p-value is computed as (k + 1) / (n + 1), counting the
  observed value as one of the draws, so it is never exactly zero. With 10,000
  draws the smallest possible p-value is about 0.0001.
- Walk-forward: train on all past weekends, predict the next one, move forward,
  starting from the middle of the sample (34 dates, 330 predictions). It is run
  for every specification (A) to (I) and written to `results/logistic_accuracy_walk_forward.csv`.
- Multiple testing across windows: the p-values of the three main windows
  (`X_ext`, `X_we`, `X_total`) are adjusted with Holm's sequential method, which
  controls the family-wise error rate (column `p_value_holm` of
  `results/sign_agreement_by_window.csv`). The other windows are robustness or
  descriptive and are not adjusted.
- Directional accuracy leaves out missing cells and exact zeros (corrected on
  11 December 2026, commit `2549bc0`: missing cells were counted as errors,
  which made the permutation p-values too small).
- Intervals: the edge of each specification over the majority class, and the
  gains C − A (`X_we` added to `X_ext`), D − C (controls added), E − D, G − F
  and I − H (tokens added to public information), get a 95%
  interval from a bootstrap over dates (10,000 draws, whole dates resampled,
  forecasts kept fixed), for the 80/20 split and the walk-forward. Written to
  `results/logistic_accuracy_differences.csv`.
- A binomial test treating all observations as independent is ruled out.
- The Pesaran and Timmermann test is not computed. It assumes independent
  observations, while the ten tokens of a date move together, so it would
  treat about 650 observations as independent when the information comes
  from about 70 weekends. The permutation and the bootstrap over dates
  account for this dependence.

## 5. Secondary hypotheses

| Hypothesis | Status |
|---|---|
| H2: accuracy and beta increase with the token's trading depth | Tested on 15 December 2026 for the accuracy, with the value traded instead of the trade count, which Bybit's candles do not carry (`results/check_liquidity.csv`): 55.7%, 57.5% and 55.7% by thirds of value traded, so no increase. |
| H3: accuracy increases with realised volatility, decreases with noise | Not tested. |
| H4: beta is below 1, and part of the jump reverses after the open | Partly: the slope of the gap on `X_we` is 0.69 [0.22, 1.29] on all rows, so a slope of 1 is not excluded, and 0.50 [0.24, 0.76] without the 1% largest gaps. It was announced here but only computed on 24 December 2026. The reversal is measured with H5: none (49.9% of days, slope −0.04). |
| H5: the effect is a clientele effect and disappears once the market move is controlled for | Tested (`results/rival_explanations.csv`). Each weekend, the mean over the ten tokens is taken out. The token-specific part of `X_we` agrees with the share-specific gap in 57.1% of cases (p = 0.0006), the common part is not significant (p = 0.13), and the gap does not reverse during the reopening day (49.9% of days). When the common part is removed with each token's own loading on the first principal component instead, the token-specific agreement falls to 52.7% (p = 0.13, `results/pca_tests.csv`). The clientele explanation is therefore not ruled out. |

## 6. What is not done, and why

- **No instrumental variable across venues.** Instrumenting Bybit with Kraken
  would require independent measurement errors on the two venues. With the same
  issuer and the same market makers, that assumption is not credible.
- **No RNN and no reinforcement learning.** About seventy dates allow neither
  learning a sequential dynamic nor a policy.
- **No model by type of weekend.** Splitting about seventy weekends into types
  leaves around 25 weekends per group, so the accuracy within a group is known
  only to within about 10 points, more than the effect studied. The Gaussian
  mixture of section 3 only describes the weekends.

## 7. Planned versus done

| Original plan | What the code does | Why |
|---|---|---|
| 65 weekends | 71 weekends, data to 11 December 2026 | Data updated during the project. |
| Sealed holdout, run once | No sealed holdout, every weekend analysed | Decision of the author. Most of the 20% test part had already been seen. The five newest weekends (6 November to 4 December 2026) were set aside on 11 December 2026 without being looked at, then added the same day to use all the data. Specifications E to I and the other methods of the course were added after that. |
| A success criterion based on the edge of (B) | Dropped | (B) alone does not beat the majority class, so a criterion expressed as a share of its edge has no meaning. |
| Exclusion of windows with fewer than 20 trades | Removed | The hourly candles carry no trade count, so the rule could never apply. Windows with fewer than 3 active candles (`MIN_HOURS_WITH_TRADES`) are dropped instead. None is, since the least active window has 7. |
| Exclusion of the first 10 sessions after a token's listing | Coded on 11 December 2026 (`MIN_SESSIONS_SINCE_LISTING`) | Applied as planned. 12 observations. The permutation p-value of `X_we` moves from 0.0285 to 0.0322. |
| Controls `es_sun`, `nq_sun` in the main specification | Moved to a robustness specification (planned) | The main result stays on the two windows of the question. |
| Windows as defined in section 2 | Corrected on 11 December 2026 | Every boundary was read one hour late (the candle stamped 20:00 closes at 21:00), so the pure weekend included the first hour of CME futures trading. The Sunday boundaries also moved by one hour on the three daylight-saving weekends. After the correction, specification (C) falls from 59.9% to 49.7% on the test part, below the majority class. |
| Benchmark: the majority class only | Also a public-information benchmark (H) and the gain I − H | Added after the results had been read (review of 12 December 2026). The majority class is too weak a benchmark for the question of whether tokens lead. |
| No correction across windows | Holm adjustment over the three main windows | Three main windows are tested. `X_we` goes from p = 0.032 to 0.064. |
| Second venue (Kraken) for the ten tokens | Left out | The main analysis keeps one venue and one quote currency. |
| Tokenized ETFs SPYx, QQQx, GLDx (Kraken) | Used in a check, not in the main analysis (15 December 2026) | Rebuilt from Kraken's trade history. They trade at weekends only since December 2025 (121 rows), in USD on another venue. |
| One model per asset, as a check (teaching assistant) | Pooled model, per-token results as a check, plus token fixed effects | Already the design. Fixed effects added as a check. |
| Liquidity: volumes and bid-ask spreads (teaching assistant) | Age of the weekend prices and value traded | Bybit's free data hold no bid-ask quotes. |
| Methods of the approved proposal | See section 3 (planned) and section 6 (ruled out) | Each method kept answers a question of the paper. |
| No check of the public series | Three checks of I − H, the two halves of the sample, and one Bitcoin slope per share (24 December 2026) | Added after a review by Claude, with all the results known. It found that Yahoo has no futures price on 7 Sundays. I − H falls from +2.1 to +0.3 without them, so the paper calls this gain fragile. The halves are exploratory. |
| No check of one extreme weekend | The size results, the agreement and I − H without 20 November 2026 (26 December 2026) | Added with all the results known. A squared error gives one date with very large gaps a very large weight. The slope of `X_we` falls from 0.69 to 0.43 and the out-of-sample R squared of H from 31.0% to 14.7%. The agreement hardly moves (56.3% to 55.6%). The weekend stays in the main sample. |
| Weekend against weekday overnight | Extended session against pure weekend | The comparison inside the closure is where the question is new. |
