# What was planned and what was done

*Supplementary documentation. The paper and the README are enough to understand the project and to run it. This file is for a reader who wants to know which choices came first and which came later.*

**This is not a pre-registration.** The choices below were made with knowledge of the data, and the most recent weekends were looked at during the project.
Longer versions of this file are in the git history.

## The plan

**Question.** Does the return of the token over the pure weekend (`X_we`) predict the sign of the reopening gap, and does it still do so once Friday's extended session (`X_ext`) is known?

- **Main windows.** Three windows are tested: `X_ext`, `X_we` and `X_tot`. Their p-values are adjusted with the method of Holm.
- **Main test.** Sign agreement with a permutation test that shuffles whole weekends, because the ten tokens move together.
- **Second measure.** Accuracy of logistic regressions in a walk-forward, compared with the majority class.
- **Rule for reading the result.** If `X_we` adds nothing once `X_ext` is known, the information came from Friday evening, and the paper says so.

| Secondary hypothesis | Outcome |
|---|---|
| H2: the agreement increases with trading activity | No increase: 55.7%, 57.5% and 55.7% by thirds of value traded |
| H3: the agreement increases with volatility | Not tested |
| H4: the gap moves less than the token, and part of it reverses during the day | Slope of 0.69 [0.22, 1.29], so a slope of 1 is not excluded. No reversal |
| H5: the tokens only follow the common mood of the weekend | Not ruled out. The part specific to each token agrees in 57.1% (p = 0.0006) or 52.7% (p = 0.13) of the cases, depending on how the common part is removed |

## What changed

| Date (2026) | Change | Why, and what it did |
|---|---|---|
| 11 December | 71 weekends instead of 65 | The data were updated during the project |
| 11 December | No success criterion based on `X_we` alone | `X_we` alone does not beat the majority class in the logistic regressions |
| 11 December | At least 3 hours with trades instead of 20 trades | The hourly candles do not give the number of trades |
| 11 December | No sealed test part | Most of the last 20% of the weekends had already been seen. The walk-forward and the permutation test carry the conclusions |
| 11 December | Windows corrected | They were read one hour late, so the pure weekend contained the first hour of the futures. The accuracy of `X_ext` and `X_we` together on the test part fell from 59.9% to about 50% |
| 11 December | Permutation test corrected | Missing cells were counted as errors, which made the p-values too small |
| 11 December | First 10 sessions of each token left out | Planned, but not coded before. The p-value of `X_we` moved from 0.0285 to 0.0322 |
| 11 December | LASSO, ridge, tree and AdaBoost added | Methods of the course |
| 12 December | Public information as a benchmark (H and I) | The majority class is too weak a benchmark. Added after the results had been read |
| 12 December | Holm adjustment | Three windows are tested. The p-value of `X_we` goes from 0.032 to 0.064 |
| 12 December | Gaussian process and PCA added | Methods of the course |
| 15 December | Token fixed effects, liquidity and three ETF tokens | Asked by the teaching assistant. The conclusion does not change |
| 24 December | Errors, size of the gap, power, types of weekends, three more models | Written here before they were run, but after the main results were known |
| 24 December | Gain of the tokens without the 7 weekends that have no futures price | It falls from 2.1 to 0.3 points, so the paper calls it fragile |
| 26 December | Results without the weekend of 20 November | One date with very large gaps. The slope falls from 0.69 to 0.43, and the agreement hardly moves (56.3% to 55.6%) |
| 27 December | Power simulation corrected | Empty cells were counted as correct forecasts. An agreement of 58.2% is found in 82% of the simulations |

Everything added after the main results is a check or a complement, not an independent test.

## What was left out

- **Weekday nights and a second venue for the ten tokens.** They were in the proposal. The futures trade on weekday nights, so a token can follow them. One venue keeps one quote currency.
- **Instrumental variable, recurrent networks and reinforcement learning.** About seventy weekends are too few for the last two. The first needs two venues with independent errors, which is not credible with the same issuer.
- **A model for each type of weekend.** The groups would be too small.
