# Analysis plan

*Supplementary documentation. The paper and the README are enough to understand the project and to run it. This file is for a reader who wants to know the plan behind the tests.*

**This is not a pre-registration.** The choices below were made with knowledge of the data, and the most recent weekends were looked at during the project.

## Question and tests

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

## What came after the plan

The Holm adjustment, the public information benchmark (H and I), the checks, three methods of the course (nearest neighbours, bagging and the neural network) and the complementary analyses were added after the main results were known.
They are checks and complements, not independent tests.

## What was left out

- **Weekday nights and a second venue for the ten tokens.** They were in the proposal. The futures trade on weekday nights, so a token can follow them. One venue keeps one quote currency.
- **Instrumental variable, recurrent networks and reinforcement learning.** About seventy weekends are too few for the last two. The first needs two venues with independent errors, which is not credible with the same issuer.
- **A model for each type of weekend.** The groups would be too small.
