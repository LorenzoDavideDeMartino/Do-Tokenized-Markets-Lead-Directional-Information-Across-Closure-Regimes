# Pre-registration of the specification

**Project**: Do Tokenized Markets Lead? Directional Information Across Closure Regimes
**Author**: Lorenzo De Martino Davide
**Date fixed**: _______________ (to fill in and commit BEFORE touching the holdout)
**Commit**: _______________

What this file is for. With only 65 weekends, it is easy, without any bad
intent, to test twenty variants and report the best one. This document fixes
the specification in advance, and the commit timestamp is the verifiable proof.
It is the only credible defence against data snooping in a sample of this size.

---

## 1. Sample

- **Training and selection period**: the oldest 80% of weekends.
- **Sealed holdout**: the most recent 20%. Run **only once**, by
  `03_inference.py`, after this document has been fixed.
- **Exclusions decided in advance**:
  - weekends whose reopening coincides with an earnings release or an
    ex-dividend date for the share concerned (mechanical jump);
  - windows with fewer than 20 trades on the token (no usable price);
  - the first 10 sessions after a token's listing (initial microstructure).

## 2. Variables, fixed definitions

| Name | Definition |
|---|---|
| `X_we` | token return between Friday 20:00 ET and **Sunday 18:00 ET** |
| `X_ext` | token return between Friday 16:00 and 20:00 ET |
| `gap` | open(reopening) / close(Friday) − 1 on the underlying |
| `y` | 1 if `gap` > 0, 0 otherwise |
| Controls | `btc_we`, `usdt_we`, `es_sun`, `nq_sun` |

The Sunday boundary is set at 18:00 ET because CME futures reopen at that time:
beyond it, a conventional venue is quoting again.

## 3. Main hypothesis and test

**H1**: `X_we` predicts the sign of `gap` beyond the base rate, **and keeps its
power once `X_ext` is controlled for**.

- Model: logistic regression, standardised variables.
- Nested specifications: (A) `X_ext` alone, (B) `X_we` alone, (C) both,
  (D) both plus controls.
- **Success criterion, fixed in advance**: in specification (C), the
  coefficient of `X_we` keeps the same sign and retains at least half of the
  accuracy edge observed in (B).
- If (B) collapses in (C), the conclusion is that the predictive power came from
  Friday's extended session. **That is a result, and it will be reported as such.**

## 4. Inference

- Permutation test across dates, 10,000 draws, seed 20261220.
- Permutation **in blocks** over all assets of the same date, to preserve the
  cross-sectional correlation.
- Per ticker: max-t correction under permutation.
- The effective n is the **number of dates**, not the number of observations.
- The binomial test on 387 observations is explicitly ruled out.

## 5. Secondary hypotheses

- **H2**: accuracy and beta increase with the token's depth during the closure
  (number of trades).
- **H3**: accuracy increases with the token's realised volatility during the
  window, but decreases with its high-frequency autocorrelation (noise).
- **H4**: beta is below 1, and part of the jump reverses after the open.
- **H5 (rival hypothesis to beat)**: the effect is a simple overnight clientele
  effect, not informational. If so, it disappears once the market return over
  the same window is controlled for.

## 6. What is not done, and why

- **No instrumental variable across venues.** Instrumenting Bybit with Kraken
  would require independent measurement errors across the two venues. Same
  issuer, same market makers: the assumption is untenable. A reliability ratio
  is reported instead, presented as a bound.
- **No RNN, no reinforcement learning.** 65 dates allow neither learning a
  sequential dynamic nor a policy. Ruling out a method with a reason is better
  than applying it without one.
- **No median capture ratio.** A median of ratios is unstable when the
  denominator approaches zero. Replaced by an aggregate ratio and a slope
  without intercept.

## 7. Log of variants tested

To be kept as work progresses, and reported in the paper.

| Date | Variant tried | Result | Kept? |
|---|---|---|---|
| | | | |
