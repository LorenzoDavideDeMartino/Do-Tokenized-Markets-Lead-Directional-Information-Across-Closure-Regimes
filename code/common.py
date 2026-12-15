# Functions used by both stage 3 (3_analyse.py) and stage 4 (4_methods.py).
#
# They are kept here, and imported where they are needed, so that the two stages
# use exactly the same sample, the same model, the same out-of-sample splits and
# the same tests (Requirement 4.9). Written with the help of Claude (Anthropic),
# at the author's request, then reviewed and run by the author.

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import RESULTS, SEED, ZERO_GAP, MIN_SESSIONS_LISTED, TRAIN_SHARE, N_DRAWS


# ------------------------------------------------------------------ the sample
def load_clean_sample(with_etf_tokens=False):
    # The panel of stage 2 minus the rows that the analysis plan excludes.
    # Each step prints how many rows are left, so nothing is removed silently.
    # The main analysis uses the ten Bybit tokens. The three Kraken ETF tokens
    # are added only for the checks of 3_analyse.py (with_etf_tokens=True).
    panel = pd.read_csv(f"{RESULTS}/panel.csv")
    if with_etf_tokens:
        print(f"Panel: {len(panel)} rows (ten Bybit tokens and three Kraken ETF tokens)")
    else:
        panel = panel[panel["venue"] == "Bybit"]
        print(f"Panel: {len(panel)} rows (the ten Bybit tokens)")
    sample = panel[~panel["event_on_reopening_day"]]
    print(f"  without an earnings release or ex-dividend date on the reopening day: {len(sample)}")
    sample = sample[sample["gap"].abs() >= ZERO_GAP]
    print(f"  without zero gaps, which have no sign: {len(sample)}")
    sample = sample[~sample["half_day_friday"]]
    print(f"  without the two half-day Fridays: {len(sample)}")
    sample = sample[sample["sessions_since_listing"] >= MIN_SESSIONS_LISTED]
    print(f"  without the first {MIN_SESSIONS_LISTED} sessions after a token was listed: {len(sample)}")
    sample = sample.copy()
    sample["y"] = (sample["gap"] > 0).astype(int)      # what we predict: 1 if the share opens higher
    return sample


# ------------------------------------------------------------------ the model
def make_logistic():
    # Logistic regression on standardised predictors, as in Lecture 6. The
    # predictors are scaled with the mean and standard deviation of the
    # training rows only. C = 1000 is a very weak penalty: the fit is almost
    # the plain maximum-likelihood one, the penalty only keeps it stable.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1000.0, tol=1e-10, max_iter=10000))


# ------------------------------------------------------------------ out-of-sample splits
def train_test_splits(dates, evaluation):
    # A list of (training dates, test dates). Whole weekends always stay together,
    # because the ten tokens of a weekend move together.
    #   "80/20 test part": the first 80% of weekends train, the last 20% test.
    #   "walk-forward": for every weekend from the middle of the sample on, train
    #                   on all the weekends before it and predict that weekend.
    dates = sorted(dates)
    if evaluation == "80/20 test part":
        cut = int(len(dates) * TRAIN_SHARE)
        return [(dates[:cut], dates[cut:])]
    first = max(20, len(dates) // 2)
    return [(dates[:i], [dates[i]]) for i in range(first, len(dates))]


def majority_class(train):
    # The benchmark: always predict the more frequent outcome of the training rows.
    return int(train["y"].mean() >= 0.5)


# ------------------------------------------------------------------ sign agreement and permutation
def sign_agreement(x, y):
    # Share of pairs in which x and y have the same sign. Missing values and
    # exact zeros are left out rather than counted as errors.
    keep = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    return float((np.sign(x[keep]) == np.sign(y[keep])).mean())


def p_value(draws_under_null, observed):
    # Share of the draws at least as large as the observed value, counting the
    # observed value as one draw, so that the p-value is never exactly zero.
    return float(((draws_under_null >= observed).sum() + 1) / (len(draws_under_null) + 1))


def permutation_test_by_date(sample, x_col, y_col="gap"):
    # Does x agree with y in sign more often than chance?
    # We put the data in a table with one row per weekend and one column per
    # token, then shuffle the rows of y: every weekend receives the gaps of
    # another weekend, all ten together. This keeps the link between the tokens
    # of a weekend, which a shuffle of single observations would break.
    rng = np.random.default_rng(SEED)
    data = sample[[x_col, y_col, "friday", "token"]].dropna()
    x_table = data.pivot_table(index="friday", columns="token", values=x_col)
    y_table = data.pivot_table(index="friday", columns="token", values=y_col)
    x_values = x_table.to_numpy().ravel()
    y_values = y_table.to_numpy()

    observed = sign_agreement(x_values, y_values.ravel())
    draws = np.empty(N_DRAWS)
    for i in range(N_DRAWS):
        shuffled_weekends = rng.permutation(len(y_table))
        draws[i] = sign_agreement(x_values, y_values[shuffled_weekends].ravel())
    return observed, float(draws.mean()), p_value(draws, observed)


# ------------------------------------------------------------------ bootstrap over dates
def bootstrap_accuracy_differences(forecasts, comparisons):
    # 95% intervals of accuracy differences between two forecasts.
    # `forecasts` has one row per predicted observation: the date, the outcome y
    # and one column of 0/1 forecasts per model. `comparisons` lists
    # (label, model a, model b). We draw whole dates with replacement, 10,000
    # times, and recompute a minus b on each draw. The forecasts stay fixed, so
    # the interval describes the uncertainty of the evaluation.
    rng = np.random.default_rng(SEED)
    dates = forecasts["friday"].unique()
    by_date = forecasts.groupby("friday")
    n_per_date = by_date.size().loc[dates].to_numpy()
    models = sorted({m for _, a, b in comparisons for m in (a, b)})
    hits_per_date = {m: by_date.apply(lambda rows, m=m: int((rows[m] == rows["y"]).sum())).loc[dates].to_numpy()
                     for m in models}
    draws = rng.integers(0, len(dates), size=(N_DRAWS, len(dates)))

    rows = []
    for label, a, b in comparisons:
        point = (hits_per_date[a].sum() - hits_per_date[b].sum()) / n_per_date.sum()
        resampled = (hits_per_date[a][draws].sum(1) - hits_per_date[b][draws].sum(1)) / n_per_date[draws].sum(1)
        low, high = np.percentile(resampled, [2.5, 97.5])
        rows.append({"difference": label, "points": round(100 * point, 1),
                     "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1),
                     "n_predictions": int(n_per_date.sum()), "n_dates": len(dates)})
    return pd.DataFrame(rows)
