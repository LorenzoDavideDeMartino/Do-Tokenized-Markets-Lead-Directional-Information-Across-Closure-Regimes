# Functions used by several scripts: the clean sample, the logistic regression, the out-of-sample splits and the two resampling tests.
#
# They live here so that every script uses exactly the same sample, the same splits and the same tests (Requirement 4.9).
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from settings import (RESULTS_FOLDER, RANDOM_SEED, SMALLEST_GAP, MIN_SESSIONS_SINCE_LISTING, TRAINING_SHARE, NUMBER_OF_DRAWS)


# ---------------------------------------------------------------- 1. The clean sample

def load_clean_sample(with_etf_tokens=False):
    # The panel of stage 2 without the rows that the analysis plan excludes.
    # Each step prints how many rows are left, so that nothing is removed silently.
    panel = pd.read_csv(f"{RESULTS_FOLDER}/panel.csv")
    if not with_etf_tokens:
        panel = panel[panel["venue"] == "Bybit"]        # the main analysis uses the ten Bybit tokens only
    print(f"Panel: {len(panel)} rows ({panel['token'].nunique()} tokens)")

    sample = panel[~panel["event_on_reopening_day"]]
    print(f"  without an earnings release or an ex-dividend date on the reopening day: {len(sample)}")
    sample = sample[sample["reopening_gap"].abs() >= SMALLEST_GAP]
    print(f"  without zero gaps, which have no sign: {len(sample)}")
    sample = sample[~sample["half_day_friday"]]
    print(f"  without the half-day Fridays: {len(sample)}")
    sample = sample[sample["sessions_since_listing"] >= MIN_SESSIONS_SINCE_LISTING].copy()
    print(f"  without the first {MIN_SESSIONS_SINCE_LISTING} sessions after a token was listed: {len(sample)}")

    # What every model predicts: 1 if the share opens above Friday's close, 0 if it opens below.
    sample["gap_is_positive"] = (sample["reopening_gap"] > 0).astype(int)
    return sample


# ---------------------------------------------------------------- 2. The logistic regression

def make_logistic_regression():
    # Course, Lecture 6 (auto_class.py) and Lecture 9 (recap on classification): logistic regression with scikit-learn.
    # The pipeline standardises the predictors with the mean and the standard deviation of the training rows only.
    # C = 1000 is a very weak penalty: the fit is almost the plain maximum likelihood one, the penalty only keeps it stable.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1000.0, tol=1e-10, max_iter=10000))


def majority_class(training_rows):
    # The benchmark to beat: always predict the outcome that was the more frequent one in the training rows.
    return int(training_rows["gap_is_positive"].mean() >= 0.5)


# ---------------------------------------------------------------- 3. The out-of-sample splits

def train_test_splits(weekends, evaluation):
    # Returns a list of (training weekends, test weekends), always in the order of time.
    # A weekend is never split between the two sides, because its ten tokens move together.    # <- AI (Claude): avoids a leak between train and test
    weekends = sorted(weekends)

    if evaluation == "80/20 test part":
        number_of_training_weekends = int(len(weekends) * TRAINING_SHARE)
        return [(weekends[:number_of_training_weekends], weekends[number_of_training_weekends:])]

    # Walk-forward: from the middle of the sample on, train on all the past weekends and predict the next one.
    first_predicted = max(20, len(weekends) // 2)
    return [(weekends[:position], [weekends[position]]) for position in range(first_predicted, len(weekends))]


def split_rows(sample, training_weekends, test_weekends):
    training_rows = sample[sample["friday"].isin(training_weekends)]
    test_rows = sample[sample["friday"].isin(test_weekends)]
    return training_rows, test_rows


def accuracy(forecasts, model):
    # Share of the forecasts of one model that match the outcome.
    return float((forecasts[model] == forecasts["gap_is_positive"]).mean())


# ---------------------------------------------------------------- 4. Sign agreement and its permutation test

def sign_agreement(first, second):
    # Share of the pairs in which the two values have the same sign.
    # Missing values and exact zeros are left out: counting them as errors made the first version of the test reject far too often.
    usable = np.isfinite(first) & np.isfinite(second) & (first != 0) & (second != 0)
    return float((np.sign(first[usable]) == np.sign(second[usable])).mean())


def permutation_p_value(shuffled_values, observed_value):
    # Share of the shuffles that do at least as well as the real data.
    # The real data count as one shuffle, so the p-value is never exactly zero.     # <- AI (Claude): usual correction for a finite number
    at_least_as_high = (shuffled_values >= observed_value).sum()
    return float((at_least_as_high + 1) / (len(shuffled_values) + 1))


def one_row_per_weekend(sample, column):
    # A table with one row per weekend and one column per token.
    return sample.pivot_table(index="friday", columns="token", values=column)


def permutation_test_by_weekend(sample, signal_column, outcome_column="reopening_gap"):
    # Does the signal have the same sign as the outcome more often than chance?
    # Each shuffle gives every weekend the ten gaps of another weekend, all together.
    # This keeps the link between the ten tokens of a weekend, which a shuffle of single rows would break.      # <- AI (Claude): permutation by block
    random_generator = np.random.default_rng(RANDOM_SEED)
    complete_rows = sample[[signal_column, outcome_column, "friday", "token"]].dropna()
    signal = one_row_per_weekend(complete_rows, signal_column).to_numpy()
    outcome = one_row_per_weekend(complete_rows, outcome_column).to_numpy()

    observed = sign_agreement(signal.ravel(), outcome.ravel())
    shuffled = np.empty(NUMBER_OF_DRAWS)
    for draw in range(NUMBER_OF_DRAWS):
        weekend_order = random_generator.permutation(len(outcome))
        shuffled[draw] = sign_agreement(signal.ravel(), outcome[weekend_order].ravel())
    return {"observed": observed, "expected_by_chance": float(shuffled.mean()), "p_value": permutation_p_value(shuffled, observed)}


# ---------------------------------------------------------------- 5. Bootstrap over weekends

def draw_weekends(number_of_weekends):
    # Each line is one bootstrap sample: as many weekends as in the data, drawn with replacement.
    random_generator = np.random.default_rng(RANDOM_SEED)
    return random_generator.integers(0, number_of_weekends, size=(NUMBER_OF_DRAWS, number_of_weekends))


def bootstrap_accuracy_differences(forecasts, comparisons):
    # 95% interval of the accuracy difference between two models, for each (label, model, reference model) of the comparisons.
    # Whole weekends are drawn with replacement, because the ten rows of a weekend are not independent.      # <- AI (Claude): bootstrap by block
    # The forecasts stay fixed, so the interval describes the uncertainty of the evaluation, not the one of the fitted model.
    weekends = forecasts["friday"].unique()
    rows_per_weekend = forecasts.groupby("friday").size().loc[weekends].to_numpy()
    draws = draw_weekends(len(weekends))

    def correct_forecasts_per_weekend(model):
        is_correct = forecasts[model] == forecasts["gap_is_positive"]
        return is_correct.groupby(forecasts["friday"]).sum().loc[weekends].to_numpy()

    table = []
    for label, model, reference in comparisons:
        extra_correct = correct_forecasts_per_weekend(model) - correct_forecasts_per_weekend(reference)
        difference = extra_correct.sum() / rows_per_weekend.sum()
        resampled_differences = extra_correct[draws].sum(axis=1) / rows_per_weekend[draws].sum(axis=1)
        low, high = np.percentile(resampled_differences, [2.5, 97.5])
        table.append({"comparison": label, "points": round(100 * difference, 1), "interval_low": round(100 * low, 1),
                      "interval_high": round(100 * high, 1), "predictions": int(rows_per_weekend.sum()), "weekends": len(weekends)})
    return pd.DataFrame(table)
