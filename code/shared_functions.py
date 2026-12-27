# Functions used by several scripts.
# They build the clean sample, the logistic regression, the splits in time and the two resampling tests.
# They also read and write the results.
#
# They are here so that every script uses exactly the same sample, the same splits and the same tests (Requirement 4.9).

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from settings import (RESULTS_FOLDER, RANDOM_SEED, SMALLEST_GAP, MIN_SESSIONS_SINCE_LISTING, TRAINING_SHARE, NUMBER_OF_DRAWS)


def load_clean_sample(with_etf_tokens=False):
    # The panel of stage 2 without the rows that the analysis plan excludes.
    # Each step prints how many rows are left, so that nothing is removed silently.
    panel = pd.read_csv(f"{RESULTS_FOLDER}/panel.csv")
    if not with_etf_tokens:
        panel = panel[panel["venue"] == "Bybit"]        # the main analysis uses the ten Bybit tokens only
    print(f"Panel: {len(panel)} rows ({panel['token'].nunique()} tokens)")

    # The proposal leaves these days out, because an earnings release moves the price for a known reason.
    # For dividends it is only a precaution, because Yahoo already corrects its prices for them.
    sample = panel[~panel["event_on_reopening_day"]]
    print(f"  without an earnings release or an ex-dividend date on the reopening day: {len(sample)}")
    sample = sample[sample["reopening_gap"].abs() >= SMALLEST_GAP]
    print(f"  without zero gaps, which have no sign: {len(sample)}")
    sample = sample[~sample["half_day_friday"]]
    print(f"  without the half-day Fridays: {len(sample)}")
    sample = sample[sample["sessions_since_listing"] >= MIN_SESSIONS_SINCE_LISTING].copy()
    print(f"  without the weekends before session {MIN_SESSIONS_SINCE_LISTING} of a token: {len(sample)}")

    # What every model predicts: 1 if the share opens above Friday's close, 0 if it opens below.
    sample["gap_is_positive"] = (sample["reopening_gap"] > 0).astype(int)
    return sample


def make_logistic_regression():
    # Course, Lecture 6 (auto_class.py) and Lecture 9 (02_recap_supervised_learning_classification.ipynb): logistic regression.
    # Course, Lecture 6 (auto_class_knn.py): the predictors are standardised with the mean and spread of the training rows only.
    # C = 1000 is a very weak penalty. The fit is almost the one without penalty, and it stays stable when predictors look alike.
    # The small tolerance and the many iterations let the solver reach the exact solution.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1000.0, tol=1e-10, max_iter=10000))


def majority_class(training_rows):
    # The benchmark of the proposal: always predict the outcome that was more frequent in the training rows.
    # Course, Lecture 6 (problem_set_3.ipynb): a useful classifier must beat this simple answer.
    return int(training_rows["gap_is_positive"].mean() >= 0.5)


def train_test_splits(weekends, evaluation):
    # Returns a list of (training weekends, test weekends), always in the order of time.
    # The ten tokens of a weekend move together, so a weekend is never cut in two.     # <- AI (Claude): no leak between train and test
    weekends = sorted(weekends)

    # Course, Lecture 8 (problem_set_5, data.py): with time, the first 80% train and the rest tests. A random split would use the future.
    if evaluation == "80/20 test part":
        number_of_training_weekends = int(len(weekends) * TRAINING_SHARE)
        return [(weekends[:number_of_training_weekends], weekends[number_of_training_weekends:])]

    # Walk-forward: train on all the past weekends, predict the next one, then move one weekend forward.
    # It starts in the middle of the sample. It gives 34 test weekends instead of 14.     # <- AI (Claude): not in the course
    first_predicted = len(weekends) // 2
    return [(weekends[:position], [weekends[position]]) for position in range(first_predicted, len(weekends))]


def split_rows(sample, training_weekends, test_weekends):
    # The rows of the training weekends, and the rows of the test weekends.
    training_rows = sample[sample["friday"].isin(training_weekends)]
    test_rows = sample[sample["friday"].isin(test_weekends)]
    return training_rows, test_rows


def accuracy(forecasts, model):
    # Share of the forecasts of one model that match the outcome.
    return float((forecasts[model] == forecasts["gap_is_positive"]).mean())


def sign_agreement(first, second):
    # Share of the pairs in which the two values have the same sign.
    # Missing values and exact zeros have no sign, so they are left out.
    # The first version counted them as errors, and the test then found links that did not exist.
    usable = np.isfinite(first) & np.isfinite(second) & (first != 0) & (second != 0)
    return float((np.sign(first[usable]) == np.sign(second[usable])).mean())


def permutation_p_value(shuffled_values, observed_value):
    # Share of the shuffles that do at least as well as the real data.
    # The real data count as one shuffle, so the p-value is never zero.     # <- AI (Claude): 10,000 shuffles cannot prove a zero chance
    at_least_as_high = (shuffled_values >= observed_value).sum()
    return float((at_least_as_high + 1) / (len(shuffled_values) + 1))


def weekend_with_the_largest_gaps(sample):
    # The Friday whose gaps are the largest on average, all shares together. Two checks compute the results again without it.
    return sample["reopening_gap"].abs().groupby(sample["friday"]).mean().idxmax()


def one_row_per_weekend(sample, column):
    # A table with one row per weekend and one column per token, so that a whole weekend can be moved in one piece.
    return sample.pivot_table(index="friday", columns="token", values=column)


def permutation_test_by_weekend(sample, signal_column, outcome_column="reopening_gap"):
    # Does the signal have the same sign as the outcome more often than chance?
    # Each shuffle puts the weekends of the gaps in a random order. If the token knows nothing, the real order is not special.
    # The ten gaps of a weekend stay together, because they are not independent.     # <- AI (Claude): permutation test, not in the course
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


def draw_weekends(number_of_weekends):
    # Bootstrap: draw as many weekends as in the data, with replacement, and see how much a result moves from one draw to another.
    # Each line is one draw. Whole weekends are drawn, because their ten rows are not independent.     # <- AI (Claude): not in the course
    # The seed is always the same, so every model is compared on the same draws.
    random_generator = np.random.default_rng(RANDOM_SEED)
    return random_generator.integers(0, number_of_weekends, size=(NUMBER_OF_DRAWS, number_of_weekends))


def bootstrap_accuracy_differences(forecasts, comparisons):
    # Accuracy difference between two models, with its 95% interval, for each (label, model, reference model) of the comparisons.
    # The models are not fitted again. The interval says how much the result depends on the weekends that were tested.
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
        # In each draw, add up the extra correct forecasts of its weekends and divide by their number of rows.
        resampled_differences = extra_correct[draws].sum(axis=1) / rows_per_weekend[draws].sum(axis=1)
        low, high = np.percentile(resampled_differences, [2.5, 97.5])
        table.append({"comparison": label, "points": round(100 * difference, 1), "interval_low": round(100 * low, 1),
                      "interval_high": round(100 * high, 1), "predictions": int(rows_per_weekend.sum()), "weekends": len(weekends)})
    return pd.DataFrame(table)


def show_and_save(table, title, file_name):
    # Prints a table and writes it in results/. Every table of the project goes through here.
    print(f"\n{title}")
    print(table.to_string(index=False))
    table.to_csv(f"{RESULTS_FOLDER}/{file_name}", index=False)


def read_results(file_name):
    # Reads a table written by an earlier stage.
    return pd.read_csv(f"{RESULTS_FOLDER}/{file_name}")
