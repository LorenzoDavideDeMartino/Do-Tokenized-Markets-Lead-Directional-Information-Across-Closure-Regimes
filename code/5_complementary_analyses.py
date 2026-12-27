# Stage 5: four complementary analyses.
# They were decided on 24 December 2026, after the main results had been read but before running them.
# Two checks of step 2 were added later. They are the own Bitcoin slopes and the results without the largest weekend.
#
#   Step 1. Where is the model wrong? Confusion matrix, precision, recall, F1 and AUC, then the accuracy by group.
#   Step 2. How large is the pass-through? Linear regression of the size of the gap on the return of the token.
#   Step 3. What could this sample detect? Power of the permutation test with 68 weekends, by simulation.
#   Step 4. Are there types of weekends? Gaussian mixture on the weekends, with the number of groups chosen by the BIC.
#
# Reads results/panel.csv and results/course_methods_forecasts.csv, and writes nine tables in results/ (see main(), at the end).

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from settings import RESULTS_FOLDER, RANDOM_SEED, NUMBER_OF_CORES
from shared_functions import (load_clean_sample, train_test_splits, split_rows, one_row_per_weekend, permutation_p_value,
                              permutation_test_by_weekend, draw_weekends, weekend_with_the_largest_gaps, show_and_save)

OUTCOME = "gap_is_positive"
PUBLIC_INFORMATION = ["bitcoin_return_weekend", "usdt_return_weekend", "sp500_futures_return_sunday", "nasdaq_futures_return_sunday",
                      "share_return_after_hours"]
TOKEN_WINDOWS = ["token_return_extended_session", "token_return_weekend", "token_return_sunday_evening"]
SIMULATED_SAMPLES = 1000        # artificial samples for each strength of the link, in step 3
SIMULATED_SHUFFLES = 1000       # shuffles of the permutation test in each of these samples


def classification_scores(forecasts):
    # Course, Lecture 6 (CompQualityMeasures.py). The positive class is a rise: the share opens above Friday's close.
    # Precision: when the model announces a rise, how often is it right?
    # Recall: how many of the real rises does it announce?
    # AUC: the chance that a random rise gets a higher probability than a random fall.     # <- AI (Claude): it needs no 50% threshold
    outcome = forecasts[OUTCOME]
    models = [column.replace("_probability", "") for column in forecasts.columns if column.endswith("_probability")]
    table = []
    for model in models:
        predicted = forecasts[model]
        (falls_found, false_rises), (missed_rises, rises_found) = confusion_matrix(y_true=outcome, y_pred=predicted)
        table.append({"model": model, "rises_found": rises_found, "missed_rises": missed_rises,
                      "falls_found": falls_found, "false_rises": false_rises,
                      "precision_%": round(100 * precision_score(outcome, predicted), 1),
                      "recall_%": round(100 * recall_score(outcome, predicted), 1),
                      "f1_%": round(100 * f1_score(outcome, predicted), 1),
                      "auc": round(roc_auc_score(outcome, forecasts[f"{model}_probability"]), 3)})
    return pd.DataFrame(table)


def errors_of_the_logistic_regression(forecasts, sample):
    # The accuracy of the logistic regression on each part of its 330 walk-forward forecasts, with a bootstrap interval over whole weekends.
    # The size of the gap is only known afterwards, so this describes the errors and cannot be used to choose when to trust the model.
    data = forecasts.merge(sample[["friday", "token", "reopening_gap"]], on=["friday", "token"])
    data["is_correct"] = data["logistic"] == data[OUTCOME]
    data["size_of_gap"] = pd.qcut(data["reopening_gap"].abs(), 3, labels=["smallest third", "middle third", "largest third"]).astype(str)
    data["direction"] = data[OUTCOME].map({1: "rises", 0: "falls"})
    data["confidence"] = pd.qcut((data["logistic_probability"] - 0.5).abs(), 3,
                                 labels=["least confident third", "middle third", "most confident third"]).astype(str)

    table = []
    for criterion in ["size_of_gap", "direction", "confidence", "token"]:
        for group, rows in data.groupby(criterion, sort=False):
            per_weekend = rows.groupby("friday")["is_correct"].agg(["sum", "size"]).to_numpy()      # correct forecasts, and all forecasts
            resampled = per_weekend[draw_weekends(len(per_weekend))].sum(axis=1)
            low, high = np.percentile(resampled[:, 0] / resampled[:, 1], [2.5, 97.5])
            table.append({"criterion": criterion, "group": group, "forecasts": len(rows),
                          "accuracy_%": round(100 * rows["is_correct"].mean(), 1),
                          "interval_low_%": round(100 * low, 1), "interval_high_%": round(100 * high, 1),
                          "median_size_of_gap_%": round(100 * rows["reopening_gap"].abs().median(), 2)})
    return pd.DataFrame(table)


def bootstrap_slopes(rows, predictors):
    # How much do the slopes move when the weekends are drawn again?
    # <- AI (Claude): the usual standard errors would be too small, because they treat the ten tokens of a weekend as independent.
    # Course, Lecture 4 (slide 44, normal equations): the slopes solve X'X slopes = X'y.
    # X'X and X'y are sums over the rows. We compute them once per weekend and add up those of the weekends in each draw.
    design = np.column_stack([np.ones(len(rows)), rows[predictors].to_numpy()])
    gaps = rows["reopening_gap"].to_numpy()
    rows_of_weekend = list(rows.reset_index(drop=True).groupby("friday").indices.values())
    squares = np.array([design[index].T @ design[index] for index in rows_of_weekend])
    products = np.array([design[index].T @ gaps[index] for index in rows_of_weekend])
    slopes = []
    for drawn_weekends in draw_weekends(len(rows_of_weekend)):
        solution = np.linalg.solve(squares[drawn_weekends].sum(axis=0), products[drawn_weekends].sum(axis=0))
        slopes.append(solution[1:])     # without the constant
    return np.array(slopes)


def pass_through_table(sample):
    # Course, Lecture 4 (Stock_prediction_ML_Lecture4.ipynb): linear regression with scikit-learn, and its R squared.
    # With a slope of 1, a token that gains 1% over the weekend goes with a share that opens 1% higher.
    # A few very large gaps can decide a slope alone, so everything is also done without the 1% largest gaps.
    usual_gaps = sample[sample["reopening_gap"].abs() <= sample["reopening_gap"].abs().quantile(0.99)]
    regressions = {"weekend only": ["token_return_weekend"],
                   "extended session and weekend": ["token_return_extended_session", "token_return_weekend"],
                   "tokens and public information": TOKEN_WINDOWS + PUBLIC_INFORMATION}
    table = []
    for sample_name, rows in (("all rows", sample), ("without the 1% largest gaps", usual_gaps)):
        for regression, predictors in regressions.items():
            model = LinearRegression().fit(rows[predictors], rows["reopening_gap"])
            low, high = np.percentile(bootstrap_slopes(rows, predictors), [2.5, 97.5], axis=0)
            for position, predictor in enumerate(predictors):
                table.append({"sample": sample_name, "regression": regression, "predictor": predictor,
                              "slope": round(model.coef_[position], 3),
                              "interval_low": round(low[position], 3), "interval_high": round(high[position], 3),
                              "r_squared_%": round(100 * model.score(rows[predictors], rows["reopening_gap"]), 1), "rows": len(rows)})
    return pd.DataFrame(table)


def pass_through_with_own_bitcoin_slopes(sample):
    # The regressions above give every share the same link with Bitcoin, although COIN follows it much more closely than MCD.
    # Here each share has its own constant and its own Bitcoin slope.
    # <- AI (Claude): without this, the difference between the shares could look like information in the token.
    # Course, Lecture 4 (multi_par_reg_add_features.py): get_dummies makes one 0/1 column per token.
    is_token = pd.get_dummies(sample["token"]).astype(float)
    bitcoin_by_token = is_token.mul(sample["bitcoin_return_weekend"], axis=0).add_prefix("bitcoin_")
    own_constants = is_token.iloc[:, 1:]                # the first token is the reference
    rows = pd.concat([sample, own_constants, bitcoin_by_token], axis=1)
    other_public_information = [column for column in PUBLIC_INFORMATION if column != "bitcoin_return_weekend"]
    predictors = TOKEN_WINDOWS + other_public_information + list(own_constants) + list(bitcoin_by_token)

    model = LinearRegression().fit(rows[predictors], rows["reopening_gap"])
    low, high = np.percentile(bootstrap_slopes(rows, predictors), [2.5, 97.5], axis=0)
    table = pd.DataFrame({"predictor": predictors, "slope": model.coef_.round(3),
                          "interval_low": low.round(3), "interval_high": high.round(3)})
    return table[table["predictor"].isin(TOKEN_WINDOWS)]


def out_of_sample_r_squared(sample):
    # How much smaller are the squared errors of the walk-forward than those of the average past gap? A negative value is a worse forecast.
    # <- AI (Claude): a good fit on known weekends proves nothing, so the R squared is measured on weekends that the model has never seen.
    regressions = {"weekend only": ["token_return_weekend"], "public information (H)": PUBLIC_INFORMATION,
                   "public information and tokens (I)": PUBLIC_INFORMATION + TOKEN_WINDOWS}
    errors = []
    for training_weekends, test_weekends in train_test_splits(sample["friday"].unique(), "walk-forward"):
        training_rows, test_rows = split_rows(sample, training_weekends, test_weekends)
        errors_of_weekend = {"average past gap": ((test_rows["reopening_gap"] - training_rows["reopening_gap"].mean()) ** 2).sum()}
        for name, predictors in regressions.items():
            model = LinearRegression().fit(training_rows[predictors], training_rows["reopening_gap"])
            errors_of_weekend[name] = ((test_rows["reopening_gap"] - model.predict(test_rows[predictors])) ** 2).sum()
        errors.append(errors_of_weekend)
    errors = pd.DataFrame(errors)                       # one line per predicted weekend

    draws = draw_weekends(len(errors))
    benchmark = errors["average past gap"].to_numpy()
    table = []
    for name in regressions:
        model_errors = errors[name].to_numpy()
        resampled = 1 - model_errors[draws].sum(axis=1) / benchmark[draws].sum(axis=1)
        low, high = np.percentile(resampled, [2.5, 97.5])
        table.append({"regression": name, "out_of_sample_r_squared_%": round(100 * (1 - model_errors.sum() / benchmark.sum()), 1),
                      "interval_low_%": round(100 * low, 1), "interval_high_%": round(100 * high, 1), "weekends": len(errors)})
    return pd.DataFrame(table)


def check_without_the_largest_weekend(sample):
    # A regression minimises squared errors, so one weekend with very large gaps can decide the slope alone.
    # On 20 November 2026 almost every share jumped, and NVDA opened 33% higher. We compute everything again without this weekend.
    # <- AI (Claude): added after all the results had been read. It measures how sensitive they are and is not a new test.
    largest_weekend = weekend_with_the_largest_gaps(sample)
    table = []
    for sample_name, rows in (("all weekends", sample), (f"without {largest_weekend}", sample[sample["friday"] != largest_weekend])):
        test = permutation_test_by_weekend(rows, "token_return_weekend")
        table.append({"sample": sample_name, "measure": "sign agreement (%)", "value": round(100 * test["observed"], 1),
                      "p_value": round(test["p_value"], 4), "rows": len(rows)})

        slopes = pass_through_table(rows)
        slopes = slopes[(slopes["sample"] == "all rows") & (slopes["predictor"] == "token_return_weekend")].set_index("regression")
        slopes.loc["own Bitcoin slopes"] = pass_through_with_own_bitcoin_slopes(rows).set_index("predictor").loc["token_return_weekend"]
        for regression, slope in slopes.iterrows():
            table.append({"sample": sample_name, "measure": f"slope, {regression}", "value": slope["slope"],
                          "interval_low": slope["interval_low"], "interval_high": slope["interval_high"]})

        for _, score in out_of_sample_r_squared(rows).iterrows():
            table.append({"sample": sample_name, "measure": f"out-of-sample R squared (%), {score['regression']}",
                          "value": score["out_of_sample_r_squared_%"],
                          "interval_low": score["interval_low_%"], "interval_high": score["interval_high_%"]})
    return pd.DataFrame(table)[["sample", "measure", "value", "interval_low", "interval_high", "p_value", "rows"]]


def simulate_one_strength(strength, returns, gaps):
    # Makes artificial tokens with a known link to the gaps, and counts how often the permutation test finds this link at the 5% level.
    # The sign of a missing value is set to 0, so it counts neither as an agreement nor as a disagreement.
    random_generator = np.random.default_rng(RANDOM_SEED)
    weekends = np.arange(len(gaps))
    gap_signs = np.nan_to_num(np.sign(gaps))
    agreements, detections = [], 0
    for _ in range(SIMULATED_SAMPLES):
        returns_of_another_weekend = returns[random_generator.permutation(weekends)]
        token_signs = np.nan_to_num(np.sign(strength * gaps + returns_of_another_weekend))

        # Cell (a, b) compares the token on weekend a with the gaps of weekend b.
        # The balance is the number of agreements minus the number of disagreements. The pairs are the number of comparisons.
        # The real order reads the diagonal of the two tables. A shuffle reads another cell in each line, so nothing is computed twice.
        balance = token_signs @ gap_signs.T
        pairs = np.abs(token_signs) @ np.abs(gap_signs).T
        observed = (1 + np.trace(balance) / np.trace(pairs)) / 2
        orders = random_generator.permuted(np.tile(weekends, (SIMULATED_SHUFFLES, 1)), axis=1)
        shuffled = (1 + balance[weekends, orders].sum(axis=1) / pairs[weekends, orders].sum(axis=1)) / 2

        agreements.append(observed)
        detections += permutation_p_value(shuffled, observed) < 0.05
    return {"strength_of_the_link": round(strength, 2), "average_sign_agreement_%": round(100 * np.mean(agreements), 1),
            "detected_at_5%_level_%": round(100 * detections / SIMULATED_SAMPLES, 1)}


def power_of_the_test(sample):
    # <- AI (Claude): this simulation is not in the course. A test that finds nothing means little if it could not have found anything.
    # An artificial token is: strength x real gap + real token returns of another weekend, both in standard deviations.
    # The second part carries no information, but it keeps the way in which the ten tokens move together.
    returns = one_row_per_weekend(sample, "token_return_weekend")
    gaps = one_row_per_weekend(sample, "reopening_gap")
    returns, gaps = (returns / returns.std()).to_numpy(), (gaps / gaps.std()).to_numpy()
    strengths = np.arange(0, 0.41, 0.04)
    return pd.DataFrame(Parallel(n_jobs=NUMBER_OF_CORES)(delayed(simulate_one_strength)(strength, returns, gaps) for strength in strengths))


def types_of_weekends(sample):
    # Course, Lecture 12 (03_GMM.ipynb): fit a mixture of Gaussians with 1 to 5 groups, and keep the number that has the lowest BIC.
    # Each weekend is described by three numbers. The gap is not one of them, so the groups do not know the outcome.
    weekends = sample.groupby("friday").agg(bitcoin_return=("bitcoin_return_weekend", "first"),
                                            average_token_return=("token_return_weekend", "mean"),
                                            spread_between_tokens=("token_return_weekend", "std"))
    standardised = StandardScaler().fit_transform(weekends)
    mixtures = {groups: GaussianMixture(n_components=groups, n_init=10, random_state=RANDOM_SEED).fit(standardised) for groups in range(1, 6)}
    bic_table = []
    for groups, mixture in mixtures.items():
        weekends_per_group = np.bincount(mixture.predict(standardised), minlength=groups)
        bic_table.append({"groups": groups, "bic": round(mixture.bic(standardised), 1), "smallest_group": weekends_per_group.min()})
    bic_table = pd.DataFrame(bic_table)

    # If the BIC prefers a single group, there are no types of weekends. We then show two groups, only as an illustration.
    best_number = int(bic_table.loc[bic_table["bic"].idxmin(), "groups"])
    weekends["group"] = mixtures[max(best_number, 2)].predict(standardised)
    data = sample.merge(weekends[["group"]], left_on="friday", right_index=True)
    table = []
    for group, rows in data.groupby("group"):
        members = weekends[weekends["group"] == group]
        test = permutation_test_by_weekend(rows, "token_return_weekend")
        table.append({"group": int(group) + 1, "weekends": len(members), "rows": len(rows),
                      "average_bitcoin_return_%": round(100 * members["bitcoin_return"].mean(), 2),
                      "average_token_return_%": round(100 * members["average_token_return"].mean(), 2),
                      "average_spread_between_tokens_%": round(100 * members["spread_between_tokens"].mean(), 2),
                      "sign_agreement_%": round(100 * test["observed"], 1), "expected_by_chance_%": round(100 * test["expected_by_chance"], 1),
                      "p_value": round(test["p_value"], 4)})
    return bic_table, pd.DataFrame(table)


def main():
    # Runs the four steps in order. Each line computes a table, prints it and writes it in results/.
    sample = load_clean_sample()
    forecasts = pd.read_csv(f"{RESULTS_FOLDER}/course_methods_forecasts.csv")
    show_and_save(classification_scores(forecasts), "Step 1. Confusion matrix and scores, walk-forward", "classification_scores.csv")
    show_and_save(errors_of_the_logistic_regression(forecasts, sample), "Step 1. Where the logistic regression is wrong",
                  "logistic_errors_by_group.csv")
    show_and_save(pass_through_table(sample), "Step 2. Slopes of the size of the gap", "pass_through_slopes.csv")
    show_and_save(pass_through_with_own_bitcoin_slopes(sample), "Step 2. The same slopes when each share has its own link with Bitcoin",
                  "pass_through_own_bitcoin_slopes.csv")
    show_and_save(out_of_sample_r_squared(sample), "Step 2. Out-of-sample R squared of the size of the gap",
                  "pass_through_out_of_sample.csv")
    show_and_save(check_without_the_largest_weekend(sample), "Step 2. The same results without the weekend that has the largest gaps",
                  "check_without_largest_weekend.csv")
    show_and_save(power_of_the_test(sample), "Step 3. What the permutation test can detect", "power_of_permutation_test.csv")
    bic_table, group_table = types_of_weekends(sample)
    show_and_save(bic_table, "Step 4. Number of types of weekends", "weekend_types_bic.csv")
    show_and_save(group_table, "Step 4. The types of weekends", "weekend_types.csv")


if __name__ == "__main__":
    main()
