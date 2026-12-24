# Stage 4: do the other methods of the course do better than the logistic regression?
#
# Every model gets the same eight predictors (specification I), the same splits, the same benchmark and the same bootstrap as in stage 3.
# The question behind each method:
#
#   LASSO and ridge (Lecture 4)               which predictors survive a penalty?
#   Decision tree and AdaBoost (Lecture 6)    does a non-linear model find more?
#   Gaussian process classifier (Lecture 10)  are its probabilities better?
#   k nearest neighbours (Lecture 6)          do similar weekends have similar gaps?
#   Bagging (Lecture 6)                       does averaging many trees make the tree more stable?
#   Neural network (Lecture 7)                does a small network find more?
#   Principal components (Lecture 11)         how much of the weekend move is common to the ten tokens?
#
# The last three models were added on 24 December 2026, after the results of the other models had been read.
# Reads results/panel.csv and writes ten files in results/ (the name of each file is in main(), at the end).
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from settings import RESULTS_FOLDER, RANDOM_SEED, NUMBER_OF_CORES
from shared_functions import (load_clean_sample, make_logistic_regression, majority_class, train_test_splits, split_rows, accuracy,
                              one_row_per_weekend, permutation_test_by_weekend, bootstrap_accuracy_differences, draw_weekends)

PREDICTORS = ["token_return_extended_session", "token_return_weekend", "bitcoin_return_weekend", "usdt_return_weekend",
              "token_return_sunday_evening", "sp500_futures_return_sunday", "nasdaq_futures_return_sunday", "share_return_after_hours"]
OUTCOME = "gap_is_positive"


# ---------------------------------------------------------------- 1. The models and their settings

def weekend_folds(training_rows):
    # Course, Lecture 4 (5-fold cross-validation), with folds made of whole weekends.
    # Ordinary folds would put tokens of the same weekend on both sides, and the settings would look better than they are.  # <- AI (Claude)
    return list(GroupKFold(n_splits=5).split(training_rows, groups=training_rows["friday"]))


def make_lasso(training_rows):
    # Course, Lecture 4 (regularisation, case q = 1), applied here to a logistic regression: the penalty drives useless coefficients to zero.
    # Its strength is chosen among 20 values by cross-validation on the log-loss.
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-3, 2, 20), cv=weekend_folds(training_rows), l1_ratios=(1.0,), solver="saga", scoring="neg_log_loss",
        max_iter=5000, random_state=RANDOM_SEED))


def make_ridge(training_rows):
    # Course, Lecture 4 (ridge_regression.py): the penalty shrinks the coefficients but keeps all of them.
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-3, 2, 20), cv=weekend_folds(training_rows), l1_ratios=(0.0,), solver="lbfgs", scoring="neg_log_loss",
        max_iter=5000, random_state=RANDOM_SEED))


def make_tree(training_rows):
    # Course, Lecture 6 (auto_tree.py). A deep tree would learn the noise by heart, so the depth stays between 1 and 3.
    # Tuned on the Brier score, because a leaf with a single class predicts 0 or 1 and gives an infinite log-loss.     # <- AI (Claude)
    settings = {"max_depth": [1, 2, 3], "min_samples_leaf": [20, 50]}
    return GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_SEED), settings, cv=weekend_folds(training_rows), scoring="neg_brier_score")


def make_adaboost(training_rows):
    # Course, Lecture 6 (AdaBoost.py): many small trees, each one correcting the errors of the previous ones.
    settings = {"n_estimators": [50, 200], "learning_rate": [0.1, 1.0]}
    boosted_trees = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=RANDOM_SEED)
    return GridSearchCV(boosted_trees, settings, cv=weekend_folds(training_rows), scoring="neg_brier_score")


def make_gaussian_process(training_rows):
    # Course, Lecture 10 (scikit-gpc.py): RBF kernel. Its scale and its length maximise the likelihood, so no cross-validation is needed.
    kernel = ConstantKernel(1.0) * RBF(1.0)
    return make_pipeline(StandardScaler(), GaussianProcessClassifier(kernel, random_state=RANDOM_SEED))


def make_nearest_neighbours(training_rows):
    # Course, Lecture 6 (auto_class_knn.py): the forecast is the vote of the k most similar past rows. The predictors must be standardised.
    settings = {"kneighborsclassifier__n_neighbors": [15, 35, 75]}
    neighbours = make_pipeline(StandardScaler(), KNeighborsClassifier())
    return GridSearchCV(neighbours, settings, cv=weekend_folds(training_rows), scoring="neg_brier_score")


def make_bagging(training_rows):
    # Course, Lecture 6 (bagging.py): 100 trees, each one fitted on another random draw of the rows, and the average of their probabilities.
    settings = {"estimator__min_samples_leaf": [20, 50]}
    trees = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=RANDOM_SEED)
    return GridSearchCV(trees, settings, cv=weekend_folds(training_rows), scoring="neg_brier_score")


def make_neural_network(training_rows):
    # Course, Lecture 7 (multilayer perceptron): one hidden layer of 8 neurons, because about 500 rows cannot train a deep network.
    # The penalty alpha replaces early stopping, which would need validation weekends taken out of a small sample.     # <- AI (Claude)
    settings = {"mlpclassifier__alpha": [1.0, 10.0, 100.0]}
    network = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=2000, random_state=RANDOM_SEED))
    return GridSearchCV(network, settings, cv=weekend_folds(training_rows), scoring="neg_brier_score")


MODELS = {
    "logistic": lambda training_rows: make_logistic_regression(),
    "lasso": make_lasso,
    "ridge": make_ridge,
    "tree": make_tree,
    "adaboost": make_adaboost,
    "gaussian_process": make_gaussian_process,
    "nearest_neighbours": make_nearest_neighbours,
    "bagging": make_bagging,
    "neural_network": make_neural_network,
}


# ---------------------------------------------------------------- 2. Forecasts and scores

def fit_and_forecast(training_rows, test_rows):
    # Fits every model on the training weekends. Returns its 0/1 forecasts and its probabilities of a rise on the test weekends.
    # Also returns the coefficients of the LASSO, to see which predictors it keeps.
    # The solver of the LASSO warns when it stops at its maximum number of iterations. The result is still usable.
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.simplefilter("ignore", FutureWarning)
    block = test_rows[["friday", "token", OUTCOME]].copy()
    block["majority"] = majority_class(training_rows)
    block["majority_probability"] = training_rows[OUTCOME].mean()
    for name, make_model in MODELS.items():
        model = make_model(training_rows).fit(training_rows[PREDICTORS], training_rows[OUTCOME])
        block[name] = model.predict(test_rows[PREDICTORS])
        block[f"{name}_probability"] = model.predict_proba(test_rows[PREDICTORS])[:, 1]
        if name == "lasso":
            lasso_coefficients = model[-1].coef_[0]
    return block, lasso_coefficients


def forecast_out_of_sample(sample, evaluation):
    # One row per predicted token and weekend. The weekends do not depend on each other, so several cores work on them at the same time.
    splits = [split_rows(sample, *split) for split in train_test_splits(sample["friday"].unique(), evaluation)]
    results = Parallel(n_jobs=NUMBER_OF_CORES)(delayed(fit_and_forecast)(*split) for split in splits)
    return pd.concat([block for block, _ in results]), [coefficients for _, coefficients in results]


def probability_scores(forecasts, model):
    # Two scores of a probability, one value per forecast. Lower is better, and always saying 50% gives 0.25 and 0.693.
    #   Brier score: the squared distance between the probability and the outcome.
    #   Log-loss (Course, Lecture 10, scikit-gpc.py): it punishes a confident mistake much more.
    probability = np.clip(forecasts[f"{model}_probability"].to_numpy(float), 1e-6, 1 - 1e-6)      # <- AI (Claude): avoids log(0)
    outcome = forecasts[OUTCOME].to_numpy(float)
    return {"brier": (probability - outcome) ** 2,
            "log_loss": -(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))}


def bootstrap_score_differences(forecasts, comparisons):
    # Same bootstrap over whole weekends as for the accuracy. A negative difference means that the model beats its reference.
    weekends = forecasts["friday"].unique()
    rows_of_weekend = forecasts.groupby("friday").indices
    rows_per_weekend = np.array([len(rows_of_weekend[weekend]) for weekend in weekends])
    draws = draw_weekends(len(weekends))
    table = []
    for model, reference in comparisons:
        for score in ("brier", "log_loss"):
            difference = probability_scores(forecasts, model)[score] - probability_scores(forecasts, reference)[score]
            sum_per_weekend = np.array([difference[rows_of_weekend[weekend]].sum() for weekend in weekends])
            resampled = sum_per_weekend[draws].sum(axis=1) / rows_per_weekend[draws].sum(axis=1)
            low, high = np.percentile(resampled, [2.5, 97.5])
            table.append({"comparison": f"{model} - {reference}, {score}", "value": round(sum_per_weekend.sum() / rows_per_weekend.sum(), 4),
                          "interval_low": round(low, 4), "interval_high": round(high, 4)})
    return pd.DataFrame(table)


def accuracy_table(forecasts, evaluation):
    other_models = [name for name in MODELS if name != "logistic"]
    comparisons = [(f"{name} - majority", name, "majority") for name in other_models]
    comparisons += [(f"{name} - logistic", name, "logistic") for name in other_models]
    accuracies = pd.DataFrame([{"comparison": f"{name} accuracy", "points": round(100 * accuracy(forecasts, name), 1),
                                "predictions": len(forecasts), "weekends": forecasts["friday"].nunique()} for name in ["majority", *MODELS]])
    table = pd.concat([accuracies, bootstrap_accuracy_differences(forecasts, comparisons)])
    table.insert(0, "evaluation", evaluation)
    return table[["evaluation", "comparison", "points", "interval_low", "interval_high", "predictions", "weekends"]]


def score_table(forecasts, evaluation):
    averages = pd.DataFrame([{"comparison": f"{name}, {score}", "value": round(float(values.mean()), 4)}
                             for name in ["majority", *MODELS] for score, values in probability_scores(forecasts, name).items()])
    comparisons = [("logistic", "majority"), ("gaussian_process", "majority"), ("gaussian_process", "logistic"), ("ridge", "logistic")]
    table = pd.concat([averages, bootstrap_score_differences(forecasts, comparisons)])
    table.insert(0, "evaluation", evaluation)
    return table


# ---------------------------------------------------------------- 3. A look inside the models

def penalised_coefficients(test_coefficients, walk_forward_coefficients, training_rows):
    # How often LASSO keeps each predictor in the walk-forward, and the coefficients fitted on the first 80% of the weekends.
    ridge = make_ridge(training_rows).fit(training_rows[PREDICTORS], training_rows[OUTCOME])
    share_kept = np.mean([coefficients != 0 for coefficients in walk_forward_coefficients], axis=0)
    table = pd.DataFrame({"predictor": PREDICTORS,
                          "lasso_coefficient": np.round(test_coefficients[0], 3),
                          "share_of_walk_forward_fits_kept_by_lasso": np.round(share_kept, 3),
                          "ridge_coefficient": np.round(ridge[-1].coef_[0], 3)})
    return table.sort_values("share_of_walk_forward_fits_kept_by_lasso", ascending=False)


def look_inside_the_trees(training_rows):
    # The rule found by the tree in plain text, the settings chosen, and the weight of each predictor in the tree and in AdaBoost.
    tree = make_tree(training_rows).fit(training_rows[PREDICTORS], training_rows[OUTCOME])
    adaboost = make_adaboost(training_rows).fit(training_rows[PREDICTORS], training_rows[OUTCOME])
    importance = pd.DataFrame({"predictor": PREDICTORS,
                               "tree_importance": np.round(tree.best_estimator_.feature_importances_, 3),
                               "adaboost_importance": np.round(adaboost.best_estimator_.feature_importances_, 3)})
    rules = (f"Fitted on the first 80% of the weekends ({len(training_rows)} rows).\n"
             f"Tree settings: {tree.best_params_}\n"
             f"AdaBoost settings: {adaboost.best_params_}\n\n"
             + export_text(tree.best_estimator_, feature_names=PREDICTORS, decimals=4))
    return importance.sort_values("adaboost_importance", ascending=False), rules


# ---------------------------------------------------------------- 4. Principal components of the weekend returns

def principal_components(sample):
    # Course, Lecture 11 (PCA.py and Principal_ComponentAnalysis_01.ipynb): what do the ten tokens have in common over a weekend?
    # One row per weekend and one column per token. The PCA has no target, so it uses all the weekends, as a description.
    returns = one_row_per_weekend(sample, "token_return_weekend")
    # A token excluded on a weekend gets the mean of the other tokens of that weekend.      # <- AI (Claude): keeps the weekend in the table
    returns = returns.apply(lambda weekend: weekend.fillna(weekend.mean()), axis=1)
    # Each token is standardised, so that the components describe common moves rather than the most volatile tokens.
    average, spread = returns.mean(), returns.std(ddof=0)
    standardised = (returns - average) / spread
    pca = PCA(random_state=RANDOM_SEED).fit(standardised)

    explained_variance = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                                       "explained_variance_%": np.round(100 * pca.explained_variance_ratio_, 1)})
    first_component, second_component = pca.components_[0], pca.components_[1]
    if first_component.mean() < 0:              # the sign of a component is arbitrary: we make it rise with the tokens
        first_component = -first_component
    loadings = pd.DataFrame({"token": returns.columns, "first_component": first_component, "second_component": second_component}).round(3)

    # The score is one number per weekend: the size of the common move. Which public market does it follow?
    common_move = standardised.to_numpy() @ first_component
    public_returns = sample.groupby("friday")[["bitcoin_return_weekend", "sp500_futures_return_sunday", "nasdaq_futures_return_sunday"]].first()
    public_returns = public_returns.loc[returns.index]
    tests = [{"test": f"correlation of the first component with {name}", "value": round(float(np.corrcoef(common_move, values)[0, 1]), 2)}
             for name, values in public_returns.items()]
    tests.append({"test": "correlation of the first component with the mean token return",
                  "value": round(float(np.corrcoef(common_move, returns.mean(axis=1))[0, 1]), 2)})

    # Split each token return into the part explained by the first component and the rest, and test both parts against the gap.
    explained_returns = pd.DataFrame(np.outer(common_move, first_component) * spread.to_numpy() + average.to_numpy(),
                                     index=returns.index, columns=returns.columns)
    data = sample.copy()
    data["common_part"] = [explained_returns.at[friday, token] for friday, token in zip(data["friday"], data["token"])]
    data["rest"] = data["token_return_weekend"] - data["common_part"]
    data["share_specific_gap"] = data["reopening_gap"] - data.groupby("friday")["reopening_gap"].transform("mean")
    for label, signal, outcome in (("rest of the return and share-specific gap", "rest", "share_specific_gap"),
                                   ("common part and gap", "common_part", "reopening_gap")):
        test = permutation_test_by_weekend(data, signal, outcome)
        tests.append({"test": f"sign agreement (%), {label}", "value": round(100 * test["observed"], 1),
                      "expected_by_chance_%": round(100 * test["expected_by_chance"], 1), "p_value": round(test["p_value"], 4)})
    return explained_variance, loadings, pd.DataFrame(tests)


# ---------------------------------------------------------------- 5. Do large moves carry more information?

def agreement_by_size_of_move(sample):
    # The rows are sorted by the size of the token's move and cut into five groups of equal size. Exploratory: five groups are looked at.
    table = []
    for window in ["token_return_weekend", "token_return_extended_session"]:
        moves = sample[sample[window] != 0].copy()
        moves["fifth"] = pd.qcut(moves[window].abs(), 5, labels=[1, 2, 3, 4, 5])
        for fifth, rows in moves.groupby("fifth", observed=True):
            test = permutation_test_by_weekend(rows, window)
            table.append({"window": window, "fifth_of_size": int(fifth), "rows": len(rows),
                          "median_size_of_move_%": round(100 * float(rows[window].abs().median()), 2),
                          "sign_agreement_%": round(100 * test["observed"], 1), "p_value": round(test["p_value"], 4)})
    return pd.DataFrame(table)


# ---------------------------------------------------------------- Run every step and save the tables

def show_and_save(table, title, file_name):
    print(f"\n{title}")
    print(table.to_string(index=False))
    table.to_csv(f"{RESULTS_FOLDER}/{file_name}", index=False)


def main():
    sample = load_clean_sample()

    test_forecasts, test_coefficients = forecast_out_of_sample(sample, "80/20 test part")
    walk_forecasts, walk_forward_coefficients = forecast_out_of_sample(sample, "walk-forward")
    evaluations = [(test_forecasts, "80/20 test part"), (walk_forecasts, "walk-forward")]
    show_and_save(pd.concat([accuracy_table(*evaluation) for evaluation in evaluations]), "Accuracy of every method", "course_methods_accuracy.csv")
    show_and_save(pd.concat([score_table(*evaluation) for evaluation in evaluations]), "Quality of the probabilities",
                  "course_methods_probability_scores.csv")

    walk_forecasts.to_csv(f"{RESULTS_FOLDER}/course_methods_forecasts.csv", index=False)       # read by stage 5, to look at the errors

    training_weekends, test_weekends = train_test_splits(sample["friday"].unique(), "80/20 test part")[0]
    training_rows, _ = split_rows(sample, training_weekends, test_weekends)
    coefficients = penalised_coefficients(test_coefficients, walk_forward_coefficients, training_rows)
    show_and_save(coefficients, "What LASSO and ridge keep", "lasso_and_ridge_coefficients.csv")
    importance, rules = look_inside_the_trees(training_rows)
    show_and_save(importance, "Weight of each predictor in the tree and in AdaBoost", "tree_and_adaboost_importance.csv")
    print("\n" + rules)
    with open(f"{RESULTS_FOLDER}/decision_tree_rules.txt", "w", encoding="utf-8") as file:
        file.write(rules)

    explained_variance, loadings, pca_tests = principal_components(sample)
    show_and_save(explained_variance, "PCA of the weekend returns", "pca_explained_variance.csv")
    show_and_save(loadings, "Weight of each token in the first two components", "pca_loadings.csv")
    show_and_save(pca_tests, "What the first component follows, and what it leaves out", "pca_tests.csv")
    show_and_save(agreement_by_size_of_move(sample), "Sign agreement by size of the move (exploratory)", "sign_agreement_by_move_size.csv")


if __name__ == "__main__":
    main()
