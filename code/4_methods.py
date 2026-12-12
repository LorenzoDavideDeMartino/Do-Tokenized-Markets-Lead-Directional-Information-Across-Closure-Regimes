# Stage 4: the methods of the course, evaluated exactly like the logistic
# regressions of stage 3 (same sample, same 80/20 split, same walk-forward,
# same majority-class benchmark, same bootstrap over dates).
#
#   LASSO and ridge (Lecture 4)      which predictors survive a penalty?
#   Decision tree and AdaBoost (6)   does a non-linear model do better?
#   Gaussian process classifier (10) are its probabilities better? (Brier score, log-loss)
#   PCA (Lecture 11)                 how much of the weekend move is common to all tokens?
#
# All models use the eight predictors of specification I. Their settings
# (penalty, depth, number of rounds) are chosen by 5-fold cross-validation on the
# training weekends only, with folds made of whole weekends.
#
# Reads resultats/panel.csv. Writes methods.csv, probabilities.csv,
# lasso_selection.csv, tree_adaboost.csv, tree_rules.txt, by_size.csv, pca.csv,
# pca_loadings.csv and pca_tests.csv in resultats/. Written with the help of
# Claude (Anthropic), at the author's request, then reviewed and run by the author.

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from config import RESULTS, SEED, N_DRAWS
from common import (load_clean_sample, make_logistic, train_test_splits, majority_class,
                    permutation_test_by_date, bootstrap_accuracy_differences)

# The saga solver of LASSO warns when it stops at max_iter; the result is still used.
warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", FutureWarning)

PREDICTORS = ["X_ext", "X_we", "btc_we", "usdt_we", "X_sun", "es_sun", "nq_sun", "stock_ext"]


def weekend_folds(train):
    # Five cross-validation folds in which a weekend is never split.
    return list(GroupKFold(n_splits=5).split(train, groups=train["friday"]))


def make_lasso(train):
    # Penalised logistic regression. The penalty strength is chosen among 20
    # values by cross-validation on the log-loss.
    model = LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=weekend_folds(train), l1_ratios=(1.0,),
                                 solver="saga", scoring="neg_log_loss", max_iter=5000, random_state=SEED)
    return make_pipeline(StandardScaler(), model)


def make_ridge(train):
    model = LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=weekend_folds(train), l1_ratios=(0.0,),
                                 solver="lbfgs", scoring="neg_log_loss", max_iter=5000, random_state=SEED)
    return make_pipeline(StandardScaler(), model)


def make_tree(train):
    # The trees are tuned on the Brier score: a pure leaf predicts a probability
    # of 0 or 1, which gives an infinite log-loss.
    settings = {"max_depth": [1, 2, 3], "min_samples_leaf": [20, 50]}
    return GridSearchCV(DecisionTreeClassifier(random_state=SEED), settings,
                        cv=weekend_folds(train), scoring="neg_brier_score")


def make_adaboost(train):
    # AdaBoost on trees with a single split (stumps).
    settings = {"n_estimators": [50, 200], "learning_rate": [0.1, 1.0]}
    boost = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=SEED)
    return GridSearchCV(boost, settings, cv=weekend_folds(train), scoring="neg_brier_score")


def make_gpc(train):
    # The scale and length of the kernel are set by maximising the likelihood of
    # the training rows, so no cross-validation is needed.
    return make_pipeline(StandardScaler(),
                         GaussianProcessClassifier(ConstantKernel(1.0) * RBF(1.0), random_state=SEED))


MODELS = {"logistic": lambda train: make_logistic(), "lasso": make_lasso, "ridge": make_ridge,
          "tree": make_tree, "adaboost": make_adaboost, "gpc": make_gpc}


def forecasts(sample, evaluation):
    # One row per predicted token-weekend: the outcome, and for every model its
    # 0/1 forecast and its probability of a rise. Also returns the fitted LASSO
    # models, to see which predictors they keep.
    parts, lasso_models = [], []
    for train_dates, test_dates in train_test_splits(sample["friday"].unique(), evaluation):
        train = sample[sample["friday"].isin(train_dates)]
        test = sample[sample["friday"].isin(test_dates)]
        out = test[["friday", "y"]].copy()
        out["majority"] = majority_class(train)
        out["majority_p"] = train["y"].mean()          # the share of rises in the training rows
        for name, make in MODELS.items():
            model = make(train).fit(train[PREDICTORS], train["y"])
            out[name] = model.predict(test[PREDICTORS])
            out[f"{name}_p"] = model.predict_proba(test[PREDICTORS])[:, 1]
            if name == "lasso":
                lasso_models.append(model[-1])
        parts.append(out)
    return pd.concat(parts), lasso_models


def brier_and_log_loss(forecast_table, model):
    # Two scores of a probability p for an outcome y (0 or 1), lower is better:
    # Brier score (p - y)^2, and log-loss -log(p) if y = 1, -log(1 - p) if y = 0.
    # 0.25 and 0.693 are the scores of always saying 50%.
    p = np.clip(forecast_table[f"{model}_p"].to_numpy(float), 1e-6, 1 - 1e-6)
    y = forecast_table["y"].to_numpy(float)
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_score_differences(forecast_table, comparisons):
    # Like the accuracy bootstrap of common.py, for the Brier score and the
    # log-loss: whole dates are drawn with replacement. A negative difference
    # means that the first model is better.
    rng = np.random.default_rng(SEED)
    dates = forecast_table["friday"].unique()
    rows_of_date = forecast_table.groupby("friday").indices
    n_per_date = np.array([len(rows_of_date[d]) for d in dates])
    draws = rng.integers(0, len(dates), size=(N_DRAWS, len(dates)))
    rows = []
    for label, a, b in comparisons:
        for k, score in enumerate(("brier", "log_loss")):
            difference = brier_and_log_loss(forecast_table, a)[k] - brier_and_log_loss(forecast_table, b)[k]
            sum_per_date = np.array([difference[rows_of_date[d]].sum() for d in dates])
            resampled = sum_per_date[draws].sum(1) / n_per_date[draws].sum(1)
            low, high = np.percentile(resampled, [2.5, 97.5])
            rows.append({"comparison": f"{label}, {score}", "value": round(sum_per_date.sum() / n_per_date.sum(), 4),
                         "ci95_low": round(low, 4), "ci95_high": round(high, 4)})
    return pd.DataFrame(rows)


def accuracy_and_score_tables(sample):
    accuracy_rows, score_rows, lasso_kept = [], [], {}
    models = ["majority"] + list(MODELS)
    comparisons = ([(f"{m} - majority", m, "majority") for m in MODELS if m != "logistic"]
                   + [(f"{m} - logistic", m, "logistic") for m in MODELS if m != "logistic"])
    score_comparisons = [("logistic - majority", "logistic", "majority"), ("gpc - majority", "gpc", "majority"),
                         ("gpc - logistic", "gpc", "logistic"), ("ridge - logistic", "ridge", "logistic")]
    for evaluation in ("80/20 test part", "walk-forward"):
        table, lasso_models = forecasts(sample, evaluation)
        for m in models:
            accuracy_rows.append({"evaluation": evaluation, "comparison": f"{m} accuracy",
                                  "points": round(100 * float((table[m] == table["y"]).mean()), 1),
                                  "n_predictions": len(table), "n_dates": table["friday"].nunique()})
        differences = bootstrap_accuracy_differences(table, comparisons)
        accuracy_rows += [{"evaluation": evaluation, "comparison": r.pop("difference"), **r}
                          for r in differences.to_dict("records")]
        for m in models:
            brier, log_loss = brier_and_log_loss(table, m)
            score_rows.append({"evaluation": evaluation, "comparison": f"{m}, brier", "value": round(float(brier.mean()), 4)})
            score_rows.append({"evaluation": evaluation, "comparison": f"{m}, log_loss", "value": round(float(log_loss.mean()), 4)})
        score_rows += [{"evaluation": evaluation, **r}
                       for r in bootstrap_score_differences(table, score_comparisons).to_dict("records")]
        if evaluation == "walk-forward":
            lasso_kept["share_of_windows_kept_by_lasso"] = np.mean([m.coef_[0] != 0 for m in lasso_models], axis=0)
        else:
            lasso_kept["lasso_coefficient_80_20"] = lasso_models[0].coef_[0]
    accuracy_table = pd.DataFrame(accuracy_rows)[["evaluation", "comparison", "points", "ci95_low",
                                                  "ci95_high", "n_predictions", "n_dates"]]
    return accuracy_table, pd.DataFrame(score_rows), lasso_kept


def eighty_percent_training_part(sample):
    dates = sorted(sample["friday"].unique())
    return sample[sample["friday"].isin(train_test_splits(dates, "80/20 test part")[0][0])]


def pca_of_weekend_returns(sample):
    # PCA of the pure-weekend returns, one row per weekend and one column per
    # token. A token missing on a weekend (an excluded row) gets the mean of the
    # other tokens that weekend. Each token is standardised, so the components
    # describe co-movement rather than the most volatile tokens. The PCA has no
    # target and uses all weekends, as a description.
    table = sample.pivot_table(index="friday", columns="token", values="X_we")
    table = table.apply(lambda weekend: weekend.fillna(weekend.mean()), axis=1)
    means, stds = table.mean(), table.std(ddof=0)
    standardised = (table - means) / stds
    pca = PCA(random_state=SEED).fit(standardised)

    loadings = pd.DataFrame({"token": table.columns, "loading_pc1": pca.components_[0],
                             "loading_pc2": pca.components_[1]})
    if loadings["loading_pc1"].mean() < 0:      # orient PC1 so that it rises with the tokens
        loadings["loading_pc1"] *= -1
    pc1 = loadings["loading_pc1"].to_numpy()
    pc1_score = standardised.to_numpy() @ pc1   # one number per weekend: the common move
    explained = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                              "explained_variance_%": np.round(100 * pca.explained_variance_ratio_, 1)})

    # What does the common move follow?
    public = sample.groupby("friday")[["btc_we", "es_sun", "nq_sun"]].first().loc[table.index]
    tests = [{"test": f"correlation of PC1 score with {c}", "value": round(float(np.corrcoef(pc1_score, public[c])[0, 1]), 2)}
             for c in public.columns]
    tests.append({"test": "correlation of PC1 score with the mean token return",
                  "value": round(float(np.corrcoef(pc1_score, table.mean(axis=1))[0, 1]), 2)})

    # Split each token's return into the part explained by PC1 (back in return
    # units) and the rest, and test both parts against the gap.
    pc1_part = pd.DataFrame(np.outer(pc1_score, pc1) * stds.to_numpy() + means.to_numpy(),
                            index=table.index, columns=table.columns)
    data = sample.copy()
    data["pc1_part"] = [pc1_part.at[f, t] for f, t in zip(data["friday"], data["token"])]
    data["outside_pc1"] = data["X_we"] - data["pc1_part"]
    data["gap_specific"] = data["gap"] - data.groupby("friday")["gap"].transform("mean")
    for label, x_col, y_col in (("part outside PC1 vs share-specific gap", "outside_pc1", "gap_specific"),
                                ("PC1 part vs gap", "pc1_part", "gap")):
        observed, mean_under_null, p = permutation_test_by_date(data, x_col, y_col)
        tests.append({"test": f"sign agreement, {label} (%)", "value": round(100 * observed, 1),
                      "mean_under_h0_%": round(100 * mean_under_null, 1), "p": round(p, 4)})
    return explained, loadings.round(3), pd.DataFrame(tests)


def agreement_by_size(sample):
    # Sign agreement of the token with the gap in five groups of equal size,
    # from the smallest to the largest moves. Exploratory: five groups are looked at.
    rows = []
    for window in ["X_we", "X_ext"]:
        data = sample[sample[window] != 0].copy()
        data["fifth"] = pd.qcut(data[window].abs(), 5, labels=[1, 2, 3, 4, 5])
        for fifth, group in data.groupby("fifth", observed=True):
            observed, _, p = permutation_test_by_date(group, window)
            rows.append({"window": window, "fifth_of_size": int(fifth), "n": len(group),
                         "median_abs_move_%": round(100 * float(group[window].abs().median()), 2),
                         "sign_agreement_%": round(100 * observed, 1), "p": round(p, 4)})
    return pd.DataFrame(rows)


def main():
    sample = load_clean_sample()

    print("\nAccuracy and probability scores of every model (this takes about five minutes)")
    accuracy_table, score_table, lasso_kept = accuracy_and_score_tables(sample)
    print(accuracy_table.to_string(index=False))
    print(score_table.to_string(index=False))
    accuracy_table.to_csv(f"{RESULTS}/methods.csv", index=False)
    score_table.to_csv(f"{RESULTS}/probabilities.csv", index=False)

    # Models fitted once on the 80/20 training part, to look inside them.
    train = eighty_percent_training_part(sample)
    ridge = make_ridge(train).fit(train[PREDICTORS], train["y"])
    lasso_kept["ridge_coefficient_80_20"] = ridge[-1].coef_[0]
    selection = pd.DataFrame({"variable": PREDICTORS, **{k: np.round(v, 3) for k, v in lasso_kept.items()}})
    selection = selection.sort_values("share_of_windows_kept_by_lasso", ascending=False)
    print("\nLASSO: standardised coefficients, and share of walk-forward windows that keep each predictor")
    print(selection.to_string(index=False))
    selection.to_csv(f"{RESULTS}/lasso_selection.csv", index=False)

    tree = make_tree(train).fit(train[PREDICTORS], train["y"])
    boost = make_adaboost(train).fit(train[PREDICTORS], train["y"])
    importance = pd.DataFrame({"variable": PREDICTORS,
                               "tree_importance": np.round(tree.best_estimator_.feature_importances_, 3),
                               "adaboost_importance": np.round(boost.best_estimator_.feature_importances_, 3)})
    importance = importance.sort_values("adaboost_importance", ascending=False)
    rules = (f"Fitted on the 80/20 training part ({len(train)} observations).\n"
             f"Tree settings: {tree.best_params_}\n"
             f"AdaBoost settings: {boost.best_params_}\n\n"
             + export_text(tree.best_estimator_, feature_names=PREDICTORS, decimals=4))
    print("\n" + rules)
    print(importance.to_string(index=False))
    importance.to_csv(f"{RESULTS}/tree_adaboost.csv", index=False)
    with open(f"{RESULTS}/tree_rules.txt", "w", encoding="utf-8") as f:
        f.write(rules)

    size = agreement_by_size(sample)
    print("\nSign agreement by fifth of the size of the move (exploratory)")
    print(size.to_string(index=False))
    size.to_csv(f"{RESULTS}/by_size.csv", index=False)

    explained, loadings, pca_tests = pca_of_weekend_returns(sample)
    print("\nPCA of the pure-weekend returns")
    print(explained.head(3).to_string(index=False))
    print(loadings.to_string(index=False))
    print(pca_tests.to_string(index=False))
    explained.to_csv(f"{RESULTS}/pca.csv", index=False)
    loadings.to_csv(f"{RESULTS}/pca_loadings.csv", index=False)
    pca_tests.to_csv(f"{RESULTS}/pca_tests.csv", index=False)


if __name__ == "__main__":
    main()
