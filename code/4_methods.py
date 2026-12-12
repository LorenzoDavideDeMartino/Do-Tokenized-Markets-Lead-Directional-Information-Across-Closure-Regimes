"""Stage 4: methods taught in the course, under the protocol of stage 3.

Each method answers one question of the paper and is evaluated exactly like the
logistic regressions of 3_analyse.py: the same sample, the same 80/20 split by
date, the same walk-forward, the majority class scored on the same observations,
and 95% intervals from a bootstrap over dates.

Methods so far
    LASSO and ridge (Lecture 4): penalised logistic regressions on the eight
    candidate variables. Which variables survive, and does the penalty
    forecast better than the unpenalised logistic regression?
    A shallow decision tree and AdaBoost on stumps (Lecture 6): does a
    non-linear model forecast better? A table of sign agreement by size of
    the token's move asks the same question directly (exploratory).
    Gaussian process classification (Lecture 10): does a flexible boundary with
    calibrated probabilities do better than the logistic regression? Since its
    purpose is the probabilities, every model is also scored on the Brier score
    and the log-loss.
    Principal component analysis (Lecture 11) of the weekend returns of the ten
    tokens: how much of the move is common, what the first component follows,
    and whether the part it leaves out still agrees with the share-specific gap.

Every setting (penalty, tree depth, number of boosting rounds) is chosen by
5-fold cross-validation on the training weekends only, with folds made of whole
dates, so that the ten tokens of a weekend are never split between fitting and
validation. The penalised logistic regressions are tuned on the log-loss, the
trees on the Brier score, because a pure leaf gives a probability of 0 or 1 and
an infinite log-loss.

Reads resultats/panel.csv. Writes resultats/methods.csv,
resultats/lasso_selection.csv, resultats/tree_adaboost.csv,
resultats/tree_rules.txt, resultats/by_size.csv, resultats/probabilities.csv,
resultats/pca.csv, resultats/pca_loadings.csv and resultats/pca_tests.csv.

Drafted with Claude (Anthropic) at the author's request, then reviewed and
run by the author (see the appendix of the paper).
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import common
from config import RESULTS, SEED


# Every variable of specification E, plus the share's own after-hours move.
CANDIDATES = ["X_ext", "X_we", "btc_we", "usdt_we", "X_sun", "es_sun", "nq_sun", "stock_ext"]
N_FOLDS = 5
C_GRID = np.logspace(-3, 2, 20)      # inverse penalty strengths tried by cross-validation
TREE_GRID = {"max_depth": [1, 2, 3], "min_samples_leaf": [20, 50]}
# Reduced from 12 to 4 combinations to keep the run short (see the journal).
ADABOOST_GRID = {"n_estimators": [50, 200], "learning_rate": [0.1, 1.0]}


def penalised(l1_ratio: float):
    """A factory: given the training rows, return a fitted-on-demand model.

    l1_ratio = 1 is LASSO, l1_ratio = 0 is ridge.
    """
    def make(train: pd.DataFrame):
        folds = list(GroupKFold(n_splits=N_FOLDS).split(train, groups=train["friday"]))
        solver = "saga" if l1_ratio > 0 else "lbfgs"
        clf = LogisticRegressionCV(Cs=C_GRID, cv=folds, l1_ratios=(l1_ratio,), solver=solver,
                                   scoring="neg_log_loss", max_iter=5000, random_state=SEED)
        return make_pipeline(StandardScaler(), clf)
    return make


def tuned(estimator, grid: dict):
    """A factory for a tree-based model whose settings are chosen by
    cross-validation over whole dates of the training part."""
    def make(train: pd.DataFrame):
        folds = list(GroupKFold(n_splits=N_FOLDS).split(train, groups=train["friday"]))
        return GridSearchCV(estimator, grid, cv=folds, scoring="neg_brier_score")
    return make


class Unpenalised:
    """The logistic regression of 3_analyse.py, wrapped like a scikit-learn model."""

    def fit(self, X, y):
        self.model = common.Logistic().fit(np.asarray(X, float), np.asarray(y))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, float))

    def predict_proba(self, X):
        p = self.model.predict_proba(np.asarray(X, float))
        return np.column_stack([1 - p, p])


MODELS = {
    "logistic": lambda train: Unpenalised(),
    "lasso": penalised(1.0),
    "ridge": penalised(0.0),
    "tree": tuned(DecisionTreeClassifier(random_state=SEED), TREE_GRID),
    "adaboost": tuned(AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=SEED),
                      ADABOOST_GRID),
    # The kernel's scale and length are set by maximising the marginal likelihood
    # of the training data, so no cross-validation is needed.
    "gpc": lambda train: make_pipeline(
        StandardScaler(), GaussianProcessClassifier(ConstantKernel(1.0) * RBF(1.0), random_state=SEED)),
}

PROB_PAIRS = [("logistic - majority", "logistic", "majority"),
              ("gpc - majority", "gpc", "majority"),
              ("gpc - logistic", "gpc", "logistic"),
              ("ridge - logistic", "ridge", "logistic")]


def scores(pred: pd.DataFrame, m: str) -> tuple[np.ndarray, np.ndarray]:
    """Brier score and log-loss of each predicted observation of model m."""
    p = np.clip(pred[f"{m}_p"].to_numpy(float), 1e-6, 1 - 1e-6)
    y = pred["y"].to_numpy(float)
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


def loss_bootstrap(pred: pd.DataFrame, pairs: list, n_boot: int = common.N_PERM) -> pd.DataFrame:
    """95% intervals of differences in mean Brier score and log-loss, drawing
    whole dates with replacement (as common.bootstrap_by_date does for accuracy).
    A negative difference means that the first model is better."""
    rng = np.random.default_rng(SEED)
    fridays = pred["friday"].unique()
    pos = pred.groupby("friday").indices
    n = np.array([len(pos[f]) for f in fridays])
    idx = rng.integers(0, len(fridays), size=(n_boot, len(fridays)))
    rows = []
    for label, a, b in pairs:
        for k, name in enumerate(("brier", "log_loss")):
            diff = scores(pred, a)[k] - scores(pred, b)[k]
            per_date = np.array([diff[pos[f]].sum() for f in fridays])
            draws = per_date[idx].sum(1) / n[idx].sum(1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            rows.append({"comparison": f"{label}, {name}", "value": round(per_date.sum() / n.sum(), 4),
                         "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)})
    return pd.DataFrame(rows)


def pca_weekend(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """PCA of the pure-weekend returns of the ten tokens, one row per date.

    The returns are standardised token by token, so the components describe
    correlations rather than the most volatile tokens. A token missing on a
    date (an excluded observation) is filled with the mean of the other tokens
    that date, so it adds nothing to the token-specific part. The PCA has no
    target and is fitted on all dates, as a description.
    """
    wide = panel.pivot_table(index="friday", columns="series", values="X_we")
    filled = wide.apply(lambda r: r.fillna(r.mean()), axis=1)
    mu, sd = filled.mean(), filled.std(ddof=0)
    Z = (filled - mu) / sd
    pca = PCA(random_state=SEED).fit(Z)
    load = pd.DataFrame({"token": wide.columns, "loading_pc1": pca.components_[0],
                         "loading_pc2": pca.components_[1]})
    if load["loading_pc1"].mean() < 0:            # sign convention: PC1 rises with the tokens
        load["loading_pc1"] *= -1
    v1 = load["loading_pc1"].to_numpy()
    score1 = Z.to_numpy() @ v1
    common_part = pd.DataFrame(np.outer(score1, v1) * sd.to_numpy() + mu.to_numpy(),
                               index=wide.index, columns=wide.columns)
    explained = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                              "explained_variance_%": np.round(100 * pca.explained_variance_ratio_, 1)})
    load = load.round(3)

    # What the first component follows, date by date.
    per_date = panel.groupby("friday")[["btc_we", "es_sun", "nq_sun"]].first().loc[wide.index]
    tests = [{"test": f"correlation of PC1 score with {c}", "value": round(float(np.corrcoef(score1, per_date[c])[0, 1]), 2)}
             for c in per_date.columns]
    tests.append({"test": "correlation of PC1 score with the mean token return",
                  "value": round(float(np.corrcoef(score1, wide.mean(axis=1))[0, 1]), 2)})
    # Does the part that PC1 leaves out agree with the share-specific gap?
    d = panel.copy()
    d["pc1_part"] = [common_part.at[f, t] for f, t in zip(d["friday"], d["series"])]
    d["outside_pc1"] = d["X_we"] - d["pc1_part"]
    d["gap_specific"] = d["gap"] - d.groupby("friday")["gap"].transform("mean")
    for label, xcol, ycol in (("part outside PC1 vs share-specific gap", "outside_pc1", "gap_specific"),
                              ("PC1 part vs gap", "pc1_part", "gap")):
        obs, p, null = common.permutation_by_date(d, xcol, ycol)
        tests.append({"test": f"sign agreement, {label} (%)", "value": round(100 * obs, 1),
                      "mean_under_h0_%": round(100 * float(null.mean()), 1), "p": round(p, 4)})
    return explained, load, pd.DataFrame(tests)


def by_size(panel: pd.DataFrame) -> pd.DataFrame:
    """Sign agreement of the token with the gap by fifth of the size of its move.

    Exploratory: five groups are looked at, so a single significant group is
    a description, not a test. Each group gets its own permutation p-value.
    """
    rows = []
    for col in ["X_we", "X_ext"]:
        d = panel[(panel[col] != 0) & panel[col].notna()].copy()
        d["fifth"] = pd.qcut(d[col].abs(), 5, labels=[1, 2, 3, 4, 5])
        for q, g in d.groupby("fifth", observed=True):
            obs, p, _ = common.permutation_by_date(g, col)
            rows.append({"window": col, "fifth_of_size": int(q), "n": len(g),
                         "median_abs_move_%": round(100 * float(g[col].abs().median()), 2),
                         "sign_agreement_%": round(100 * obs, 1), "p": round(p, 4)})
    return pd.DataFrame(rows)


def run(panel: pd.DataFrame, walk: bool) -> tuple[pd.DataFrame, list]:
    """Forecasts of every model, observation by observation, and the LASSO fits."""
    d = panel.dropna(subset=CANDIDATES + ["gap"]).copy()
    d["y"] = (d["gap"] > 0).astype(int)
    dates = sorted(d["friday"].unique())
    if walk:
        folds = [(dates[:i], [dates[i]]) for i in range(max(20, len(dates) // 2), len(dates))]
    else:
        cut = int(len(dates) * common.TRAIN_FRACTION)
        folds = [(dates[:cut], dates[cut:])]
    parts, lasso_fits = [], []
    for train_dates, test_dates in folds:
        tr = d[d["friday"].isin(train_dates)]
        te = d[d["friday"].isin(test_dates)]
        out = te[["friday", "y"]].copy()
        out["majority"] = int(tr["y"].mean() >= 0.5)
        out["majority_p"] = tr["y"].mean()          # the training share of rises
        for name, make in MODELS.items():
            model = make(tr).fit(tr[CANDIDATES], tr["y"])
            out[name] = model.predict(te[CANDIDATES])
            out[f"{name}_p"] = model.predict_proba(te[CANDIDATES])[:, 1]
            if name == "lasso":
                lasso_fits.append(model[-1])
        parts.append(out)
    return pd.concat(parts), lasso_fits


def main() -> None:
    path = f"{RESULTS}/panel.csv"
    if not os.path.exists(path):
        print(f"{path} not found. Run code/2_panel.py first.")
        return
    clean = common.clean_sample(pd.read_csv(path), verbose=False)
    print("=" * 74)
    print(f"4_methods: {len(clean)} observations, {clean['friday'].nunique()} weekends, "
          f"{len(CANDIDATES)} candidate variables")
    print("=" * 74)

    rows, selection, prob_rows = [], {}, []
    pairs = [(f"{m} - majority", m, "majority") for m in MODELS if m != "logistic"] + \
            [(f"{m} - logistic", m, "logistic") for m in MODELS if m != "logistic"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)     # scikit-learn 1.10 attribute change
        for name, walk in (("80/20 test part", False), ("walk-forward", True)):
            pred, lasso_fits = run(clean, walk)
            for m in ["majority"] + list(MODELS):
                rows.append({"evaluation": name, "comparison": f"{m} accuracy",
                             "points": round(100 * float((pred[m] == pred["y"]).mean()), 1),
                             "n_predictions": len(pred), "n_dates": pred["friday"].nunique()})
            for m in ["majority"] + list(MODELS):
                b, ll = scores(pred, m)
                prob_rows.append({"evaluation": name, "comparison": f"{m}, brier", "value": round(float(b.mean()), 4)})
                prob_rows.append({"evaluation": name, "comparison": f"{m}, log_loss", "value": round(float(ll.mean()), 4)})
            prob_rows += [{"evaluation": name, **r} for r in loss_bootstrap(pred, PROB_PAIRS).to_dict("records")]
            t = common.bootstrap_by_date(pred, pairs)
            rows += [{"evaluation": name, "comparison": r["difference"], **r.drop("difference").to_dict()}
                     for _, r in t.iterrows()]
            if walk:
                selection["share_of_windows_kept_by_lasso"] = np.mean(
                    [f.coef_[0] != 0 for f in lasso_fits], axis=0)
            else:
                selection["lasso_coefficient_80_20"] = lasso_fits[0].coef_[0]

    # Ridge coefficients on the 80/20 training part, for comparison with LASSO.
    d = clean.dropna(subset=CANDIDATES + ["gap"])
    dates = sorted(d["friday"].unique())
    tr = d[d["friday"] < dates[int(len(dates) * common.TRAIN_FRACTION)]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)     # scikit-learn 1.10 attribute change
        ridge = MODELS["ridge"](tr).fit(tr[CANDIDATES], (tr["gap"] > 0).astype(int))
    selection["ridge_coefficient_80_20"] = ridge[-1].coef_[0]

    table = pd.DataFrame(rows)[["evaluation", "comparison", "points", "ci95_low", "ci95_high",
                                "n_predictions", "n_dates"]]
    print("\nAccuracy (%) and differences in points, 95% intervals from a bootstrap over dates")
    print(table.to_string(index=False))
    table.to_csv(f"{RESULTS}/methods.csv", index=False)

    sel = pd.DataFrame({"variable": CANDIDATES,
                        **{k: np.round(v, 3) for k, v in selection.items()}})
    sel = sel.sort_values("share_of_windows_kept_by_lasso", ascending=False)
    print("\nLASSO selection (standardised coefficients)")
    print(sel.to_string(index=False))
    sel.to_csv(f"{RESULTS}/lasso_selection.csv", index=False)

    # Tree and AdaBoost fitted on the 80/20 training part: settings, rules, importances.
    y = (tr["gap"] > 0).astype(int)
    tree = MODELS["tree"](tr).fit(tr[CANDIDATES], y)
    boost = MODELS["adaboost"](tr).fit(tr[CANDIDATES], y)
    imp = pd.DataFrame({"variable": CANDIDATES,
                        "tree_importance": np.round(tree.best_estimator_.feature_importances_, 3),
                        "adaboost_importance": np.round(boost.best_estimator_.feature_importances_, 3)})
    imp = imp.sort_values("adaboost_importance", ascending=False)
    rules = (f"Fitted on the 80/20 training part ({len(tr)} observations).\n"
             f"Tree settings: {tree.best_params_}\n"
             f"AdaBoost settings: {boost.best_params_}\n\n"
             + export_text(tree.best_estimator_, feature_names=CANDIDATES, decimals=4))
    print("\nTree and AdaBoost (80/20 training part)")
    print(rules)
    print(imp.to_string(index=False))
    imp.to_csv(f"{RESULTS}/tree_adaboost.csv", index=False)
    with open(f"{RESULTS}/tree_rules.txt", "w", encoding="utf-8") as f:
        f.write(rules)

    size = by_size(clean)
    print("\nSign agreement by fifth of the size of the move (exploratory)")
    print(size.to_string(index=False))
    size.to_csv(f"{RESULTS}/by_size.csv", index=False)

    prob = pd.DataFrame(prob_rows)
    print("\nProbabilistic scores (lower is better) and differences, 95% intervals over dates")
    print(prob.to_string(index=False))
    prob.to_csv(f"{RESULTS}/probabilities.csv", index=False)

    explained, loadings, pca_tests = pca_weekend(clean)
    print("\nPCA of the pure-weekend token returns (one row per date)")
    print(explained.head(3).to_string(index=False))
    print(loadings.to_string(index=False))
    print(pca_tests.to_string(index=False))
    explained.to_csv(f"{RESULTS}/pca.csv", index=False)
    loadings.to_csv(f"{RESULTS}/pca_loadings.csv", index=False)
    pca_tests.to_csv(f"{RESULTS}/pca_tests.csv", index=False)

    print(f"\nWritten to {RESULTS}/: methods.csv, lasso_selection.csv, tree_adaboost.csv,"
          " tree_rules.txt, by_size.csv, probabilities.csv, pca.csv, pca_loadings.csv, pca_tests.csv")


if __name__ == "__main__":
    main()
