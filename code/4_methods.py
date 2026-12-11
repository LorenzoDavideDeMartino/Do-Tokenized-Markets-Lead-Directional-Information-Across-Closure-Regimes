"""Stage 4: methods taught in the course, under the protocol of stage 3.

Each method answers one question of the paper and is evaluated exactly like the
logistic regressions of 3_analyse.py: the same sample, the same 80/20 split by
date, the same walk-forward, the majority class scored on the same observations,
and 95% intervals from a bootstrap over dates.

Methods so far
    LASSO and ridge (Lecture 4): penalised logistic regressions on the eight
    candidate variables. Which variables survive, and does the penalty
    forecast better than the unpenalised logistic regression?

The penalty is chosen by 5-fold cross-validation on the training weekends only,
with folds made of whole dates, so that the ten tokens of a weekend are never
split between fitting and validation.

Reads resultats/panel.csv. Writes resultats/methods.csv and
resultats/lasso_selection.csv.
"""

from __future__ import annotations

import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import RESULTS, SEED

# 3_analyse.py starts with a digit, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "analyse", os.path.join(os.path.dirname(os.path.abspath(__file__)), "3_analyse.py"))
analyse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyse)

# Every variable of specification E, plus the share's own after-hours move.
CANDIDATES = ["X_ext", "X_we", "btc_we", "usdt_we", "X_sun", "es_sun", "nq_sun", "stock_ext"]
N_FOLDS = 5
C_GRID = np.logspace(-3, 2, 20)      # inverse penalty strengths tried by cross-validation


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


class Unpenalised:
    """The logistic regression of 3_analyse.py, wrapped like a scikit-learn model."""

    def fit(self, X, y):
        self.model = analyse.Logistic().fit(np.asarray(X, float), np.asarray(y))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, float))


MODELS = {
    "logistic": lambda train: Unpenalised(),
    "lasso": penalised(1.0),
    "ridge": penalised(0.0),
}


def run(panel: pd.DataFrame, walk: bool) -> tuple[pd.DataFrame, list]:
    """Forecasts of every model, observation by observation, and the LASSO fits."""
    d = panel.dropna(subset=CANDIDATES + ["gap"]).copy()
    d["y"] = (d["gap"] > 0).astype(int)
    dates = sorted(d["friday"].unique())
    if walk:
        folds = [(dates[:i], [dates[i]]) for i in range(max(20, len(dates) // 2), len(dates))]
    else:
        cut = int(len(dates) * analyse.TRAIN_FRACTION)
        folds = [(dates[:cut], dates[cut:])]
    parts, lasso_fits = [], []
    for train_dates, test_dates in folds:
        tr = d[d["friday"].isin(train_dates)]
        te = d[d["friday"].isin(test_dates)]
        out = te[["friday", "y"]].copy()
        out["majority"] = int(tr["y"].mean() >= 0.5)
        for name, make in MODELS.items():
            model = make(tr).fit(tr[CANDIDATES], tr["y"])
            out[name] = model.predict(te[CANDIDATES])
            if name == "lasso":
                lasso_fits.append(model[-1])
        parts.append(out)
    return pd.concat(parts), lasso_fits


def main() -> None:
    path = f"{RESULTS}/panel.csv"
    if not os.path.exists(path):
        print(f"{path} not found. Run code/2_panel.py first.")
        return
    clean = analyse.clean_sample(pd.read_csv(path), verbose=False)
    print("=" * 74)
    print(f"4_methods: {len(clean)} observations, {clean['friday'].nunique()} weekends, "
          f"{len(CANDIDATES)} candidate variables")
    print("=" * 74)

    rows, selection = [], {}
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
            t = analyse.bootstrap_by_date(pred, pairs)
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
    tr = d[d["friday"] < dates[int(len(dates) * analyse.TRAIN_FRACTION)]]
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
    print(f"\nWritten to {RESULTS}/: methods.csv, lasso_selection.csv")


if __name__ == "__main__":
    main()
