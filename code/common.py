"""Functions shared by stages 3 and 4 (Requirement 4.9).

The sample of every analysis (clean_sample), the logistic regression fitted by
Newton's method, the sign agreement and its permutation test across dates, and
the bootstrap over dates of accuracy differences. Stage 3 (3_analyse.py) and
stage 4 (4_methods.py) import them from here rather than copying them.

Drafted with Claude (Anthropic) at the author's request, then reviewed and run
by the author (see the appendix of the paper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SEED, ZERO_GAP, MIN_SESSIONS_LISTED

N_PERM = 10000            # permutations and bootstrap draws
TRAIN_FRACTION = 0.8      # the most recent 20% of weekends form the test set


class Standardiser:
    """Centre and scale, with parameters estimated on the training data only."""

    def fit(self, X: np.ndarray) -> "Standardiser":
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu_) / self.sd_


class Logistic:
    """Logistic regression fitted by Newton's method, with a small ridge penalty.

    Returns are of the order of 0.01. Without standardisation the penalty would
    shrink the coefficients to almost nothing, hence the standardiser.
    """

    def __init__(self, ridge: float = 1e-3, n_iter: int = 60, tol: float = 1e-8):
        self.ridge, self.n_iter, self.tol = ridge, n_iter, tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler_ = Standardiser().fit(X)
        Z = np.column_stack([np.ones(len(X)), self.scaler_.transform(X)])
        beta = np.zeros(Z.shape[1])
        penalty = self.ridge * np.eye(Z.shape[1])
        penalty[0, 0] = 0.0                       # the intercept is not penalised

        for _ in range(self.n_iter):
            eta = np.clip(Z @ beta, -30, 30)
            p = 1.0 / (1.0 + np.exp(-eta))
            W = np.clip(p * (1 - p), 1e-6, None)
            gradient = Z.T @ (y - p) - penalty @ beta
            hessian = Z.T @ (Z * W[:, None]) + penalty
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            beta = beta + step
            if np.max(np.abs(step)) < self.tol:
                break

        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        eta = np.clip(self.intercept_ + Z @ self.coef_, -30, 30)
        return 1.0 / (1.0 + np.exp(-eta))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == np.asarray(y)).mean())


def sign_agreement(x: np.ndarray, y: np.ndarray) -> float:
    """Share of cells where x and y have the same sign (no model is fitted).

    Missing cells (a token not observed on a date, NaN in the date x token
    table) and exact zeros are left out, so they are never counted as errors.
    """
    m = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    return float((np.sign(x[m]) == np.sign(y[m])).mean()) if m.sum() else np.nan


def permutation_p(null: np.ndarray, observed: float) -> float:
    """Permutation p-value, counting the observed value as one of the draws.

    (k + 1) / (n + 1) rather than k / n, so that the p-value is never exactly
    zero: with n draws, the smallest p-value that can be claimed is 1 / (n + 1).
    """
    return float(((null >= observed).sum() + 1) / (len(null) + 1))


def permutation_by_date(panel: pd.DataFrame, xcol: str, ycol: str = "gap",
                        n_perm: int = N_PERM) -> tuple[float, float, np.ndarray]:
    """Shuffle gaps across dates, as whole blocks over all tokens."""
    rng = np.random.default_rng(SEED)     # own generator: results do not depend on test order
    d = panel[[xcol, ycol, "friday", "series"]].dropna()
    wide_x = d.pivot_table(index="friday", columns="series", values=xcol)
    wide_y = d.pivot_table(index="friday", columns="series", values=ycol)
    common = wide_x.index.intersection(wide_y.index)
    X = wide_x.loc[common].to_numpy()
    Y = wide_y.loc[common].to_numpy()

    observed = sign_agreement(X.ravel(), Y.ravel())
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(len(common))
        null[i] = sign_agreement(X.ravel(), Y[perm].ravel())
    p = permutation_p(null, observed)
    return observed, p, null


def bootstrap_by_date(pred: pd.DataFrame, pairs: list, n_boot: int = N_PERM) -> pd.DataFrame:
    """95% intervals of accuracy differences, resampling whole dates.

    The ten tokens of a date move together, so dates rather than observations
    are drawn with replacement. The forecasts are kept fixed: the interval
    describes the uncertainty of the evaluation, not of the fitted model.
    `pairs` lists (label, column a, column b): the difference is a minus b,
    where each column of `pred` holds forecasts and `y` the outcome.
    """
    boot_rng = np.random.default_rng(SEED)
    fridays = pred["friday"].unique()
    g = pred.groupby("friday")
    n = g.size().loc[fridays].to_numpy()
    hits = {k: g.apply(lambda x, k=k: int((x[k] == x["y"]).sum())).loc[fridays].to_numpy()
            for k in sorted({c for _, a, b in pairs for c in (a, b)})}
    idx = boot_rng.integers(0, len(fridays), size=(n_boot, len(fridays)))
    rows = []
    for label, a, b in pairs:
        point = (hits[a].sum() - hits[b].sum()) / n.sum()
        draws = (hits[a][idx].sum(1) - hits[b][idx].sum(1)) / n[idx].sum(1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"difference": label, "points": round(100 * point, 1),
                     "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1),
                     "n_predictions": int(n.sum()), "n_dates": len(fridays)})
    return pd.DataFrame(rows)


def clean_sample(panel: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """The sample of every analysis, after the exclusions of the analysis plan."""
    say = print if verbose else (lambda *args, **kwargs: None)
    clean = panel[~panel["monday_event"].fillna(False)]
    say(f"\nExcluding reopening days with a corporate event: {len(clean)} observations")
    clean = clean[clean["gap"].abs() >= ZERO_GAP]
    say(f"Excluding zero gaps (|gap| < {ZERO_GAP:g}): {len(clean)} observations")
    clean = clean[~clean["half_day_friday"].fillna(False)]
    say(f"Excluding half-day Fridays (NYSE closed at 13:00): {len(clean)} observations")
    clean = clean[clean["sessions_since_listing"] >= MIN_SESSIONS_LISTED]
    say(f"Excluding the first {MIN_SESSIONS_LISTED} sessions after listing: {len(clean)} observations")
    return clean
