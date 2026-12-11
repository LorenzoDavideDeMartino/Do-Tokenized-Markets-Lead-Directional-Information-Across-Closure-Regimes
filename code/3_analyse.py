"""Stage 3: identification test and inference.

Reads resultats/panel.csv and reports, in order:

1. Identification. Nested logistic regressions of the sign of the reopening gap
   on X_ext alone, X_we alone, both, then both with controls. If X_we loses its
   predictive power once X_ext is included, the signal came from Friday's
   extended session rather than from the weekend.
2. Significance by permutation across dates. The ten tokens share the same
   weekends and move together, so the observations are not independent. Gaps
   are shuffled between dates as whole blocks, which preserves the
   cross-sectional dependence without modelling it.
3. Per-token sign agreement, with p-values corrected for multiple testing
   (maximum statistic over the ten tokens).
4. Magnitude: the share of the gap already contained in the token's move.
5. Walk-forward validation: train on past weekends, predict the next one.
6. Intervals: a bootstrap over dates of each model's edge over the majority
   class, and of the gain from adding X_we to X_ext (C - A) and the controls
   to both windows (D - C), for the 80/20 split and the walk-forward.
7. Rival explanation (clientele): is the information specific to each token,
   or only the common mood of the weekend? And does the gap reverse during the
   reopening day, as a move without information would?

The benchmark is always the majority class, learned on the training data only
and scored on exactly the observations the model predicts. Its share in the
training data is also reported, but it is not the benchmark: when the test
period has fewer rises than the training period, it overstates the benchmark.

Two measures are reported, and they answer different questions:
- sign agreement (sections 2 and 3): the token's sign is used as the forecast
  of the gap's sign, with no model and nothing estimated. Does the direction of
  the token carry information?
- model accuracy (sections 1 and 5): a logistic regression learned on past
  weekends, which also learns that gaps are positive slightly more often than
  not. Does a model fitted on the past beat the majority class?
The two differ whenever the token moves only slightly downwards.

The logistic regression is fitted by Newton's method (iteratively reweighted
least squares, Lecture 4) rather than through scikit-learn, so that every step
can be inspected and the code depends on numpy and pandas only.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import RESULTS, SEED, ZERO_GAP, MIN_SESSIONS_LISTED

os.makedirs(RESULTS, exist_ok=True)

N_PERM = 10000
TRAIN_FRACTION = 0.8      # the most recent 20% of weekends form the test set



# ====================================================================== models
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


def linear_r2(x: np.ndarray, y: np.ndarray) -> float:
    """R-squared of a simple least-squares regression of y on x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid ** 2).sum() / sst) if sst > 0 else np.nan


# ====================================================================== tools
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


def permutation_max_stat(panel: pd.DataFrame, xcol: str, ycol: str = "gap",
                         n_perm: int = N_PERM) -> pd.DataFrame:
    """Sign agreement per token, with a p-value corrected for multiple testing.

    Each token is compared with the permutation distribution of the maximum
    sign agreement across all tokens (Westfall and Young). The raw agreement is
    used rather than a studentised one because every token has 65 to 71
    weekends, so their sampling variances are almost equal.
    """
    d = panel[[xcol, ycol, "friday", "series"]].dropna()
    wide_x = d.pivot_table(index="friday", columns="series", values=xcol)
    wide_y = d.pivot_table(index="friday", columns="series", values=ycol)
    common = wide_x.index.intersection(wide_y.index)
    X, Y = wide_x.loc[common], wide_y.loc[common]
    tokens = list(X.columns)

    observed = np.array([sign_agreement(X[t].to_numpy(), Y[t].to_numpy())
                         for t in tokens])
    rng = np.random.default_rng(SEED)     # own generator: results do not depend on test order
    max_null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(len(common))
        Yp = Y.to_numpy()[perm]
        accs = [sign_agreement(X[t].to_numpy(), Yp[:, j]) for j, t in enumerate(tokens)]
        max_null[i] = np.nanmax(accs)

    return pd.DataFrame({
        "token": tokens,
        "sign_agreement_%": np.round(100 * observed, 1),
        "p_max": [round(permutation_p(max_null, o), 4) for o in observed],
    }).sort_values("sign_agreement_%", ascending=False)


def capture_aggregate(panel: pd.DataFrame, xcol: str) -> dict:
    """Share of the gap contained in the token's move.

    An aggregate ratio and a slope without intercept, rather than a median of
    per-weekend ratios, which explodes whenever a gap is close to zero.
    """
    d = panel[[xcol, "gap"]].dropna()
    if d.empty:
        return {}
    aggregate = float(np.abs(d[xcol]).sum() / np.abs(d["gap"]).sum())
    slope = float((d[xcol] * d["gap"]).sum() / (d[xcol] ** 2).sum())
    return {"aggregate_capture": round(aggregate, 3), "slope_no_intercept": round(slope, 3)}


def reliability_ratio(panel_bybit: pd.DataFrame, panel_kraken: pd.DataFrame | None) -> float:
    """Bound on the attenuation caused by measurement error in the token price.

    Instrumenting Bybit with Kraken would require independent measurement
    errors across the two venues. They share the issuer and the market makers,
    so that assumption is not credible, and only a bound is reported.
    """
    if panel_kraken is None or panel_kraken.empty:
        return np.nan
    m = panel_bybit.merge(panel_kraken, on=["friday", "underlying"],
                          suffixes=("_by", "_kr")).dropna(subset=["X_we_by", "X_we_kr"])
    if len(m) < 20:
        return np.nan
    return linear_r2(m["X_we_by"].to_numpy(), m["X_we_kr"].to_numpy())


# ====================================================================== tests
# The nested specifications, shared by the 80/20 split and the walk-forward.
SPECS = {
    "A. X_ext only (extended session)": ["X_ext"],
    "B. X_we only (pure weekend)": ["X_we"],
    "C. both": ["X_ext", "X_we"],
    "D. both + controls": ["X_ext", "X_we", "btc_we", "usdt_we"],
    # Robustness: once CME index futures trade again on Sunday evening, does the
    # token still add anything? Not part of the main identification (A to D).
    "E. D + Sunday evening (robustness)": ["X_ext", "X_we", "btc_we", "usdt_we",
                                           "X_sun", "es_sun", "nq_sun"],
    # Robustness: the share's own after-hours move. Does the token add anything
    # to the share's extended-session price (decision D4)?
    "F. stock_ext only (share after hours, robustness)": ["stock_ext"],
    "G. C + stock_ext (robustness)": ["X_ext", "X_we", "stock_ext"],
}


def nested_identification(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.dropna(subset=["X_we", "X_ext", "gap"]).copy()
    if len(d) < 50:
        return pd.DataFrame([{"note": "not enough observations with X_ext"}])
    d["y"] = (d["gap"] > 0).astype(int)

    dates = sorted(d["friday"].unique())
    cut = dates[int(len(dates) * TRAIN_FRACTION)]
    train, test = d[d["friday"] < cut], d[d["friday"] >= cut]
    majority = int(train["y"].mean() >= 0.5)                 # learned on training data

    rows = []
    for label, cols in SPECS.items():
        # A specification that cannot be estimated stays in the table, with the reason.
        empty = [c for c in cols if c not in d.columns or d[c].isna().all()]
        if empty:
            rows.append({"specification": label, "note": f"SKIPPED: empty column(s) {empty}"})
            continue
        tr = train.dropna(subset=cols)
        te = test.dropna(subset=cols)
        if len(tr) < 40 or len(te) < 10:
            coverage = {c: f"{int(d[c].notna().sum())}/{len(d)}" for c in cols}
            rows.append({"specification": label, "n_train": len(tr), "n_test": len(te),
                         "note": f"SKIPPED: too few complete rows (min 40/10). "
                                 f"Coverage: {coverage}"})
            continue
        model = Logistic().fit(tr[cols].to_numpy(), tr["y"].to_numpy())
        acc = model.score(te[cols].to_numpy(), te["y"].to_numpy())
        base = float((te["y"] == majority).mean())         # same test rows as the model
        rows.append({
            "specification": label,
            "n_train": len(tr), "n_test": len(te),
            "model_accuracy_test_%": round(100 * acc, 1),
            "majority_accuracy_test_%": round(100 * base, 1),
            "edge_pts": round(100 * (acc - base), 1),
            "train_majority_share_%": round(100 * max(tr["y"].mean(), 1 - tr["y"].mean()), 1),
            "coefficients": str(dict(zip(cols, np.round(model.coef_, 3).tolist()))),
            "note": "",
        })
    table = pd.DataFrame(rows)
    for c in ("n_train", "n_test"):
        if c in table.columns:
            table[c] = table[c].astype("Int64")
    return table


def walk_forward(panel: pd.DataFrame, cols: list[str]) -> dict:
    """Train on all past weekends, predict the next one, move forward."""
    d = panel.dropna(subset=cols + ["gap"]).copy()
    d["y"] = (d["gap"] > 0).astype(int)
    dates = sorted(d["friday"].unique())
    if len(dates) < 25:
        return {"note": "too few dates"}

    start = max(20, len(dates) // 2)
    preds, truth, naive, shares = [], [], [], []
    skipped = 0
    for i in range(start, len(dates)):
        tr = d[d["friday"].isin(dates[:i])]
        te = d[d["friday"] == dates[i]]
        if len(tr) < 40 or te.empty:
            skipped += 1
            continue
        model = Logistic().fit(tr[cols].to_numpy(), tr["y"].to_numpy())
        preds.extend(model.predict(te[cols].to_numpy()))
        truth.extend(te["y"].tolist())
        majority = int(tr["y"].mean() >= 0.5)
        naive.extend([majority] * len(te))
        shares.append(max(tr["y"].mean(), 1 - tr["y"].mean()))

    if not preds:
        return {"note": "walk-forward not possible"}
    acc = float(np.mean(np.array(preds) == np.array(truth)))
    base = float(np.mean(np.array(naive) == np.array(truth)))   # same weekends
    return {
        "n_predictions": len(preds),
        "model_accuracy_%": round(100 * acc, 1),
        "majority_accuracy_%": round(100 * base, 1),
        "edge_pts": round(100 * (acc - base), 1),
        "train_majority_share_%": round(100 * float(np.mean(shares)), 1),
        "dates_skipped": skipped,
    }


def predictions(panel: pd.DataFrame, walk: bool) -> pd.DataFrame:
    """One row per predicted observation: the outcome, the majority-class
    forecast and the forecast of each specification.

    walk=False reproduces the 80/20 split, walk=True the walk-forward. The
    models are the same as in nested_identification and walk_forward.
    """
    cols_all = sorted({c for cols in SPECS.values() for c in cols})
    d = panel.dropna(subset=cols_all + ["gap"]).copy()
    d["y"] = (d["gap"] > 0).astype(int)
    dates = sorted(d["friday"].unique())
    if walk:
        folds = [(dates[:i], [dates[i]]) for i in range(max(20, len(dates) // 2), len(dates))]
    else:
        cut = int(len(dates) * TRAIN_FRACTION)
        folds = [(dates[:cut], dates[cut:])]
    parts = []
    for train_dates, test_dates in folds:
        tr = d[d["friday"].isin(train_dates)]
        te = d[d["friday"].isin(test_dates)]
        out = te[["friday", "y"]].copy()
        out["majority"] = int(tr["y"].mean() >= 0.5)
        for label, cols in SPECS.items():
            model = Logistic().fit(tr[cols].to_numpy(), tr["y"].to_numpy())
            out[label[0]] = model.predict(te[cols].to_numpy())
        parts.append(out)
    return pd.concat(parts)


# The differences reported for the nested specifications.
PAIRS = [("A - majority", "A", "majority"), ("B - majority", "B", "majority"),
         ("C - majority", "C", "majority"), ("D - majority", "D", "majority"),
         ("C - A (X_we added to X_ext)", "C", "A"),
         ("D - C (controls added)", "D", "C"),
         ("E - majority", "E", "majority"),
         ("E - D (Sunday evening added)", "E", "D"),
         ("F - majority", "F", "majority"),
         ("G - F (token added to the share after hours)", "G", "F")]


def bootstrap_by_date(pred: pd.DataFrame, pairs: list = PAIRS, n_boot: int = N_PERM) -> pd.DataFrame:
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


def rival_tests(panel: pd.DataFrame) -> pd.DataFrame:
    """Tests of the clientele explanation (H5).

    1. Each weekend, the mean over the tokens is taken out of the token returns
       and of the gaps. The token-specific part of the token return is compared
       with the share-specific part of the gap, and the common part (the mean
       over the tokens) with the gap, both by permutation across dates. If the
       effect were only the common mood of the weekend, the specific part would
       carry nothing.
    2. Reversal: the share of reopening days on which the return from the open
       to the close goes against the gap, and the slope of that return on the
       gap without intercept. A move without information should reverse.
    """
    rows = []
    for col in ["X_we", "X_ext"]:
        d = panel.dropna(subset=[col, "gap"]).copy()
        d["specific"] = d[col] - d.groupby("friday")[col].transform("mean")
        d["gap_specific"] = d["gap"] - d.groupby("friday")["gap"].transform("mean")
        d["common"] = d.groupby("friday")[col].transform("mean")
        for part, xcol, ycol in (("token-specific part vs share-specific gap", "specific", "gap_specific"),
                                 ("common part (mean over tokens) vs gap", "common", "gap")):
            obs, p, null = permutation_by_date(d, xcol, ycol)
            rows.append({"test": f"{col}: {part}", "value_%": round(100 * obs, 1),
                         "mean_under_h0_%": round(100 * float(null.mean()), 1), "p": round(p, 4),
                         "n": int(d[[xcol, ycol]].notna().all(axis=1).sum())})
    d = panel.dropna(subset=["X_we", "gap", "intraday"])
    agree = np.sign(d["X_we"]) == np.sign(d["gap"])
    for label, sub in (("all reopening days", d), ("X_we and gap of the same sign", d[agree]),
                       ("X_we and gap of opposite signs", d[~agree])):
        rows.append({"test": f"reversal, {label}",
                     "value_%": round(100 * float((np.sign(sub["intraday"]) == -np.sign(sub["gap"])).mean()), 1),
                     "slope_intraday_on_gap": round(float((sub["gap"] * sub["intraday"]).sum()
                                                          / (sub["gap"] ** 2).sum()), 3),
                     "n": len(sub)})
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


def main() -> None:
    path = f"{RESULTS}/panel.csv"
    if not os.path.exists(path):
        print(f"{path} not found. Run code/2_panel.py first.")
        return
    panel = pd.read_csv(path)
    print("=" * 74)
    print(f"3_analyse: {len(panel)} observations, {panel['friday'].nunique()} weekends, "
          f"{panel['series'].nunique()} tokens, seed {SEED}")
    print("=" * 74)

    clean = clean_sample(panel)

    print("\n" + "-" * 74)
    print("1. IDENTIFICATION: does the signal come from the weekend or the extended session?")
    print("-" * 74)
    ident = nested_identification(clean)
    print(ident.to_string(index=False))
    ident.to_csv(f"{RESULTS}/identification.csv", index=False)
    print("\nIf the edge of B disappears in C, the predictive power came from Friday")
    print("evening rather than from the weekend.")

    print("\n" + "-" * 74)
    print("2. SIGNIFICANCE: permutation across dates")
    print("-" * 74)
    # X_late and X_pre come after the closure and are descriptive only: they show
    # how the information builds up until the open, they are not predictors.
    perm_rows = []
    for col in ["X_ext", "X_we", "X_sun", "X_total", "X_late", "X_pre"]:
        if col not in clean.columns or clean[col].isna().all():
            print(f"  {col:8s} SKIPPED: column missing or empty")
            continue
        obs, p, null = permutation_by_date(clean, col)
        print(f"  {col:8s} sign agreement {100*obs:.1f} %  |  mean under H0 {100*null.mean():.1f} %"
              f"  |  p = {p:.4f}")
        perm_rows.append({"window": col, "sign_agreement_%": round(100 * obs, 1),
                          "mean_under_h0_%": round(100 * float(null.mean()), 1), "p": round(p, 4)})
    pd.DataFrame(perm_rows).to_csv(f"{RESULTS}/permutation.csv", index=False)

    print("\n" + "-" * 74)
    print("3. PER TOKEN: p-values corrected for multiple testing (maximum statistic)")
    print("-" * 74)
    per_token = permutation_max_stat(clean, "X_we")
    print(per_token.to_string(index=False))
    per_token.to_csv(f"{RESULTS}/per_token.csv", index=False)

    print("\n" + "-" * 74)
    print("4. MAGNITUDE: share of the gap already in the token's move")
    print("-" * 74)
    for k, v in capture_aggregate(clean, "X_we").items():
        print(f"  {k:22s} {v}")
    print("  (the median of per-weekend capture ratios is not used: a median of ratios)")

    print("\n" + "-" * 74)
    print("5. WALK-FORWARD: train on the past, predict the next weekend")
    print("-" * 74)
    wf = []
    for label, cols in SPECS.items():
        res = walk_forward(clean, cols)
        print(f"  {label:34s} {res}")
        wf.append({"specification": label, **res})
    pd.DataFrame(wf).to_csv(f"{RESULTS}/walk_forward.csv", index=False)

    print("\n" + "-" * 74)
    print("6. INTERVALS: bootstrap over dates, 95%, accuracy differences in points")
    print("-" * 74)
    tables = []
    for name, walk in (("80/20 test part", False), ("walk-forward", True)):
        t = bootstrap_by_date(predictions(clean, walk))
        t.insert(0, "evaluation", name)
        tables.append(t)
        print(f"  {name}")
        for _, r in t.iterrows():
            print(f"    {r['difference']:46s} {r['points']:+5.1f}  [{r['ci95_low']:+5.1f} ; {r['ci95_high']:+5.1f}]")
    pd.concat(tables).to_csv(f"{RESULTS}/intervals.csv", index=False)

    print("\n" + "-" * 74)
    print("7. RIVAL EXPLANATION (clientele): token-specific information and reversal")
    print("-" * 74)
    rival = rival_tests(clean)
    print(rival.to_string(index=False))
    rival.to_csv(f"{RESULTS}/rival_tests.csv", index=False)

    print(f"\nWritten to {RESULTS}/: identification.csv, per_token.csv, walk_forward.csv, intervals.csv,"
          " permutation.csv, rival_tests.csv")
    print("\nNOTE: the test part of the 80/20 split is not a sealed holdout: the")
    print("specification was chosen with knowledge of all the weekends.")


if __name__ == "__main__":
    main()
