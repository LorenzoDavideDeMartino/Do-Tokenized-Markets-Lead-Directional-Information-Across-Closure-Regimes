# Stage 3: the tests of the paper.
#
# 1. Sign agreement of each window with the gap, with a permutation test that
#    shuffles whole weekends, and a Holm adjustment over the three main windows.
# 2. The same for each token alone, adjusted for testing ten tokens.
# 3. Nested logistic regressions (specifications A to I), evaluated out of
#    sample on an 80/20 split and in a walk-forward, against the majority class.
# 4. 95% intervals of the accuracy differences, from a bootstrap over dates.
# 5. Rival explanations: the common mood of the weekend, and a reversal of the
#    gap during the reopening day.
# 6. The three checks asked by the teaching assistant when she approved the
#    proposal: token fixed effects in the logistic regressions, weekends with
#    stale prices or thin trading, and the three ETF tokens of Kraken.
#
# Reads resultats/panel.csv. Writes permutation.csv, per_token.csv,
# identification.csv, walk_forward.csv, intervals.csv, rival_tests.csv,
# fixed_effects.csv, liquidity_checks.csv and etf_checks.csv in resultats/. Written with the help of Claude (Anthropic), at the author's
# request, then reviewed and run by the author.

import numpy as np
import pandas as pd

from config import RESULTS, SEED, N_DRAWS
from common import (load_clean_sample, make_logistic, train_test_splits, majority_class,
                    sign_agreement, p_value, permutation_test_by_date,
                    bootstrap_accuracy_differences)

# The windows and benchmarks of the permutation test, and their role.
# Only the three main windows are adjusted for multiple testing.
PERMUTATION_ROLES = {
    "X_ext": "main", "X_we": "main", "X_total": "main",
    "X_sun": "robustness",
    "X_late": "descriptive", "X_pre": "descriptive",     # after the closure: they only show how information builds up
    "btc_we": "public information", "es_sun": "public information",
    "nq_sun": "public information", "stock_ext": "public information",
}

# The nested specifications: the predictors of each logistic regression.
# A to D answer the question of the paper. E to I are robustness checks.
# H and I were added after the other results had been read.
SPECIFICATIONS = {
    "A. X_ext only (extended session)": ["X_ext"],
    "B. X_we only (pure weekend)": ["X_we"],
    "C. both": ["X_ext", "X_we"],
    "D. both + controls": ["X_ext", "X_we", "btc_we", "usdt_we"],
    "E. D + Sunday evening (robustness)": ["X_ext", "X_we", "btc_we", "usdt_we", "X_sun", "es_sun", "nq_sun"],
    "F. stock_ext only (share after hours, robustness)": ["stock_ext"],
    "G. C + stock_ext (robustness)": ["X_ext", "X_we", "stock_ext"],
    "H. public information (robustness)": ["btc_we", "usdt_we", "es_sun", "nq_sun", "stock_ext"],
    "I. H + tokens (robustness)": ["btc_we", "usdt_we", "es_sun", "nq_sun", "stock_ext", "X_ext", "X_we", "X_sun"],
}

PREDICTORS_OF = {name[0]: predictors for name, predictors in SPECIFICATIONS.items()}

# The accuracy differences that get a bootstrap interval: (label, model a, model b).
COMPARISONS = [
    ("A - majority", "A", "majority"), ("B - majority", "B", "majority"),
    ("C - majority", "C", "majority"), ("D - majority", "D", "majority"),
    ("C - A (X_we added to X_ext)", "C", "A"),
    ("D - C (controls added)", "D", "C"),
    ("E - majority", "E", "majority"),
    ("E - D (Sunday evening added)", "E", "D"),
    ("F - majority", "F", "majority"),
    ("G - majority", "G", "majority"),
    ("G - F (token added to the share after hours)", "G", "F"),
    ("H - majority", "H", "majority"),
    ("I - majority", "I", "majority"),
    ("I - H (tokens added to public information)", "I", "H"),
]


def holm(p_values):
    # Holm's adjustment for testing several windows at once: the smallest of m
    # p-values is multiplied by m, the next one by m - 1, and so on, and an
    # adjusted p-value is never smaller than the one before it.
    order = p_values.sort_values().index
    m = len(p_values)
    adjusted = pd.Series([min(1.0, (m - k) * p_values[i]) for k, i in enumerate(order)], index=order)
    return adjusted.cummax().reindex(p_values.index)


def permutation_table(sample):
    rows = []
    for window, role in PERMUTATION_ROLES.items():
        observed, mean_under_null, p = permutation_test_by_date(sample, window)
        rows.append({"window": window, "role": role, "sign_agreement_%": round(100 * observed, 1),
                     "mean_under_h0_%": round(100 * mean_under_null, 1), "p": round(p, 4)})
    table = pd.DataFrame(rows)
    main = table["role"] == "main"
    table.loc[main, "p_holm_main"] = holm(table.loc[main, "p"]).round(4)
    return table


def per_token_table(sample):
    # Sign agreement of X_we with the gap for each token. Testing ten tokens, the
    # best one would look good by luck, so each token is compared with the best
    # agreement among the ten tokens in each shuffle (the maximum statistic).
    rng = np.random.default_rng(SEED)
    data = sample[["X_we", "gap", "friday", "token"]].dropna()
    x_table = data.pivot_table(index="friday", columns="token", values="X_we")
    y_table = data.pivot_table(index="friday", columns="token", values="gap")
    tokens = list(x_table.columns)

    observed = np.array([sign_agreement(x_table[t].to_numpy(), y_table[t].to_numpy()) for t in tokens])
    best_of_ten = np.empty(N_DRAWS)
    for i in range(N_DRAWS):
        shuffled = y_table.to_numpy()[rng.permutation(len(y_table))]
        best_of_ten[i] = np.nanmax([sign_agreement(x_table[t].to_numpy(), shuffled[:, j])
                                    for j, t in enumerate(tokens)])
    table = pd.DataFrame({"token": tokens, "sign_agreement_%": np.round(100 * observed, 1),
                          "p_max": [round(p_value(best_of_ten, o), 4) for o in observed]})
    return table.sort_values("sign_agreement_%", ascending=False)


def forecasts(sample, evaluation):
    # One row per predicted token-weekend: its date, the outcome y, the
    # majority-class forecast and the forecast of each specification (A to I).
    # Also returns the models fitted on the 80/20 training part, for their coefficients.
    parts, fitted = [], {}
    for train_dates, test_dates in train_test_splits(sample["friday"].unique(), evaluation):
        train = sample[sample["friday"].isin(train_dates)]
        test = sample[sample["friday"].isin(test_dates)]
        out = test[["friday", "y"]].copy()
        out["majority"] = majority_class(train)
        for name, predictors in SPECIFICATIONS.items():
            model = make_logistic().fit(train[predictors], train["y"])
            out[name[0]] = model.predict(test[predictors])
            fitted[name] = model
        parts.append(out)
    return pd.concat(parts), fitted, len(train)


def accuracy(forecast_table, model):
    return float((forecast_table[model] == forecast_table["y"]).mean())


def identification_table(test_forecasts, fitted, n_train):
    # 80/20 split: accuracy of each specification and of the majority class on the
    # same 135 test rows, and the standardised coefficients of the fitted model.
    rows = []
    for name, predictors in SPECIFICATIONS.items():
        model_acc, majority_acc = accuracy(test_forecasts, name[0]), accuracy(test_forecasts, "majority")
        coefficients = fitted[name][-1].coef_[0]
        rows.append({"specification": name, "n_train": n_train, "n_test": len(test_forecasts),
                     "model_accuracy_test_%": round(100 * model_acc, 1),
                     "majority_accuracy_test_%": round(100 * majority_acc, 1),
                     "edge_pts": round(100 * (model_acc - majority_acc), 1),
                     "coefficients": str(dict(zip(predictors, np.round(coefficients, 3).tolist())))})
    return pd.DataFrame(rows)


def walk_forward_table(walk_forecasts):
    rows = []
    for name in SPECIFICATIONS:
        model_acc, majority_acc = accuracy(walk_forecasts, name[0]), accuracy(walk_forecasts, "majority")
        rows.append({"specification": name, "n_predictions": len(walk_forecasts),
                     "model_accuracy_%": round(100 * model_acc, 1),
                     "majority_accuracy_%": round(100 * majority_acc, 1),
                     "edge_pts": round(100 * (model_acc - majority_acc), 1)})
    return pd.DataFrame(rows)


def rival_tests(sample):
    rows = []
    # Common mood of the weekend: each weekend, subtract the mean over the tokens
    # from the token returns and from the gaps. If the tokens only carried the
    # common mood, the token-specific part would not agree with the
    # share-specific part of the gap.
    for window in ["X_we", "X_ext"]:
        data = sample.copy()
        data["common"] = data.groupby("friday")[window].transform("mean")
        data["specific"] = data[window] - data["common"]
        data["gap_specific"] = data["gap"] - data.groupby("friday")["gap"].transform("mean")
        for label, x_col, y_col in (("token-specific part vs share-specific gap", "specific", "gap_specific"),
                                    ("common part (mean over tokens) vs gap", "common", "gap")):
            observed, mean_under_null, p = permutation_test_by_date(data, x_col, y_col)
            rows.append({"test": f"{window}: {label}", "value_%": round(100 * observed, 1),
                         "mean_under_h0_%": round(100 * mean_under_null, 1), "p": round(p, 4),
                         "n": len(data)})

    # Reversal: a move without information should be undone during the day, so the
    # open-to-close return would often go against the gap.
    same_sign = np.sign(sample["X_we"]) == np.sign(sample["gap"])
    for label, rows_used in (("all reopening days", sample), ("X_we and gap of the same sign", sample[same_sign]),
                             ("X_we and gap of opposite signs", sample[~same_sign])):
        against = np.sign(rows_used["open_to_close"]) == -np.sign(rows_used["gap"])
        slope = (rows_used["gap"] * rows_used["open_to_close"]).sum() / (rows_used["gap"] ** 2).sum()
        rows.append({"test": f"reversal, {label}", "value_%": round(100 * float(against.mean()), 1),
                     "n": len(rows_used), "slope_intraday_on_gap": round(float(slope), 3)})
    return pd.DataFrame(rows)


def fixed_effect_table(sample, sample_label):
    # The logistic regressions B, C, H and I again, each with and without one
    # dummy per token (token fixed effects: every token gets its own baseline
    # chance of a rise). Same splits, benchmark and bootstrap as above.
    dummies = pd.get_dummies(sample["token"], prefix="token", drop_first=True).astype(float)
    data = sample.join(dummies)
    models = {}
    for letter in ("B", "C", "H", "I"):
        models[letter] = PREDICTORS_OF[letter]
        models[f"{letter} + token effects"] = PREDICTORS_OF[letter] + list(dummies.columns)
    comparisons = [("I - H", "I", "H"),
                   ("I + token effects - H + token effects", "I + token effects", "H + token effects")]

    rows = []
    for evaluation in ("80/20 test part", "walk-forward"):
        parts = []
        for train_dates, test_dates in train_test_splits(data["friday"].unique(), evaluation):
            train = data[data["friday"].isin(train_dates)]
            test = data[data["friday"].isin(test_dates)]
            out = test[["friday", "y"]].copy()
            out["majority"] = majority_class(train)
            for label, predictors in models.items():
                out[label] = make_logistic().fit(train[predictors], train["y"]).predict(test[predictors])
            parts.append(out)
        table = pd.concat(parts)
        for model in ["majority"] + list(models):
            rows.append({"sample": sample_label, "evaluation": evaluation, "comparison": f"{model} accuracy",
                         "points": round(100 * accuracy(table, model), 1),
                         "n_predictions": len(table), "n_dates": table["friday"].nunique()})
        differences = bootstrap_accuracy_differences(table, comparisons)
        rows += [{"sample": sample_label, "evaluation": evaluation, "comparison": r.pop("difference"), **r}
                 for r in differences.to_dict("records")]
    return pd.DataFrame(rows)[["sample", "evaluation", "comparison", "points", "ci95_low", "ci95_high",
                               "n_predictions", "n_dates"]]


def agreement_row(label, rows_used):
    # Sign agreement of X_we with the gap on a part of the sample, with its
    # permutation test, and how liquid the token was on those weekends.
    observed, mean_under_null, p = permutation_test_by_date(rows_used, "X_we")
    return {"sample": label, "n": len(rows_used), "n_weekends": rows_used["friday"].nunique(),
            "median_active_hours_we": float(rows_used["active_hours_we"].median()),
            "sign_agreement_%": round(100 * observed, 1), "mean_under_h0_%": round(100 * mean_under_null, 1),
            "p": round(p, 4)}


def liquidity_table(sample):
    # Thin trading leaves stale prices, and a stale price can look like
    # predictability. We keep only the weekends whose two prices (Friday 20:00
    # and Sunday 18:00) come from trades in the last hour, then rank the
    # weekends of each token by the value traded and look at each third.
    traded_rank = sample.groupby("token")["turnover_we"].rank(pct=True)     # from 0 to 1 within each token
    fresh = (sample["price_age_fri20"] == 0) & (sample["price_age_sun18"] == 0)
    parts = {
        "all rows": sample,
        "both prices from a trade in the last hour": sample[fresh],
        "without the 20% least traded weekends of each token": sample[traded_rank > 0.2],
        "least traded third of each token": sample[traded_rank <= 1 / 3],
        "middle third": sample[(traded_rank > 1 / 3) & (traded_rank <= 2 / 3)],
        "most traded third of each token": sample[traded_rank > 2 / 3],
    }
    return pd.DataFrame([agreement_row(label, rows_used) for label, rows_used in parts.items()])


def etf_table(sample_with_etfs):
    # The three ETF tokens of Kraken: all thirteen assets together, the three
    # ETF tokens together, and each one alone.
    etfs = sample_with_etfs[sample_with_etfs["venue"] == "Kraken"]
    parts = {"10 tokens and 3 ETF tokens together": sample_with_etfs, "3 ETF tokens together": etfs}
    parts.update({token: etfs[etfs["token"] == token] for token in etfs["token"].unique()})
    return pd.DataFrame([agreement_row(label, rows_used) for label, rows_used in parts.items()])


def main():
    sample = load_clean_sample()
    print(f"{len(sample)} token-weekends on {sample['friday'].nunique()} weekends\n")

    print("1. Sign agreement with the gap, permutation over weekends")
    permutation = permutation_table(sample)
    print(permutation.to_string(index=False))
    permutation.to_csv(f"{RESULTS}/permutation.csv", index=False)

    print("\n2. Each token alone (p-values adjusted for ten tokens)")
    per_token = per_token_table(sample)
    print(per_token.to_string(index=False))
    per_token.to_csv(f"{RESULTS}/per_token.csv", index=False)

    print("\n3. Logistic regressions, 80/20 split and walk-forward")
    test_forecasts, fitted, n_train = forecasts(sample, "80/20 test part")
    walk_forecasts, _, _ = forecasts(sample, "walk-forward")
    identification = identification_table(test_forecasts, fitted, n_train)
    walk_forward = walk_forward_table(walk_forecasts)
    print(identification.to_string(index=False))
    print(walk_forward.to_string(index=False))
    identification.to_csv(f"{RESULTS}/identification.csv", index=False)
    walk_forward.to_csv(f"{RESULTS}/walk_forward.csv", index=False)

    print("\n4. Accuracy differences in points, 95% intervals from a bootstrap over dates")
    intervals = []
    for evaluation, table in (("80/20 test part", test_forecasts), ("walk-forward", walk_forecasts)):
        result = bootstrap_accuracy_differences(table, COMPARISONS)
        result.insert(0, "evaluation", evaluation)
        intervals.append(result)
    intervals = pd.concat(intervals)
    print(intervals.to_string(index=False))
    intervals.to_csv(f"{RESULTS}/intervals.csv", index=False)

    print("\n5. Rival explanations")
    rival = rival_tests(sample)
    print(rival.to_string(index=False))
    rival.to_csv(f"{RESULTS}/rival_tests.csv", index=False)

    print("\n6. Checks asked by the teaching assistant")
    sample_with_etfs = load_clean_sample(with_etf_tokens=True)
    fixed_effects = pd.concat([fixed_effect_table(sample, "10 tokens"),
                               fixed_effect_table(sample_with_etfs, "10 tokens and 3 ETF tokens")])
    liquidity = liquidity_table(sample)
    etf = etf_table(sample_with_etfs)
    for table, file_name in ((fixed_effects, "fixed_effects"), (liquidity, "liquidity_checks"), (etf, "etf_checks")):
        print(table.to_string(index=False))
        table.to_csv(f"{RESULTS}/{file_name}.csv", index=False)


if __name__ == "__main__":
    main()
