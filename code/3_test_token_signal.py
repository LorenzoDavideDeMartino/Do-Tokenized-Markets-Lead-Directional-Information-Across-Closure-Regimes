# Stage 3: does the return of the token predict the sign of the reopening gap?
#
#   Step 1. How often each window has the same sign as the gap, with a permutation test over whole weekends.
#   Step 2. The same for each token alone.
#   Step 3. Nested logistic regressions (specifications A to I), evaluated out of sample.
#   Step 4. 95% intervals of the accuracy differences.
#   Step 5. Two rival explanations: the common mood of the weekend, and a gap that reverses during the day.
#   Step 6. Three checks asked by the teaching assistant: token fixed effects, liquidity, and the ETF tokens.
#   Step 7. Checks added after an independent review: the gain of the tokens with other data choices, and the two halves of the sample.
#
# Reads results/panel.csv and writes twelve tables in results/ (the name of each file is in main(), at the end).

import numpy as np
import pandas as pd

from settings import RESULTS_FOLDER, RANDOM_SEED, NUMBER_OF_DRAWS
from shared_functions import (load_clean_sample, make_logistic_regression, majority_class, train_test_splits, split_rows, accuracy,
                              sign_agreement, permutation_p_value, one_row_per_weekend, permutation_test_by_weekend,
                              bootstrap_accuracy_differences, weekend_with_the_largest_gaps)

# The windows and benchmarks of step 1, with their role. Only the three main windows are adjusted for multiple testing.
ROLE_OF_WINDOW = {
    "token_return_extended_session": "main",
    "token_return_weekend": "main",
    "token_return_friday_to_sunday": "main",
    "token_return_sunday_evening": "robustness",
    "token_return_sunday_night": "descriptive",
    "token_return_premarket": "descriptive",
    "bitcoin_return_weekend": "public information",
    "sp500_futures_return_sunday": "public information",
    "nasdaq_futures_return_sunday": "public information",
    "share_return_after_hours": "public information",
}

# The predictors of each logistic regression. The letters are those of the paper.
# A to D answer the question of the paper, E to I are robustness checks. H and I were added after the other results had been read.
WEEKEND_CONTROLS = ["bitcoin_return_weekend", "usdt_return_weekend"]
SUNDAY_FUTURES = ["sp500_futures_return_sunday", "nasdaq_futures_return_sunday"]
SPECIFICATIONS = {
    "A": ["token_return_extended_session"],
    "B": ["token_return_weekend"],
    "C": ["token_return_extended_session", "token_return_weekend"],
    "D": ["token_return_extended_session", "token_return_weekend"] + WEEKEND_CONTROLS,
    "E": ["token_return_extended_session", "token_return_weekend"] + WEEKEND_CONTROLS + ["token_return_sunday_evening"] + SUNDAY_FUTURES,
    "F": ["share_return_after_hours"],
    "G": ["token_return_extended_session", "token_return_weekend", "share_return_after_hours"],
    "H": WEEKEND_CONTROLS + SUNDAY_FUTURES + ["share_return_after_hours"],
    "I": WEEKEND_CONTROLS + SUNDAY_FUTURES + ["share_return_after_hours", "token_return_extended_session", "token_return_weekend",
                                              "token_return_sunday_evening"],
}
DESCRIPTION_OF_SPECIFICATION = {
    "A": "extended session only",
    "B": "pure weekend only",
    "C": "extended session and weekend",
    "D": "C + Bitcoin and USDT",
    "E": "D + Sunday evening (token and futures)",
    "F": "share after hours only",
    "G": "C + share after hours",
    "H": "public information only",
    "I": "H + the three token windows",
}

# The accuracy differences that get an interval: (label, model, reference model).
COMPARISONS = [
    ("A - majority", "A", "majority"), ("B - majority", "B", "majority"), ("C - majority", "C", "majority"), ("D - majority", "D", "majority"),
    ("C - A (weekend added to extended session)", "C", "A"),
    ("D - C (controls added)", "D", "C"),
    ("E - majority", "E", "majority"),
    ("E - D (Sunday evening added)", "E", "D"),
    ("F - majority", "F", "majority"), ("G - majority", "G", "majority"),
    ("G - F (token added to the share after hours)", "G", "F"),
    ("H - majority", "H", "majority"), ("I - majority", "I", "majority"),
    ("I - H (tokens added to public information)", "I", "H"),
]


def holm_adjustment(p_values):
    # Testing three windows gives three chances to be lucky. Holm multiplies the smallest p-value by 3, the next one by 2 and the last one by 1.
    # An adjusted p-value is never smaller than the one before it.      # <- AI (Claude): added after an independent review of the first results
    sorted_p_values = p_values.sort_values()
    multipliers = np.arange(len(sorted_p_values), 0, -1)
    adjusted = (sorted_p_values * multipliers).clip(upper=1.0).cummax()
    return adjusted.reindex(p_values.index)


def test_each_window(sample):
    table = []
    for window, role in ROLE_OF_WINDOW.items():
        test = permutation_test_by_weekend(sample, window)
        table.append({"window": window, "role": role, "sign_agreement_%": round(100 * test["observed"], 1),
                      "expected_by_chance_%": round(100 * test["expected_by_chance"], 1), "p_value": round(test["p_value"], 4)})
    table = pd.DataFrame(table)
    is_main = table["role"] == "main"
    table.loc[is_main, "p_value_holm"] = holm_adjustment(table.loc[is_main, "p_value"]).round(4)
    return table


def test_each_token(sample):
    # With ten tokens, the best one looks good by luck alone. In each shuffle we therefore keep the best agreement among the ten tokens,
    # and we compare every token with this "best of ten".       # <- AI (Claude): maximum statistic, the usual correction for this case
    random_generator = np.random.default_rng(RANDOM_SEED)
    signal = one_row_per_weekend(sample, "token_return_weekend")
    gaps = one_row_per_weekend(sample, "reopening_gap")
    tokens = list(signal.columns)
    signal, gaps = signal.to_numpy(), gaps.to_numpy()

    def agreement_of_each_token(some_gaps):
        return np.array([sign_agreement(signal[:, column], some_gaps[:, column]) for column in range(len(tokens))])

    observed = agreement_of_each_token(gaps)
    best_of_ten = np.empty(NUMBER_OF_DRAWS)
    for draw in range(NUMBER_OF_DRAWS):
        best_of_ten[draw] = np.nanmax(agreement_of_each_token(gaps[random_generator.permutation(len(gaps))]))

    table = pd.DataFrame({"token": tokens, "sign_agreement_%": np.round(100 * observed, 1),
                          "p_value_best_of_ten": [round(permutation_p_value(best_of_ten, value), 4) for value in observed]})
    return table.sort_values("sign_agreement_%", ascending=False)


def forecast_out_of_sample(sample, predictors_of_model, evaluation):
    # Fits each logistic regression on the training weekends and predicts the test weekends.
    # Returns one row per predicted token and weekend, and the models of the last split.
    forecasts, fitted_models = [], {}
    for training_weekends, test_weekends in train_test_splits(sample["friday"].unique(), evaluation):
        training_rows, test_rows = split_rows(sample, training_weekends, test_weekends)
        block = test_rows[["friday", "gap_is_positive"]].copy()
        block["majority"] = majority_class(training_rows)
        for name, predictors in predictors_of_model.items():
            model = make_logistic_regression().fit(training_rows[predictors], training_rows["gap_is_positive"])
            block[name] = model.predict(test_rows[predictors])
            fitted_models[name] = model
        forecasts.append(block)
    return pd.concat(forecasts), fitted_models


def accuracy_of_each_specification(forecasts):
    table = []
    for letter, description in DESCRIPTION_OF_SPECIFICATION.items():
        model_accuracy, majority_accuracy = accuracy(forecasts, letter), accuracy(forecasts, "majority")
        table.append({"specification": letter, "description": description, "predictions": len(forecasts),
                      "accuracy_%": round(100 * model_accuracy, 1), "majority_accuracy_%": round(100 * majority_accuracy, 1),
                      "edge_points": round(100 * (model_accuracy - majority_accuracy), 1)})
    return pd.DataFrame(table)


def add_coefficients(table, fitted_models):
    # The coefficients of the standardised predictors, so that their sizes can be compared.
    coefficients = {letter: np.round(fitted_models[letter][-1].coef_[0], 3).tolist() for letter in SPECIFICATIONS}
    table["coefficients"] = [str(dict(zip(SPECIFICATIONS[letter], coefficients[letter]))) for letter in table["specification"]]
    return table


def test_rival_explanations(sample):
    table = []

    # The common mood of the weekend: we subtract the mean over the ten tokens, from the token returns and from the gaps.
    # If the tokens only carried the common mood, what is left of the token would not agree with what is left of the gap.
    for window in ["token_return_weekend", "token_return_extended_session"]:
        data = sample.copy()
        data["common_part"] = data.groupby("friday")[window].transform("mean")
        data["token_specific_part"] = data[window] - data["common_part"]
        data["share_specific_gap"] = data["reopening_gap"] - data.groupby("friday")["reopening_gap"].transform("mean")
        for label, signal, outcome in (("token-specific part and share-specific gap", "token_specific_part", "share_specific_gap"),
                                       ("common part and gap", "common_part", "reopening_gap")):
            test = permutation_test_by_weekend(data, signal, outcome)
            table.append({"test": f"{window}: {label}", "value_%": round(100 * test["observed"], 1),
                          "expected_by_chance_%": round(100 * test["expected_by_chance"], 1),
                          "p_value": round(test["p_value"], 4), "rows": len(data)})

    # A move without information should be undone during the day: the share would then often go back against its gap.
    same_sign = np.sign(sample["token_return_weekend"]) == np.sign(sample["reopening_gap"])
    for label, rows in (("all reopening days", sample), ("weekend return and gap of the same sign", sample[same_sign]),
                        ("weekend return and gap of opposite signs", sample[~same_sign])):
        goes_against_gap = np.sign(rows["reopening_day_return"]) == -np.sign(rows["reopening_gap"])
        slope = (rows["reopening_gap"] * rows["reopening_day_return"]).sum() / (rows["reopening_gap"] ** 2).sum()
        table.append({"test": f"day against the gap, {label}", "value_%": round(100 * float(goes_against_gap.mean()), 1),
                      "rows": len(rows), "slope_of_day_on_gap": round(float(slope), 3)})
    return pd.DataFrame(table)


def check_token_fixed_effects(sample, sample_name):
    # <- TA: "asset fixed effects". Each token gets its own 0/1 column, so it has its own baseline chance of a rise.
    token_columns = pd.get_dummies(sample["token"], prefix="token", drop_first=True).astype(float)
    data = sample.join(token_columns)
    predictors_of_model = {}
    for letter in ("B", "C", "H", "I"):
        predictors_of_model[letter] = SPECIFICATIONS[letter]
        predictors_of_model[f"{letter} + token effects"] = SPECIFICATIONS[letter] + list(token_columns.columns)
    comparisons = [("I - H", "I", "H"), ("I + token effects - H + token effects", "I + token effects", "H + token effects")]

    tables = []
    for evaluation in ("80/20 test part", "walk-forward"):
        forecasts, _ = forecast_out_of_sample(data, predictors_of_model, evaluation)
        accuracies = pd.DataFrame([{"comparison": f"{model} accuracy", "points": round(100 * accuracy(forecasts, model), 1),
                                    "predictions": len(forecasts), "weekends": forecasts["friday"].nunique()}
                                   for model in ["majority"] + list(predictors_of_model)])
        both = pd.concat([accuracies, bootstrap_accuracy_differences(forecasts, comparisons)])
        both.insert(0, "sample", sample_name)
        both.insert(1, "evaluation", evaluation)
        tables.append(both)
    return pd.concat(tables)[["sample", "evaluation", "comparison", "points", "interval_low", "interval_high", "predictions", "weekends"]]


def weekend_agreement_on(rows, label):
    test = permutation_test_by_weekend(rows, "token_return_weekend")
    return {"sample": label, "rows": len(rows), "weekends": rows["friday"].nunique(),
            "median_hours_with_trades": float(rows["weekend_hours_with_trades"].median()),
            "sign_agreement_%": round(100 * test["observed"], 1), "expected_by_chance_%": round(100 * test["expected_by_chance"], 1),
            "p_value": round(test["p_value"], 4)}


def check_liquidity(sample):
    # <- TA: "volumes and bid-ask spreads". Bybit gives no past bid-ask quotes, so we use the age of the prices and the value traded.
    # A price that is hours old can look like predictability, so the first check only keeps weekends whose two prices are fresh.
    both_prices_are_fresh = (sample["price_age_friday_20h"] == 0) & (sample["price_age_sunday_18h"] == 0)
    rank_within_token = sample.groupby("token")["weekend_value_traded"].rank(pct=True)      # from 0 (least traded) to 1 (most traded)
    return pd.DataFrame([
        weekend_agreement_on(sample, "all rows"),
        weekend_agreement_on(sample[both_prices_are_fresh], "both prices from a trade in the last hour"),
        weekend_agreement_on(sample[rank_within_token > 0.2], "without the 20% least traded weekends of each token"),
        weekend_agreement_on(sample[rank_within_token <= 1 / 3], "least traded third of each token"),
        weekend_agreement_on(sample[(rank_within_token > 1 / 3) & (rank_within_token <= 2 / 3)], "middle third"),
        weekend_agreement_on(sample[rank_within_token > 2 / 3], "most traded third of each token"),
    ])


def check_etf_tokens(sample_with_etfs):
    # <- TA: the three ETF tokens of the approved proposal, together with the ten tokens and alone.
    etf_rows = sample_with_etfs[sample_with_etfs["venue"] == "Kraken"]
    table = [weekend_agreement_on(sample_with_etfs, "10 tokens and 3 ETF tokens together"), weekend_agreement_on(etf_rows, "3 ETF tokens together")]
    for token in etf_rows["token"].unique():
        table.append(weekend_agreement_on(etf_rows[etf_rows["token"] == token], token))
    return pd.DataFrame(table)


def check_gain_of_the_tokens(sample):
    # How solid is the gain of the tokens over public information (I - H)? We change one data choice at a time.     # <- AI (Claude): independent review
    H, I = SPECIFICATIONS["H"], SPECIFICATIONS["I"]
    bitcoin_sunday = ["bitcoin_return_sunday_evening"]
    without_largest_weekend = sample[sample["friday"] != weekend_with_the_largest_gaps(sample)]      # 20 November 2026, explained in stage 5
    token_stops_with_share = sample.assign(token_return_extended_session=sample["token_return_until_share_stops"])
    choices = [
        ("as in the paper", sample, H, I),
        ("without the weekends that have no futures price", sample[~sample["futures_prices_missing"]], H, I),
        ("Bitcoin also followed until Sunday 20:00", sample, H + bitcoin_sunday, I + bitcoin_sunday),
        ("Friday evening: the token stops at the last price of the share", token_stops_with_share, H, I),
        ("without the weekend that has the largest gaps", without_largest_weekend, H, I),
    ]
    table = []
    for label, rows, public_information, with_tokens in choices:
        forecasts, _ = forecast_out_of_sample(rows, {"H": public_information, "I": with_tokens}, "walk-forward")
        gain = bootstrap_accuracy_differences(forecasts, [("I - H", "I", "H")]).iloc[0]
        table.append({"data_choice": label, "H_accuracy_%": round(100 * accuracy(forecasts, "H"), 1),
                      "I_accuracy_%": round(100 * accuracy(forecasts, "I"), 1), "gain_points": gain["points"],
                      "interval_low": gain["interval_low"], "interval_high": gain["interval_high"],
                      "predictions": gain["predictions"], "weekends": gain["weekends"]})
    return pd.DataFrame(table)


def check_weekend_agreement_over_time(sample):
    # Is the agreement of the pure weekend the same all along? The cut is the start of the walk-forward.     # <- AI (Claude): independent review
    # This cut was made after the results had been read, so it is exploratory.
    first_predicted_weekend = train_test_splits(sample["friday"].unique(), "walk-forward")[0][1][0]
    is_first_half = sample["friday"] < first_predicted_weekend
    return pd.DataFrame([
        weekend_agreement_on(sample[is_first_half], "first half of the weekends"),
        weekend_agreement_on(sample[~is_first_half], "second half, predicted in the walk-forward"),
        weekend_agreement_on(sample[~sample["futures_prices_missing"]], "without the weekends that have no futures price"),
    ])


def describe_sample(sample):
    # The descriptive numbers of the data section of the paper.
    def median_size(column):
        return round(100 * sample[column].abs().median(), 2)
    correlation = sample["token_return_extended_session"].corr(sample["share_return_after_hours"])
    return pd.DataFrame([
        ("positive gaps (%)", round(100 * sample["gap_is_positive"].mean(), 1)),
        ("median size of the gap (%)", median_size("reopening_gap")),
        ("median size of the pure weekend return of the token (%)", median_size("token_return_weekend")),
        ("median size of the extended session return of the token (%)", median_size("token_return_extended_session")),
        ("correlation of the token and the share in the extended session", round(correlation, 2)),
        ("rows without a futures price on Sunday evening", int(sample["futures_prices_missing"].sum())),
        ("weekends without a futures price on Sunday evening", sample.loc[sample["futures_prices_missing"], "friday"].nunique()),
        ("rows whose share price stops before 20:00 on Friday", int((sample["share_last_price_hour"] < 20).sum())),
    ], columns=["number", "value"])


def show_and_save(table, title, file_name):
    print(f"\n{title}")
    print(table.to_string(index=False))
    table.to_csv(f"{RESULTS_FOLDER}/{file_name}", index=False)


def main():
    sample = load_clean_sample()
    print(f"{len(sample)} rows on {sample['friday'].nunique()} weekends")
    show_and_save(describe_sample(sample), "The sample in numbers", "sample_description.csv")

    show_and_save(test_each_window(sample), "Step 1. Sign agreement with the gap", "sign_agreement_by_window.csv")
    show_and_save(test_each_token(sample), "Step 2. Each token alone", "sign_agreement_by_token.csv")

    test_forecasts, fitted_models = forecast_out_of_sample(sample, SPECIFICATIONS, "80/20 test part")
    walk_forecasts, _ = forecast_out_of_sample(sample, SPECIFICATIONS, "walk-forward")
    test_accuracy = add_coefficients(accuracy_of_each_specification(test_forecasts), fitted_models)
    show_and_save(test_accuracy, "Step 3. Logistic regressions, last 20% of the weekends", "logistic_accuracy_test_part.csv")
    show_and_save(accuracy_of_each_specification(walk_forecasts), "Step 3. Logistic regressions, walk-forward", "logistic_accuracy_walk_forward.csv")

    test_differences = bootstrap_accuracy_differences(test_forecasts, COMPARISONS).assign(evaluation="80/20 test part")
    walk_differences = bootstrap_accuracy_differences(walk_forecasts, COMPARISONS).assign(evaluation="walk-forward")
    show_and_save(pd.concat([test_differences, walk_differences]), "Step 4. Accuracy differences, in points", "logistic_accuracy_differences.csv")

    show_and_save(test_rival_explanations(sample), "Step 5. Rival explanations", "rival_explanations.csv")

    sample_with_etfs = load_clean_sample(with_etf_tokens=True)
    fixed_effects = pd.concat([check_token_fixed_effects(sample, "10 tokens"),
                               check_token_fixed_effects(sample_with_etfs, "10 tokens and 3 ETF tokens")])
    show_and_save(fixed_effects, "Step 6. Token fixed effects", "check_token_fixed_effects.csv")
    show_and_save(check_liquidity(sample), "Step 6. Liquidity", "check_liquidity.csv")
    show_and_save(check_etf_tokens(sample_with_etfs), "Step 6. ETF tokens", "check_etf_tokens.csv")

    show_and_save(check_gain_of_the_tokens(sample), "Step 7. Gain of the tokens over public information, walk-forward", "check_gain_of_the_tokens.csv")
    show_and_save(check_weekend_agreement_over_time(sample), "Step 7. The pure weekend over time", "check_weekend_agreement_over_time.csv")


if __name__ == "__main__":
    main()
