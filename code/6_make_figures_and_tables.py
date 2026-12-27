# Stage 6: the figures and tables of the paper, read from results/.
#
# Nothing is computed here. The results are read from the files, so none of them is copied by hand (Requirement 4.11).
# Only the labels are typed, for example "All 68 weekends" and the date of the largest weekend. Check them if you use live data.
#
#   figures/fig_permutation.pdf    sign agreement of each window (Figure 1 of the paper)
#   figures/fig_edges.pdf          walk-forward accuracy of each model against the majority class (recording only)
#   figures/fig_size.pdf           sign agreement by size of the token's move (recording only)
#   paper/tables/tab_specs.tex     accuracy of the logistic regressions A to I
#   paper/tables/tab_size.tex      size of the gap, with and without the weekend that has the largest gaps
#   paper/tables/tab_checks.tex    every check of the pure-weekend agreement and of the gain of the tokens
#   paper/tables/tab_methods.tex   accuracy and probability scores of the methods of the course

import os
import re

import matplotlib

matplotlib.use("Agg")       # draws into files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from settings import FIGURES_FOLDER, TABLES_FOLDER
from shared_functions import read_results

os.makedirs(FIGURES_FOLDER, exist_ok=True)
os.makedirs(TABLES_FOLDER, exist_ok=True)

# Two colours that colour-blind readers can tell apart. Blue is for the tokens and the models, orange for public information.
TOKEN_COLOUR = "#257de0"
PUBLIC_COLOUR = "#f47230"
TEXT_COLOUR = "#191919"
AXIS_COLOUR = "#666666"
GRID_COLOUR = "#e5e5e5"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": AXIS_COLOUR, "axes.labelcolor": TEXT_COLOUR,
    "xtick.color": AXIS_COLOUR, "ytick.color": AXIS_COLOUR, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID_COLOUR, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight",
})

# The short notation of the paper, in the order of Figure 1 (from Friday evening to Monday morning, then public information).
LABEL_OF_WINDOW = {
    "token_return_extended_session": r"$X^{ext}$ (Fri 16-20)",
    "token_return_weekend": r"$X^{we}$ (Fri 20 - Sun 18)",
    "token_return_friday_to_sunday": r"$X^{tot}$ (Fri 16 - Sun 20)",
    "token_return_sunday_evening": r"$X^{sun}$ (Sun 18-20)",
    "token_return_sunday_night": r"$X^{late}$ (Sun 20 - 04)",
    "token_return_premarket": r"$X^{pre}$ (04-09)",
    "bitcoin_return_weekend": "Bitcoin, weekend",
    "share_return_after_hours": "Share after hours",
    "sp500_futures_return_sunday": "ES futures (Fri 17 - Sun 20)",
    "nasdaq_futures_return_sunday": "NQ futures (Fri 17 - Sun 20)",
}
LABEL_OF_MODEL = {"majority": "Majority class", "logistic": "Logistic", "lasso": "LASSO", "ridge": "Ridge", "tree": "Tree",
                  "adaboost": "AdaBoost", "gaussian_process": "GPC", "nearest_neighbours": "kNN", "bagging": "Bagging",
                  "neural_network": "Neural network"}


def save_figure(figure, name):
    # Writes the figure as a PDF.
    figure.savefig(f"{FIGURES_FOLDER}/{name}.pdf", metadata={"CreationDate": None})      # no date, so that two runs write the same file
    plt.close(figure)


def draw_sign_agreement():
    # One line per window: it starts at the agreement expected by chance and ends with a dot at the observed agreement.
    windows = read_results("sign_agreement_by_window.csv").set_index("window").loc[list(LABEL_OF_WINDOW)]
    figure, axis = plt.subplots(figsize=(5.1, 2.0))
    heights = list(range(len(windows)))[::-1]               # the first window is at the top
    for height, (_, window) in zip(heights, windows.iterrows()):
        colour = PUBLIC_COLOUR if window["role"] == "public information" else TOKEN_COLOUR
        observed = window["sign_agreement_%"]
        axis.plot([window["expected_by_chance_%"], observed], [height, height], color=colour, lw=2, solid_capstyle="round")
        axis.plot(observed, height, "o", color=colour, ms=6, mec="white", mew=1)
        axis.text(observed + 0.5, height, f"p = {window['p_value']:.4f}", va="center", fontsize=8, color=AXIS_COLOUR)
    axis.axvline(50, color=AXIS_COLOUR, lw=0.8, ls=":")     # a coin flip
    axis.set_yticks(heights, list(LABEL_OF_WINDOW.values()))
    axis.set_xlabel("Sign agreement with the gap (%)")
    axis.set_xlim(48, 83)
    axis.plot([], [], "o-", color=TOKEN_COLOUR, label="Token windows")
    axis.plot([], [], "o-", color=PUBLIC_COLOUR, label="Public information")
    axis.legend(loc="upper right", fontsize=8)
    save_figure(figure, "fig_permutation")


def draw_edges_over_majority():
    # The accuracy of each model minus the one of the majority class in the walk-forward, with its 95% interval.
    def edges(file_name):
        table = read_results(file_name)
        return table[(table["evaluation"] == "walk-forward") & table["comparison"].str.endswith("- majority")]

    logistic_edges = edges("logistic_accuracy_differences.csv")
    method_edges = edges("course_methods_accuracy.csv")
    labels = [f"Spec. {comparison[0]}" for comparison in logistic_edges["comparison"]]
    labels += [LABEL_OF_MODEL[comparison.split(" ")[0]] + " (8 var.)" for comparison in method_edges["comparison"]]
    all_edges = pd.concat([logistic_edges, method_edges])

    figure, axis = plt.subplots(figsize=(5.1, 3.6))
    heights = list(range(len(all_edges)))[::-1]
    for height, (_, edge) in zip(heights, all_edges.iterrows()):
        axis.plot([edge["interval_low"], edge["interval_high"]], [height, height], color=TOKEN_COLOUR, lw=2, solid_capstyle="round")
        axis.plot(edge["points"], height, "o", color=TOKEN_COLOUR, ms=6, mec="white", mew=1)
    axis.axvline(0, color=AXIS_COLOUR, lw=0.8, ls=":")      # no better than the majority class
    axis.set_yticks(heights, labels)
    axis.set_xlabel("Walk-forward edge over the majority class (points)")
    save_figure(figure, "fig_edges")


def draw_agreement_by_size():
    # Do larger moves of the token agree more often with the gap? Blue is the pure weekend, orange is Friday evening.
    by_size = read_results("sign_agreement_by_move_size.csv")
    figure, axis = plt.subplots(figsize=(5.1, 2.6))
    for window, colour, label in (("token_return_weekend", TOKEN_COLOUR, r"$X^{we}$"),
                                  ("token_return_extended_session", PUBLIC_COLOUR, r"$X^{ext}$")):
        rows = by_size[by_size["window"] == window]
        axis.plot(rows["fifth_of_size"], rows["sign_agreement_%"], "o-", color=colour, lw=2, ms=6, mec="white", mew=1, label=label)
    axis.axhline(50, color=AXIS_COLOUR, lw=0.8, ls=":")
    axis.set_xticks([1, 2, 3, 4, 5], ["1 (smallest)", "2", "3", "4", "5 (largest)"])
    axis.set_xlabel("Fifth of the size of the token's move")
    axis.set_ylabel("Sign agreement (%)")
    axis.set_xlim(0.7, 5.3)
    axis.legend(loc="upper left", fontsize=7)
    save_figure(figure, "fig_size")


def write_table(name, lines):
    # Writes the lines of a LaTeX table in paper/tables/.
    with open(f"{TABLES_FOLDER}/{name}.tex", "w", encoding="utf-8") as file:
        file.write("% Written by code/6_make_figures_and_tables.py from results/. Do not edit by hand.\n")
        text = re.sub(r"(?<![\w-])-(?=\d)", "$-$", "\n".join(lines))       # a real minus sign in front of the negative numbers
        file.write(text + "\n")


def interval_text(row):
    # The 95% interval as text, with the sign of each number.
    return f"[{row['interval_low']:+.1f}, {row['interval_high']:+.1f}]"


def write_specification_table():
    # One row per specification, then the majority class, then the differences between specifications.
    test_part = read_results("logistic_accuracy_test_part.csv").set_index("specification")
    walk_forward = read_results("logistic_accuracy_walk_forward.csv").set_index("specification")
    differences = read_results("logistic_accuracy_differences.csv")
    differences = differences[differences["evaluation"] == "walk-forward"].set_index("comparison")

    lines = [r"\begin{tabular}{lrrrl}", r"\toprule",
             r"Spec. & Test 80/20 (\%) & Walk-forward (\%) & Edge (points) & 95\% interval \\", r"\midrule"]
    for letter in test_part.index:
        edge = differences.loc[f"{letter} - majority"]
        lines.append(f"{letter} & {test_part.loc[letter, 'accuracy_%']:.1f} & {walk_forward.loc[letter, 'accuracy_%']:.1f} & "
                     f"{edge['points']:+.1f} & {interval_text(edge)} \\\\")
    majority_accuracies = f"{test_part['majority_accuracy_%'].iloc[0]:.1f} & {walk_forward['majority_accuracy_%'].iloc[0]:.1f}"
    lines += [r"\midrule", f"Majority & {majority_accuracies} & & \\\\", r"\midrule",
              r"\multicolumn{5}{l}{Differences between specifications, walk-forward} \\"]
    for comparison, difference in differences.iterrows():
        if not comparison.endswith("- majority"):
            # The notation of the paper replaces the words of the result file.
            label = comparison.replace("weekend added to extended session", r"$X^{\mathrm{we}}$ added to $X^{\mathrm{ext}}$")
            label = label.replace(" - ", " $-$ ")
            lines.append(f"\\multicolumn{{3}}{{l}}{{{label}}} & {difference['points']:+.1f} & {interval_text(difference)} \\\\")
    write_table("tab_specs", lines + [r"\bottomrule", r"\end{tabular}"])


def write_size_table():
    # Two columns: all the weekends, and the same results without the weekend that has the largest gaps.
    table = read_results("check_without_largest_weekend.csv")
    label_of_measure = {
        "slope, weekend only": r"Slope of $X^{\mathrm{we}}$, alone",
        "slope, tokens and public information": r"Slope of $X^{\mathrm{we}}$, with the seven other predictors",
        "slope, own Bitcoin slopes": r"Slope of $X^{\mathrm{we}}$, one Bitcoin slope per share",
        "out-of-sample R squared (%), public information (H)": r"Out-of-sample $R^2$ (\%), public information",
        "out-of-sample R squared (%), public information and tokens (I)": r"Out-of-sample $R^2$ (\%), with the tokens",
    }
    lines = [r"\begin{tabular}{lrlrl}", r"\toprule",
             r"& \multicolumn{2}{c}{All 68 weekends} & \multicolumn{2}{c}{Without 20 November 2026} \\", r"\midrule"]
    for measure, label in label_of_measure.items():
        decimals = 1 if "squared" in measure else 2
        cells = []
        for _, row in table[table["measure"] == measure].iterrows():       # the row with all the weekends comes first
            cells.append(f"{row['value']:.{decimals}f} & [{row['interval_low']:.{decimals}f}, {row['interval_high']:.{decimals}f}]")
        lines.append(f"{label} & {' & '.join(cells)} \\\\")
    write_table("tab_size", lines + [r"\bottomrule", r"\end{tabular}"])


def write_check_table():
    # First part: the sign agreement of the pure weekend on other samples. Second part: the gain I - H with other choices.
    liquidity = read_results("check_liquidity.csv").set_index("sample")
    over_time = read_results("check_weekend_agreement_over_time.csv").set_index("sample")
    etf_tokens = read_results("check_etf_tokens.csv").set_index("sample")
    without_largest = read_results("check_without_largest_weekend.csv")
    without_largest = without_largest[without_largest["measure"] == "sign agreement (%)"].iloc[-1]
    agreement_checks = [
        ("All observations", liquidity.loc["all rows"]),
        ("First 34 weekends", over_time.loc["first half of the weekends"]),
        ("Last 34 weekends", over_time.loc["second half, predicted in the walk-forward"]),
        ("Two prices less than one hour old", liquidity.loc["both prices from a trade in the last hour"]),
        ("Least traded third of each token", liquidity.loc["least traded third of each token"]),
        ("Most traded third of each token", liquidity.loc["most traded third of each token"]),
        ("Without the 7 weekends with no futures price", over_time.loc["without the weekends that have no futures price"]),
        ("Three ETF tokens", etf_tokens.loc["3 ETF tokens together"]),
        ("Thirteen tokens", etf_tokens.loc["10 tokens and 3 ETF tokens together"]),
    ]
    lines = [r"\begin{tabular}{lrrl}", r"\toprule", r"Sign agreement of $X^{\mathrm{we}}$ & Observations & Agreement (\%) & $p$ \\", r"\midrule"]
    for label, check in agreement_checks:
        lines.append(f"{label} & {check['rows']:.0f} & {check['sign_agreement_%']:.1f} & {check['p_value']:.3f} \\\\")
    lines.append(f"Without 20 November 2026 & {without_largest['rows']:.0f} & {without_largest['value']:.1f} & {without_largest['p_value']:.3f} \\\\")

    gains = read_results("check_gain_of_the_tokens.csv").set_index("data_choice").rename(columns={"gain_points": "points"})
    fixed_effects = read_results("check_token_fixed_effects.csv")
    fixed_effects = fixed_effects[(fixed_effects["sample"] == "10 tokens") & (fixed_effects["evaluation"] == "walk-forward")].set_index("comparison")
    token_stopped = gains.loc["Friday evening: the token stops at the last price of the share"]
    gain_checks = [
        ("As in Table~\\ref{tab:specs}", gains.loc["as in the paper"]),
        ("One constant per token", fixed_effects.loc["I + token effects - H + token effects"]),
        ("Without the 7 weekends with no futures price", gains.loc["without the weekends that have no futures price"]),
        ("Bitcoin until Sunday 20:00", gains.loc["Bitcoin also followed until Sunday 20:00"]),
        ("Token stopped with the share on Friday", token_stopped),
        ("Without 20 November 2026", gains.loc["without the weekend that has the largest gaps"]),
    ]
    lines += [r"\midrule", r"Gain of the tokens, I $-$ H, walk-forward & Predictions & Gain (points) & 95\% interval \\", r"\midrule"]
    for label, check in gain_checks:
        lines.append(f"{label} & {check['predictions']:.0f} & {check['points']:+.1f} & {interval_text(check)} \\\\")
    write_table("tab_checks", lines + [r"\bottomrule", r"\end{tabular}"])


def write_method_table():
    # One row per method of the course, with its accuracy on the two evaluations and its two probability scores.
    accuracies = read_results("course_methods_accuracy.csv").set_index(["comparison", "evaluation"])["points"]
    scores = read_results("course_methods_probability_scores.csv").set_index(["comparison", "evaluation"])["value"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Test 80/20 (\%) & Walk-forward (\%) & Brier, w.-f. & Log-loss, w.-f. \\", r"\midrule"]
    for model, label in LABEL_OF_MODEL.items():
        test_accuracy, walk_accuracy = accuracies[f"{model} accuracy", "80/20 test part"], accuracies[f"{model} accuracy", "walk-forward"]
        brier, log_loss = scores[f"{model}, brier", "walk-forward"], scores[f"{model}, log_loss", "walk-forward"]
        lines.append(f"{label} & {test_accuracy:.1f} & {walk_accuracy:.1f} & {brier:.4f} & {log_loss:.4f} \\\\")
    write_table("tab_methods", lines + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    draw_sign_agreement()
    draw_edges_over_majority()
    draw_agreement_by_size()
    write_specification_table()
    write_size_table()
    write_check_table()
    write_method_table()
    print(f"Written: the figures in {FIGURES_FOLDER}/ and the tables in {TABLES_FOLDER}/")
