# Stage 6: the figures and tables of the paper, read from results/.
#
# Nothing is computed here, so no number of the paper is copied by hand (Requirement 4.11).
#
#   figures/fig_permutation.pdf    sign agreement of each window (Figure 1 of the paper)
#   figures/fig_edges.pdf          walk-forward accuracy of each model against the majority class (recording only)
#   figures/fig_size.pdf           sign agreement by size of the token's move (recording only)
#   paper/tables/tab_specs.tex     accuracy of the logistic regressions A to I
#   paper/tables/tab_methods.tex   accuracy and probability scores of the methods of the course
#
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).

import os

import matplotlib

matplotlib.use("Agg")       # draws into files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from settings import RESULTS_FOLDER, FIGURES_FOLDER, TABLES_FOLDER

os.makedirs(FIGURES_FOLDER, exist_ok=True)
os.makedirs(TABLES_FOLDER, exist_ok=True)

# Blue for the tokens and the models, orange for public information: two colours that colour-blind readers can tell apart.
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
    "sp500_futures_return_sunday": "ES futures, Sun 18-20",
    "nasdaq_futures_return_sunday": "NQ futures, Sun 18-20",
}
LABEL_OF_MODEL = {"majority": "Majority class", "logistic": "Logistic", "lasso": "LASSO", "ridge": "Ridge", "tree": "Tree",
                  "adaboost": "AdaBoost", "gaussian_process": "GPC", "nearest_neighbours": "kNN", "bagging": "Bagging",
                  "neural_network": "Neural network"}


def read_results(file_name):
    return pd.read_csv(f"{RESULTS_FOLDER}/{file_name}")


def save_figure(figure, name):
    figure.savefig(f"{FIGURES_FOLDER}/{name}.pdf", metadata={"CreationDate": None})      # no date, so that two runs write the same file
    plt.close(figure)


# ---------------------------------------------------------------- 1. The figures

def draw_sign_agreement():
    # One line per window: it starts at the agreement expected by chance and ends with a dot at the observed agreement.
    windows = read_results("sign_agreement_by_window.csv").set_index("window").loc[list(LABEL_OF_WINDOW)]
    figure, axis = plt.subplots(figsize=(5.1, 3.3))
    heights = list(range(len(windows)))[::-1]               # the first window is at the top
    for height, (_, window) in zip(heights, windows.iterrows()):
        colour = PUBLIC_COLOUR if window["role"] == "public information" else TOKEN_COLOUR
        observed = window["sign_agreement_%"]
        axis.plot([window["expected_by_chance_%"], observed], [height, height], color=colour, lw=2, solid_capstyle="round")
        axis.plot(observed, height, "o", color=colour, ms=6, mec="white", mew=1)
        axis.text(observed + 0.5, height, f"p = {window['p_value']:.4f}", va="center", fontsize=7, color=AXIS_COLOUR)
    axis.axvline(50, color=AXIS_COLOUR, lw=0.8, ls=":")     # a coin flip
    axis.set_yticks(heights, list(LABEL_OF_WINDOW.values()))
    axis.set_xlabel("Sign agreement with the gap (%)")
    axis.set_xlim(45, 72)
    axis.plot([], [], "o-", color=TOKEN_COLOUR, label="Token windows")
    axis.plot([], [], "o-", color=PUBLIC_COLOUR, label="Public information")
    axis.legend(loc="upper right", fontsize=7)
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


# ---------------------------------------------------------------- 2. The tables

def write_table(name, lines):
    with open(f"{TABLES_FOLDER}/{name}.tex", "w", encoding="utf-8") as file:
        file.write("% Written by code/6_make_figures_and_tables.py from results/. Do not edit by hand.\n")
        file.write("\n".join(lines) + "\n")


def interval_text(row):
    return f"[{row['interval_low']:+.1f}, {row['interval_high']:+.1f}]"


def write_specification_table():
    # One row per specification, then the majority class, then the differences between specifications.
    test_part = read_results("logistic_accuracy_test_part.csv").set_index("specification")
    walk_forward = read_results("logistic_accuracy_walk_forward.csv").set_index("specification")
    differences = read_results("logistic_accuracy_differences.csv")
    differences = differences[differences["evaluation"] == "walk-forward"].set_index("comparison")

    lines = [r"\begin{tabular}{lrrrl}", r"\toprule",
             r"Spec. & Test 80/20 (\%) & Walk-forward (\%) & Edge, walk-forward & 95\% interval \\", r"\midrule"]
    for letter in test_part.index:
        edge = differences.loc[f"{letter} - majority"]
        lines.append(f"{letter} & {test_part.loc[letter, 'accuracy_%']:.1f} & {walk_forward.loc[letter, 'accuracy_%']:.1f} & "
                     f"{edge['points']:+.1f} & {interval_text(edge)} \\\\")
    lines += [r"\midrule", f"Majority & {test_part['majority_accuracy_%'].iloc[0]:.1f} & {walk_forward['majority_accuracy_%'].iloc[0]:.1f} & & \\\\",
              r"\midrule", r"\multicolumn{5}{l}{Differences between specifications, walk-forward} \\"]
    for comparison, difference in differences.iterrows():
        if not comparison.endswith("- majority"):
            label = comparison.replace("weekend added to extended session", r"X\_we added to X\_ext")       # the notation of the paper
            lines.append(f"\\multicolumn{{3}}{{l}}{{{label}}} & {difference['points']:+.1f} & {interval_text(difference)} \\\\")
    write_table("tab_specs", lines + [r"\bottomrule", r"\end{tabular}"])


def write_method_table():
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
    write_method_table()
    print(f"Written: the figures in {FIGURES_FOLDER}/ and the tables in {TABLES_FOLDER}/")
