# Stage 5: the figures and tables of the paper, read from resultats/.
#
#   figures/fig_permutation.pdf   sign agreement of each window and benchmark (Figure 1)
#   figures/fig_edges.pdf         walk-forward edge of each model over the majority class (recording only)
#   figures/fig_size.pdf          agreement by size of the move (shown in the recording only)
#   paper/tables/tab_specs.tex    accuracy of the specifications A to I
#   paper/tables/tab_methods.tex  accuracy and probability scores of the methods of the course
#
# Nothing here changes a result: every number is read from the files of stages 3
# and 4, so no number of the paper is copied by hand (Requirement 4.11).
# Written with the help of Claude (Anthropic), at the author's request, then
# reviewed and run by the author.

import os

import matplotlib

matplotlib.use("Agg")      # draw to files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS

FIGURES = "figures"
TABLES = "paper/tables"
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# Two colours that colour-blind readers can tell apart: blue for the tokens and
# the models, orange for public information. Grey for text, axes and grid.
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

# Labels of the windows and benchmarks, in the order of Figure 1 (time order).
WINDOW_LABELS = {
    "X_ext": r"$X^{ext}$ (Fri 16-20)", "X_we": r"$X^{we}$ (Fri 20 - Sun 18)",
    "X_total": r"$X^{tot}$ (Fri 16 - Sun 20)", "X_sun": r"$X^{sun}$ (Sun 18-20)",
    "X_late": r"$X^{late}$ (Sun 20 - 04)", "X_pre": r"$X^{pre}$ (04-09)",
    "btc_we": "Bitcoin, weekend", "stock_ext": "Share after hours",
    "es_sun": "ES futures, Sun 18-20", "nq_sun": "NQ futures, Sun 18-20",
}
MODEL_LABELS = {"majority": "Majority class", "logistic": "Logistic", "lasso": "LASSO", "ridge": "Ridge",
                "tree": "Tree", "adaboost": "AdaBoost", "gpc": "GPC"}


def save(fig, name):
    # No creation date in the file, so that two runs write the same bytes.
    fig.savefig(f"{FIGURES}/{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_permutation():
    # One line per window: from the mean agreement under the null (start of the
    # line) to the observed agreement (dot), with the permutation p-value.
    permutation = pd.read_csv(f"{RESULTS}/permutation.csv").set_index("window").loc[list(WINDOW_LABELS)]
    fig, ax = plt.subplots(figsize=(5.1, 3.3))
    heights = list(range(len(permutation)))[::-1]          # first window at the top
    for height, (window, row) in zip(heights, permutation.iterrows()):
        colour = PUBLIC_COLOUR if row["role"] == "public information" else TOKEN_COLOUR
        ax.plot([row["mean_under_h0_%"], row["sign_agreement_%"]], [height, height], color=colour, lw=2,
                solid_capstyle="round")
        ax.plot(row["sign_agreement_%"], height, "o", color=colour, ms=6, mec="white", mew=1)
        ax.text(row["sign_agreement_%"] + 0.5, height, f"p = {row['p']:.4f}", va="center", fontsize=7,
                color=AXIS_COLOUR)
    ax.axvline(50, color=AXIS_COLOUR, lw=0.8, ls=":")      # a coin flip
    ax.set_yticks(heights, [WINDOW_LABELS[w] for w in permutation.index])
    ax.set_xlabel("Sign agreement with the gap (%)")
    ax.set_xlim(45, 72)
    ax.plot([], [], "o-", color=TOKEN_COLOUR, label="Token windows")
    ax.plot([], [], "o-", color=PUBLIC_COLOUR, label="Public information")
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig_permutation")


def fig_edges():
    # Walk-forward edge over the majority class, with its 95% bootstrap interval,
    # for the specifications A to I and then for the methods of the course.
    intervals = pd.read_csv(f"{RESULTS}/intervals.csv")
    intervals = intervals[(intervals["evaluation"] == "walk-forward") & intervals["difference"].str.endswith("- majority")]
    methods = pd.read_csv(f"{RESULTS}/methods.csv")
    methods = methods[(methods["evaluation"] == "walk-forward") & methods["comparison"].str.endswith("- majority")]
    rows = [(f"Spec. {r['difference'][0]}", r["points"], r["ci95_low"], r["ci95_high"])
            for _, r in intervals.iterrows()]
    rows += [(MODEL_LABELS[r["comparison"].split(" ")[0]] + " (8 var.)", r["points"], r["ci95_low"], r["ci95_high"])
             for _, r in methods.iterrows()]

    fig, ax = plt.subplots(figsize=(5.1, 3.6))
    heights = list(range(len(rows)))[::-1]
    for height, (label, edge, low, high) in zip(heights, rows):
        ax.plot([low, high], [height, height], color=TOKEN_COLOUR, lw=2, solid_capstyle="round")
        ax.plot(edge, height, "o", color=TOKEN_COLOUR, ms=6, mec="white", mew=1)
    ax.axvline(0, color=AXIS_COLOUR, lw=0.8, ls=":")       # no edge
    ax.set_yticks(heights, [row[0] for row in rows])
    ax.set_xlabel("Walk-forward edge over the majority class (points)")
    save(fig, "fig_edges")


def fig_size():
    by_size = pd.read_csv(f"{RESULTS}/by_size.csv")
    fig, ax = plt.subplots(figsize=(5.1, 2.6))
    for window, colour, label in (("X_we", TOKEN_COLOUR, r"$X^{we}$"), ("X_ext", PUBLIC_COLOUR, r"$X^{ext}$")):
        rows = by_size[by_size["window"] == window]
        ax.plot(rows["fifth_of_size"], rows["sign_agreement_%"], "o-", color=colour, lw=2, ms=6,
                mec="white", mew=1, label=label)
    ax.axhline(50, color=AXIS_COLOUR, lw=0.8, ls=":")
    ax.set_xticks([1, 2, 3, 4, 5], ["1 (smallest)", "2", "3", "4", "5 (largest)"])
    ax.set_xlabel("Fifth of the size of the token's move")
    ax.set_ylabel("Sign agreement (%)")
    ax.set_xlim(0.7, 5.3)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "fig_size")


def write_table(name, lines):
    with open(f"{TABLES}/{name}.tex", "w", encoding="utf-8") as f:
        f.write("% Written by code/5_figures.py from resultats/. Do not edit by hand.\n")
        f.write("\n".join(lines) + "\n")


def table_specs():
    # One row per specification, then the majority class, then the differences
    # between specifications.
    identification = pd.read_csv(f"{RESULTS}/identification.csv")
    walk_forward = pd.read_csv(f"{RESULTS}/walk_forward.csv")
    intervals = pd.read_csv(f"{RESULTS}/intervals.csv")
    intervals = intervals[intervals["evaluation"] == "walk-forward"]
    lines = [r"\begin{tabular}{lrrrl}", r"\toprule",
             r"Spec. & Test 80/20 (\%) & Walk-forward (\%) & Edge, walk-forward & 95\% interval \\", r"\midrule"]
    for (_, test_row), (_, walk_row) in zip(identification.iterrows(), walk_forward.iterrows()):
        letter = test_row["specification"][0]
        edge = intervals[intervals["difference"] == f"{letter} - majority"].iloc[0]
        lines.append(f"{letter} & {test_row['model_accuracy_test_%']:.1f} & {walk_row['model_accuracy_%']:.1f} & "
                     f"{edge['points']:+.1f} & [{edge['ci95_low']:+.1f}, {edge['ci95_high']:+.1f}] \\\\")
    lines.append(r"\midrule")
    lines.append(f"Majority & {identification['majority_accuracy_test_%'].iloc[0]:.1f} & "
                 f"{walk_forward['majority_accuracy_%'].iloc[0]:.1f} & & \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{Differences between specifications, walk-forward} \\"]
    for _, difference in intervals[~intervals["difference"].str.endswith("- majority")].iterrows():
        label = difference["difference"].replace("_", r"\_")      # LaTeX needs \_ for an underscore
        lines.append(f"\\multicolumn{{3}}{{l}}{{{label}}} & {difference['points']:+.1f} & "
                     f"[{difference['ci95_low']:+.1f}, {difference['ci95_high']:+.1f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_specs", lines)


def table_methods():
    methods = pd.read_csv(f"{RESULTS}/methods.csv")
    scores = pd.read_csv(f"{RESULTS}/probabilities.csv")
    scores = scores[scores["evaluation"] == "walk-forward"].set_index("comparison")["value"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Test 80/20 (\%) & Walk-forward (\%) & Brier, w.-f. & Log-loss, w.-f. \\", r"\midrule"]
    for model, label in MODEL_LABELS.items():
        accuracy = methods[methods["comparison"] == f"{model} accuracy"].set_index("evaluation")["points"]
        lines.append(f"{label} & {accuracy['80/20 test part']:.1f} & {accuracy['walk-forward']:.1f} & "
                     f"{scores[f'{model}, brier']:.4f} & {scores[f'{model}, log_loss']:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_methods", lines)


if __name__ == "__main__":
    fig_permutation()
    fig_edges()
    fig_size()
    table_specs()
    table_methods()
    print(f"Written: 3 figures in {FIGURES}/ and 2 tables in {TABLES}/")
