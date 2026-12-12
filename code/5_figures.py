"""Stage 5: the figures and tables of the paper (Requirements 4.7 and 4.11).

Reads the result files written by stages 3 and 4 and writes
    figures/fig_permutation.pdf   sign agreement of each window and benchmark
    figures/fig_edges.pdf         walk-forward edge of each model over the majority class
    figures/fig_size.pdf          sign agreement by fifth of the size of the move
    figures/fig_lasso.pdf         share of walk-forward windows in which LASSO keeps a variable
    paper/tables/*.tex            the tables of the results section

Nothing is computed here that changes a result: every number is read from
resultats/. Drafted with Claude (Anthropic) at the author's request, then
reviewed and run by the author (see the appendix of the paper).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS

FIGURES = "figures"
TABLES = "paper/tables"
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# Colours by role (the first two categorical slots of a colour-blind-safe palette).
TOKEN = "#257de0"       # token windows and models
PUBLIC = "#f47230"      # public-information benchmarks
INK = "#191919"
INK2 = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight",
})

NAMES = {"X_ext": r"$X^{ext}$ (Fri 16-20)", "X_we": r"$X^{we}$ (Fri 20 - Sun 18)",
         "X_total": r"$X^{tot}$ (Fri 16 - Sun 20)", "X_sun": r"$X^{sun}$ (Sun 18-20)",
         "X_late": r"$X^{late}$ (Sun 20 - 04)", "X_pre": r"$X^{pre}$ (04-09)",
         "btc_we": "Bitcoin, weekend", "stock_ext": "Share after hours",
         "es_sun": "ES futures, Sun 18-20", "nq_sun": "NQ futures, Sun 18-20",
         "usdt_we": "USDT, weekend"}


def pct(x: float) -> str:
    return f"{x:.1f}"


def fig_permutation() -> None:
    t = pd.read_csv(f"{RESULTS}/permutation.csv")
    order = ["X_ext", "X_we", "X_total", "X_sun", "X_late", "X_pre",
             "btc_we", "stock_ext", "es_sun", "nq_sun"]
    t = t.set_index("window").loc[[w for w in order if w in set(t["window"])]].reset_index()
    fig, ax = plt.subplots(figsize=(5.1, 3.3))
    y = list(range(len(t)))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        colour = PUBLIC if r["role"] == "public information" else TOKEN
        ax.plot([r["mean_under_h0_%"], r["sign_agreement_%"]], [yi, yi], color=colour, lw=2,
                solid_capstyle="round")
        ax.plot(r["sign_agreement_%"], yi, "o", color=colour, ms=6, mec="white", mew=1)
        ax.text(r["sign_agreement_%"] + 0.5, yi, f"p = {r['p']:.4f}", va="center", fontsize=7, color=INK2)
    ax.axvline(50, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(y, [NAMES[w] for w in t["window"]])
    ax.set_xlabel("Sign agreement with the gap (%)")
    ax.set_xlim(45, 72)
    ax.plot([], [], "o-", color=TOKEN, label="Token windows")
    ax.plot([], [], "o-", color=PUBLIC, label="Public information")
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(f"{FIGURES}/fig_permutation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_edges() -> None:
    iv = pd.read_csv(f"{RESULTS}/intervals.csv")
    iv = iv[(iv["evaluation"] == "walk-forward") & iv["difference"].str.endswith("- majority")]
    rows = [(f"Spec. {r['difference'][0]}", r["points"], r["ci95_low"], r["ci95_high"]) for _, r in iv.iterrows()]
    me = pd.read_csv(f"{RESULTS}/methods.csv")
    me = me[(me["evaluation"] == "walk-forward") & me["comparison"].str.endswith("- majority")]
    label = {"lasso": "LASSO", "ridge": "Ridge", "tree": "Tree", "adaboost": "AdaBoost", "gpc": "GPC"}
    rows += [(label[r["comparison"].split(" ")[0]] + " (8 var.)", r["points"], r["ci95_low"], r["ci95_high"])
             for _, r in me.iterrows()]
    fig, ax = plt.subplots(figsize=(5.1, 3.6))
    y = list(range(len(rows)))[::-1]
    for yi, (name, pt, lo, hi) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=TOKEN, lw=2, solid_capstyle="round")
        ax.plot(pt, yi, "o", color=TOKEN, ms=6, mec="white", mew=1)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Walk-forward edge over the majority class (points)")
    fig.savefig(f"{FIGURES}/fig_edges.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_size() -> None:
    t = pd.read_csv(f"{RESULTS}/by_size.csv")
    fig, ax = plt.subplots(figsize=(5.1, 2.6))
    for col, colour, name in (("X_we", TOKEN, r"$X^{we}$"), ("X_ext", PUBLIC, r"$X^{ext}$")):
        s = t[t["window"] == col]
        ax.plot(s["fifth_of_size"], s["sign_agreement_%"], "o-", color=colour, lw=2, ms=6,
                mec="white", mew=1, label=name)
    ax.axhline(50, color=INK2, lw=0.8, ls=":")
    ax.set_xticks([1, 2, 3, 4, 5], ["1 (smallest)", "2", "3", "4", "5 (largest)"])
    ax.set_xlabel("Fifth of the size of the token's move")
    ax.set_ylabel("Sign agreement (%)")
    ax.set_xlim(0.7, 5.3)
    ax.legend(loc="upper left", fontsize=7)
    fig.savefig(f"{FIGURES}/fig_size.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_lasso() -> None:
    t = pd.read_csv(f"{RESULTS}/lasso_selection.csv").sort_values("share_of_windows_kept_by_lasso")
    fig, ax = plt.subplots(figsize=(5.1, 2.4))
    ax.barh([NAMES[v] for v in t["variable"]], 100 * t["share_of_windows_kept_by_lasso"],
            color=TOKEN, height=0.6)
    ax.set_xlabel("Walk-forward windows in which LASSO keeps the variable (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{FIGURES}/fig_lasso.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- tables
def write(name: str, lines: list[str]) -> None:
    with open(f"{TABLES}/{name}.tex", "w", encoding="utf-8") as f:
        f.write("% Written by code/5_figures.py from resultats/. Do not edit by hand.\n")
        f.write("\n".join(lines) + "\n")


def table_permutation() -> None:
    t = pd.read_csv(f"{RESULTS}/permutation.csv")
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Variable & Role & Agr. (\%) & $H_0$ (\%) & $p$ & Holm \\", r"\midrule"]
    short = {"main": "main", "robustness": "robust.", "descriptive": "descr.", "public information": "public"}
    for _, r in t.iterrows():
        holm = f"{r['p_holm_main']:.4f}" if pd.notna(r.get("p_holm_main")) else ""
        lines.append(f"{NAMES[r['window']].split(' (')[0]} & {short[r['role']]} & {pct(r['sign_agreement_%'])} & "
                     f"{pct(r['mean_under_h0_%'])} & {r['p']:.4f} & {holm} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_permutation", lines)


def table_specs() -> None:
    ident = pd.read_csv(f"{RESULTS}/identification.csv")
    wf = pd.read_csv(f"{RESULTS}/walk_forward.csv")
    iv = pd.read_csv(f"{RESULTS}/intervals.csv")
    lines = [r"\begin{tabular}{lrrrl}", r"\toprule",
             r"Spec. & Test 80/20 (\%) & Walk-forward (\%) & Edge, walk-forward & 95\% interval \\", r"\midrule"]
    for (_, a), (_, b) in zip(ident.iterrows(), wf.iterrows()):
        letter = a["specification"][0]
        e = iv[(iv["evaluation"] == "walk-forward") & (iv["difference"] == f"{letter} - majority")].iloc[0]
        lines.append(f"{letter} & {pct(a['model_accuracy_test_%'])} & {pct(b['model_accuracy_%'])} & "
                     f"{e['points']:+.1f} & [{e['ci95_low']:+.1f}, {e['ci95_high']:+.1f}] \\\\")
    lines.append(r"\midrule")
    lines.append(f"Majority & {pct(ident['majority_accuracy_test_%'].iloc[0])} & "
                 f"{pct(wf['majority_accuracy_%'].iloc[0])} & & \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{Differences between specifications, walk-forward} \\"]
    for _, e in iv[(iv["evaluation"] == "walk-forward") & ~iv["difference"].str.endswith("- majority")].iterrows():
        lines.append(f"\\multicolumn{{3}}{{l}}{{{e['difference'].replace('_', chr(92) + '_')}}} & {e['points']:+.1f} & "
                     f"[{e['ci95_low']:+.1f}, {e['ci95_high']:+.1f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_specs", lines)


def table_methods() -> None:
    me = pd.read_csv(f"{RESULTS}/methods.csv")
    pr = pd.read_csv(f"{RESULTS}/probabilities.csv")
    label = {"majority": "Majority class", "logistic": "Logistic", "lasso": "LASSO", "ridge": "Ridge",
             "tree": "Tree", "adaboost": "AdaBoost", "gpc": "GPC"}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Test 80/20 (\%) & Walk-forward (\%) & Brier, w.-f. & Log-loss, w.-f. \\", r"\midrule"]
    for m, name in label.items():
        acc = me[me["comparison"] == f"{m} accuracy"].set_index("evaluation")["points"]
        p = pr[pr["evaluation"] == "walk-forward"].set_index("comparison")["value"]
        lines.append(f"{name} & {pct(acc['80/20 test part'])} & {pct(acc['walk-forward'])} & "
                     f"{p[f'{m}, brier']:.4f} & {p[f'{m}, log_loss']:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_methods", lines)


def table_rival() -> None:
    rv = pd.read_csv(f"{RESULTS}/rival_tests.csv")
    pc = pd.read_csv(f"{RESULTS}/pca_tests.csv")
    lines = [r"\begin{tabular}{p{0.62\linewidth}rr}", r"\toprule", r"Test & Value & $p$ \\", r"\midrule"]
    for _, r in rv[rv["test"].str.contains("part")].iterrows():
        lines.append(f"{r['test'].replace('_', ' ')}, agreement (\\%) & {pct(r['value_%'])} & {r['p']:.4f} \\\\")
    for _, r in pc[pc["test"].str.startswith("sign agreement")].iterrows():
        lines.append(f"PCA: {r['test'].replace('sign agreement, ', '').replace(' (%)', '')}, agreement (\\%) & "
                     f"{pct(r['value'])} & {r['p']:.4f} \\\\")
    r = rv[rv["test"] == "reversal, all reopening days"].iloc[0]
    lines.append(f"Reversal: days on which the open-to-close return goes against the gap (\\%) & {pct(r['value_%'])} & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_rival", lines)


def main() -> None:
    fig_permutation()
    fig_edges()
    fig_size()
    fig_lasso()
    table_permutation()
    table_specs()
    table_methods()
    table_rival()
    print(f"Written: {FIGURES}/fig_permutation.pdf, fig_edges.pdf, fig_size.pdf, fig_lasso.pdf")
    print(f"Written: {TABLES}/tab_permutation.tex, tab_specs.tex, tab_methods.tex, tab_rival.tex")


if __name__ == "__main__":
    main()
