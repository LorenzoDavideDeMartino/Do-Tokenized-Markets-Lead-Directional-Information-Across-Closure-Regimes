"""Run every stage of the project, in order, and keep a log.

    python run_all.py              # light collection, then analysis (~20 min)
    python run_all.py --full       # also downloads tick data (1 to 3 h the first time)
    python run_all.py --analyse    # skips collection, rebuilds the panel and the analysis

Each stage is timed. If a stage fails, the script stops and says which one,
rather than carrying on with incomplete data. Everything is written to
run_log.txt.

Parts of this file were written with the help of Claude (Anthropic), at the
author's request, then reviewed and run by the author. See the declaration of
tools in the appendix of the paper.
"""

import os
import subprocess
import sys
import time
from datetime import datetime

FULL = "--full" in sys.argv
ANALYSE_ONLY = "--analyse" in sys.argv

if ANALYSE_ONLY:
    STAGES = [
        ("Build the panel", ["code/2_panel.py"]),
        ("Identification and inference", ["code/3_analyse.py"]),
        ("Methods of the course", ["code/4_methods.py"]),
        ("Figures and tables of the paper", ["code/5_figures.py"]),
    ]
else:
    STAGES = [
        ("Check the Bybit archive", ["code/1_collecte.py", "discover"]),
        ("Hourly candles, Bybit and Kraken", ["code/1_collecte.py", "klines"]),
        ("Underlying shares, futures, BTC, events", ["code/1_collecte.py", "refs"]),
    ]
    if FULL:
        STAGES.append(("Bybit tick data (long)", ["code/1_collecte.py", "ticks"]))
    STAGES += [
        ("Build the panel", ["code/2_panel.py"]),
        ("Identification and inference", ["code/3_analyse.py"]),
        ("Methods of the course", ["code/4_methods.py"]),
        ("Figures and tables of the paper", ["code/5_figures.py"]),
    ]

log = open("run_log.txt", "a", encoding="utf-8")


def write(txt: str = "") -> None:
    print(txt, flush=True)
    log.write(txt + "\n")
    log.flush()


mode = "full" if FULL else ("analysis only" if ANALYSE_ONLY else "standard")
write("=" * 74)
write(f"run_all, {datetime.now():%Y-%m-%d %H:%M}  (mode: {mode})")
write("=" * 74)

t_start = time.time()
for i, (title, cmd) in enumerate(STAGES, 1):
    write(f"\n[{i}/{len(STAGES)}] {title}")
    write("-" * 74)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    res = subprocess.run([sys.executable] + cmd, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env=env)
    output = (res.stdout or "") + (res.stderr or "")
    write(output.rstrip())
    elapsed = time.time() - t0
    if res.returncode != 0:
        write(f"\n>>> FAILED at stage {i} ({title}) after {elapsed:.0f}s.")
        write(">>> The following stages are NOT run.")
        write(">>> Copy this message and the output above for diagnosis.")
        log.close()
        sys.exit(1)
    write(f"[ok] {title}, {elapsed:.0f}s")

write(f"\nFinished in {(time.time() - t_start) / 60:.1f} min.")
write("Results in resultats/: panel.csv, identification.csv, per_token.csv, walk_forward.csv, intervals.csv, permutation.csv, rival_tests.csv,"
      " methods.csv, lasso_selection.csv, tree_adaboost.csv, tree_rules.txt, by_size.csv,"
      " probabilities.csv, pca.csv, pca_loadings.csv, pca_tests.csv. Figures in figures/, tables in paper/tables/.")
write("Full log: run_log.txt")
log.close()
