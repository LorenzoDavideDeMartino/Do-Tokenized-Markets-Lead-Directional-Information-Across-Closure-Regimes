# Run every stage of the project, in order, from the root of the repository.
#
#   python run_all.py --analyse   rebuild the panel, the results, the figures and the
#                                 tables from the files in data/brut/ (about six minutes)
#   python run_all.py             download the data again first (this adds the weeks
#                                 after 11 December 2026, so the numbers change)
#
# Each stage is a separate script that reads what the previous one wrote. If a
# stage fails, the run stops there. Everything printed is also kept in run_log.txt.
# Written with the help of Claude (Anthropic), at the author's request, then
# reviewed and run by the author.

import subprocess
import sys
import time

STAGES = [
    ("1. Download the data", "code/1_collecte.py"),
    ("2. Build the panel", "code/2_panel.py"),
    ("3. Tests of the paper", "code/3_analyse.py"),
    ("4. Methods of the course", "code/4_methods.py"),
    ("5. Figures and tables of the paper", "code/5_figures.py"),
]
if "--analyse" in sys.argv:
    STAGES = STAGES[1:]

with open("run_log.txt", "w", encoding="utf-8") as log:
    for title, script in STAGES:
        print(f"\n{title}", flush=True)
        start = time.time()
        result = subprocess.run([sys.executable, script], capture_output=True, text=True, encoding="utf-8")
        output = result.stdout + result.stderr
        print(output, flush=True)
        log.write(f"\n{title}\n{output}")
        if result.returncode != 0:
            sys.exit(f"Stopped: {script} failed (see the message above).")
        print(f"[ok] {title}, {time.time() - start:.0f} s", flush=True)
        log.write(f"[ok] {title}, {time.time() - start:.0f} s\n")
