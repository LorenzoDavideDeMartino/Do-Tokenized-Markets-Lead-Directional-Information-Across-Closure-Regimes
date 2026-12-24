# Run every stage of the project, in order, from the root of the repository:  python run_all.py
#
# By default the frozen data are used: nothing is downloaded, and the results of the paper are rebuilt in a few minutes.
# To analyse fresh prices instead, set USE_LIVE_DATA = True in code/settings.py. The results then go to results_live/.
#
# Each stage is a separate script that reads what the previous one wrote. If a stage fails, the run stops there.
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).

import subprocess
import sys
import time

sys.path.append("code")
from settings import USE_LIVE_DATA

STAGES = [
    ("2. Build the panel", "code/2_build_panel.py"),
    ("3. Test the signal of the tokens", "code/3_test_token_signal.py"),
    ("4. Compare the methods of the course", "code/4_compare_course_methods.py"),
    ("5. Complementary analyses", "code/5_complementary_analyses.py"),
    ("6. Make the figures and tables", "code/6_make_figures_and_tables.py"),
]
if USE_LIVE_DATA:
    STAGES.insert(0, ("1. Download fresh prices", "code/1_download_data.py"))

with open("run_log.txt", "w", encoding="utf-8") as log:
    for title, script in STAGES:
        print(f"\n{title}", flush=True)
        start = time.time()
        stage = subprocess.run([sys.executable, script], capture_output=True, text=True, encoding="utf-8")
        output = stage.stdout + stage.stderr
        print(output, flush=True)
        log.write(f"\n{title}\n{output}")               # the same text is kept in run_log.txt
        if stage.returncode != 0:
            sys.exit(f"Stopped: {script} failed (see the message above).")
        print(f"[ok] {title}, {time.time() - start:.0f} s", flush=True)
