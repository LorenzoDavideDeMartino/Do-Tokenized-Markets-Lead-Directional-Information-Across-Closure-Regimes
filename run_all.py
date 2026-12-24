# Run every stage of the project, in order, from the root of the repository:  python run_all.py
#
# By default the frozen data are used: nothing is downloaded, and the results of the paper are rebuilt in a few minutes.
# To analyse fresh prices instead, set USE_LIVE_DATA = True in code/settings.py. The results then go to results_live/.
#
# Each stage is a separate script that reads what the previous one wrote. If a stage fails, the run stops there.
# The terminal shows the main tables only. The full output of every stage is in run_log.txt,
# and a script that is run alone, for example python code/3_test_token_signal.py, prints all its tables.
# This file was drafted by Claude (Anthropic) at the author's request (see the appendix of the paper).

import subprocess
import sys
import time

import pandas as pd

sys.path.append("code")
from settings import RESULTS_FOLDER, USE_LIVE_DATA

STAGES = [
    ("2. Build the panel", "code/2_build_panel.py"),
    ("3. Test the signal of the tokens", "code/3_test_token_signal.py"),
    ("4. Compare the methods of the course (about 4 minutes)", "code/4_compare_course_methods.py"),
    ("5. Complementary analyses", "code/5_complementary_analyses.py"),
    ("6. Make the figures and tables", "code/6_make_figures_and_tables.py"),
]
if USE_LIVE_DATA:
    STAGES.insert(0, ("1. Download fresh prices (about 8 minutes)", "code/1_download_data.py"))


# ---------------------------------------------------------------------------------------------------------------------
# The tables shown in the terminal. They are read from the result files, so nothing is computed here.
# ---------------------------------------------------------------------------------------------------------------------

def read_result(name):
    return pd.read_csv(f"{RESULTS_FOLDER}/{name}.csv")


def show_table(title, table):
    print(f"\n{title}")
    print(table.to_string(index=False, na_rep="-"))


def show_token_signal():
    windows = read_result("sign_agreement_by_window")
    windows = windows[windows["role"] != "descriptive"]
    show_table("Sign agreement with the gap (%)", windows.drop(columns="role"))

    models = read_result("logistic_accuracy_walk_forward")
    show_table("Logistic regressions, walk-forward", models[["specification", "description", "accuracy_%", "edge_points"]])

    differences = read_result("logistic_accuracy_differences")
    between_models = ~differences["comparison"].str.contains("majority")
    differences = differences[(differences["evaluation"] == "walk-forward") & between_models]
    show_table("What each group of predictors adds, in points of accuracy",
               differences[["comparison", "points", "interval_low", "interval_high"]])


def show_course_methods():
    accuracies = read_result("course_methods_accuracy")
    accuracies = accuracies[(accuracies["evaluation"] == "walk-forward") & accuracies["comparison"].str.endswith(" accuracy")]
    scores = read_result("course_methods_probability_scores")
    scores = scores[scores["evaluation"] == "walk-forward"].set_index("comparison")["value"]

    methods = accuracies["comparison"].str.replace(" accuracy", "")
    show_table("Accuracy (%) and Brier score (lower is better), walk-forward", pd.DataFrame({
        "method": methods,
        "accuracy_%": accuracies["points"],
        "brier_score": [scores[f"{method}, brier"] for method in methods],
    }))


def show_complementary_analyses():
    errors = read_result("classification_scores")
    show_table("Errors of the logistic regression, walk-forward", errors[errors["model"] == "logistic"])

    slopes = read_result("pass_through_slopes")
    slopes = slopes[(slopes["sample"] == "all rows") & (slopes["predictor"] == "token_return_weekend")]
    show_table("Size of the gap: slope of the weekend return of the token",
               slopes[["regression", "slope", "interval_low", "interval_high"]])

    show_table("Size of the gap: out-of-sample R squared", read_result("pass_through_out_of_sample").drop(columns="weekends"))


def show_main_results(script, output):
    if script == "code/3_test_token_signal.py":
        print(output.strip().split("\n\n")[0])          # the first lines: how the sample is cleaned
        show_token_signal()
    elif script == "code/4_compare_course_methods.py":
        show_course_methods()
    elif script == "code/5_complementary_analyses.py":
        show_complementary_analyses()
    else:
        print(output.strip().split("\n")[-1])           # the last line: what was written


# ---------------------------------------------------------------------------------------------------------------------
# Run the stages
# ---------------------------------------------------------------------------------------------------------------------

with open("run_log.txt", "w", encoding="utf-8") as log:
    for title, script in STAGES:
        print(f"\n{title}", flush=True)
        start = time.time()
        stage = subprocess.run([sys.executable, script], capture_output=True, text=True, encoding="utf-8")
        log.write(f"\n{title}\n{stage.stdout}{stage.stderr}")
        if stage.returncode != 0:
            print(stage.stdout + stage.stderr, flush=True)
            sys.exit(f"Stopped: {script} failed (see the message above).")

        show_main_results(script, stage.stdout)
        if "Warning" in stage.stderr:
            print("\nThis stage gave a warning, see run_log.txt")
        print(f"\n[ok] {time.time() - start:.0f} s", flush=True)

print(f"\nAll tables: {RESULTS_FOLDER}/   Full output: run_log.txt")
