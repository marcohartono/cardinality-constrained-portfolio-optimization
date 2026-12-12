"""
IEMS 313 Phase II - Task 6: set up the shortcut attempt (warm start) for model 1.

Finds every model 1 solve that TIMED OUT in the default backtest, and for each one writes
model 2's answer for the same date, k and c as a starting point (model 2's equal-weight
portfolio is always feasible for model 1, because both use the same target R).

Writes (in the AMPL folder):
    ShortcutAttempt/cases.dat                 the list of hard cases (date, k, c)
    ShortcutAttempt/ws_<date>_k<k>_c<c>.dat   ystart[i] = 1 for the stocks model 2 picked
Then run  include ShortcutAttempt.run;  in AMPL, and  Python/ShortcutAttempt_summary.py  after it.

Run from the project root:  /usr/local/bin/python3 Python/ShortcutAttempt.py
"""
import glob
import os

import pandas as pd

CONFIG = "default"          # the shortcut attempt uses the default backtest
HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_FOLDERS = [HERE]
for _ in range(3):
    SEARCH_FOLDERS.append(os.path.dirname(SEARCH_FOLDERS[-1]))


def find_file(name):
    for folder in SEARCH_FOLDERS:
        hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if "outputs" not in h]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Can't find {name}.")


AMPL_DIR = os.path.dirname(find_file("model1.mod"))
WS_DIR = os.path.join(AMPL_DIR, "ShortcutAttempt")
os.makedirs(WS_DIR, exist_ok=True)

res1 = pd.read_csv(os.path.join(AMPL_DIR, f"bt_results_model1_{CONFIG}.csv"))
w2 = pd.read_csv(os.path.join(AMPL_DIR, f"bt_weights_model2_{CONFIG}.csv"))
for df in (res1, w2):
    df["date"] = df["date"].astype(str).str.strip("'\"")
w2["ticker"] = w2["ticker"].astype(str).str.strip("'\"")

hard = res1[res1["timed_out"] == 1][["date", "k", "c"]].drop_duplicates()
print(f"Model 1 solves that timed out in the '{CONFIG}' backtest: {len(hard)}")

cases = []
for _, row in hard.iterrows():
    picks = w2[(w2["date"] == row["date"]) & (w2["k"] == row["k"]) & (w2["c"] == row["c"])]["ticker"]
    if picks.empty:
        print(f"  skipping {row['date']} k={row['k']} c={row['c']:g}: no model 2 solution")
        continue
    name = f"ws_{row['date']}_k{int(row['k'])}_c{row['c']:g}.dat"
    with open(os.path.join(WS_DIR, name), "w") as f:
        f.write("param ystart :=\n" + "\n".join(f"  '{t}' 1" for t in picks) + "\n;\n")
    cases.append(f"  '{row['date']}' {int(row['k'])} {row['c']:g}")

with open(os.path.join(WS_DIR, "cases.dat"), "w") as f:
    f.write("set CASES :=\n" + "\n".join(cases) + "\n;\n")
print(f"Wrote {len(cases)} starting-point files to {WS_DIR}")
print(f"About {len(cases)} min to run in AMPL (2 solves per case, up to 30 s each)")