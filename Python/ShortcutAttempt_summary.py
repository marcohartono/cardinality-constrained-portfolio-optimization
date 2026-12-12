"""
IEMS 313 Phase II - Task 6: summarize the shortcut attempt (cold vs. warm start for model 1).

Reads AMPL/ShortcutAttempt_results.csv (from ShortcutAttempt.run).
Writes outputs/Task6_ShortcutAttempt.csv and prints the comparison.

Run from the project root:  /usr/local/bin/python3 Python/ShortcutAttempt_summary.py
"""
import glob
import os

import pandas as pd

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


res = pd.read_csv(find_file("ShortcutAttempt_results.csv"))
OUT_DIR = os.path.join(os.path.dirname(HERE) if os.path.basename(HERE) == "Python" else HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

wide = res.pivot_table(index=["date", "k", "c"], columns="method",
                       values=["std_dev", "gap", "solve_time", "timed_out"], aggfunc="first")
wide.columns = [f"{v}_{m}" for v, m in wide.columns]
wide = wide.reset_index()
wide["start_std_dev"] = res.groupby(["date", "k", "c"])["start_std_dev"].first().values
wide["risk_change_%"] = 100 * (wide["std_dev_warm"] - wide["std_dev_cold"]) / wide["std_dev_cold"]
wide.to_csv(os.path.join(OUT_DIR, "Task6_ShortcutAttempt.csv"), index=False)

n = len(wide)
print(f"\nSHORTCUT ATTEMPT (WARM START): {n} hard model 1 instances (all timed out in the default backtest)\n")
summary = pd.DataFrame({
    "cold (no start)": [wide["timed_out_cold"].sum(), wide["gap_cold"].mean(), wide["gap_cold"].median(),
                        wide["solve_time_cold"].mean()],
    "warm (model 2 start)": [wide["timed_out_warm"].sum(), wide["gap_warm"].mean(), wide["gap_warm"].median(),
                             wide["solve_time_warm"].mean()],
}, index=["timed out (of %d)" % n, "average gap", "median gap", "average time (s)"])
print(summary.round(4).to_string())

better = (wide["std_dev_warm"] < wide["std_dev_cold"] - 1e-6).sum()
worse = (wide["std_dev_warm"] > wide["std_dev_cold"] + 1e-6).sum()
print(f"\nPortfolio risk found within 30 s: warm lower in {better}, higher in {worse}, "
      f"same in {n - better - worse} of {n} cases")
print(f"Average change in std dev (warm vs cold): {wide['risk_change_%'].mean():+.2f}%")
print(f"Model 2's starting portfolio vs the warm result: average std dev "
      f"{wide['start_std_dev'].mean():.4f} -> {wide['std_dev_warm'].mean():.4f}")
print("\nBy k:")
print(wide.groupby("k")[["gap_cold", "gap_warm", "solve_time_cold", "solve_time_warm"]].mean().round(4).to_string())
print(f"\nSaved outputs/Task6_ShortcutAttempt.csv")