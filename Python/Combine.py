"""
Put the Phase II result tables into ONE Excel file, one clearly named tab each, in report order.
Missing files (e.g. not run yet) are skipped. Upload the .xlsx to Google Drive -> Open with Google Sheets.

Run from the project root:  /usr/local/bin/python3 Python/Combine.py
Needs openpyxl:  /usr/local/bin/python3 -m pip install openpyxl
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE) if os.path.basename(HERE) == "Python" else HERE
OUT = os.path.join(PROJECT, "outputs")

# (tab name, file, what it is) - in the order of the report
TABS = [
    ("T2 Frontier points",   "AMPL/frontier_results.csv",                 "Task 2: every frontier solve (model, k, return, std dev, gap, time)"),
    ("T2 Heuristic dots",    "outputs/Task2_heuristics.csv",              "Task 2: Phase I strategies on the frontier plot"),
    ("T3 Table (R=19.7%)",   "outputs/Task3_comparison.csv",              "Task 3: models vs top-k heuristics at R = equal weight's return"),
    ("T3 Sectors",           "outputs/Task3_sectors.csv",                 "Task 3: share of money in each sector"),
    ("T3 Same return",       "outputs/Task3_matched.csv",                 "Task 3 extra: models vs top-k Sharpe at the same return"),
    ("T4 Backtest summary",  "outputs/backtest_default/summary.csv",      "Task 4: Sharpe, mean, std dev, worst year, final $1"),
    ("T4 Crisis years",      "outputs/backtest_default/crisis_years.csv", "Task 4: 2008, 2020, 2022 returns"),
    ("T4 Yearly returns",    "outputs/backtest_default/yearly_returns.csv", "Task 4: every year, every strategy"),
    ("T5 Student-t summary", "outputs/backtest_student_t/summary.csv",    "Task 5: Student-t scenarios"),
    ("T5 Student-t crisis",  "outputs/backtest_student_t/crisis_years.csv", "Task 5: Student-t crisis years"),
    ("T5 250 scen summary",  "outputs/backtest_n250/summary.csv",         "Task 5: 250 scenarios"),
    ("T5 250 scen crisis",   "outputs/backtest_n250/crisis_years.csv",    "Task 5: 250 scenarios crisis years"),
    ("T5 2000 scen summary", "outputs/backtest_n2000/summary.csv",        "Task 5: 2,000 scenarios"),
    ("T5 2000 scen crisis",  "outputs/backtest_n2000/crisis_years.csv",   "Task 5: 2,000 scenarios crisis years"),
    ("T6 Solve default",     "outputs/backtest_default/solve_stats.csv",  "Task 6: timeouts, gaps, times (default)"),
    ("T6 Solve Student-t",   "outputs/backtest_student_t/solve_stats.csv", "Task 6: solve stats (Student-t)"),
    ("T6 Solve 250 scen",    "outputs/backtest_n250/solve_stats.csv",     "Task 6: solve stats (250 scenarios)"),
    ("T6 Solve 2000 scen",   "outputs/backtest_n2000/solve_stats.csv",    "Task 6: solve stats (2,000 scenarios)"),
    ("T6 Shortcut attempt",  "outputs/Task6_ShortcutAttempt.csv",         "Task 6: cold vs warm start on hard model 1 cases"),
]


def locate(rel):
    """Exact path first; otherwise search the project for a file with the same name in the same folder."""
    path = os.path.join(PROJECT, rel)
    if os.path.exists(path):
        return path
    folder, name = os.path.split(rel)
    hits = [h for h in glob.glob(os.path.join(PROJECT, "**", name), recursive=True)
            if os.path.basename(os.path.dirname(h)) == os.path.basename(folder)]
    return hits[0] if hits else None


out_path = os.path.join(OUT, "Phase2_all_results.xlsx")
contents = []
with pd.ExcelWriter(out_path) as writer:
    pd.DataFrame().to_excel(writer, sheet_name="Contents")          # placeholder so Contents is the first tab
    for tab, rel, about in TABS:
        path = locate(rel)
        if path is None:
            print(f"  skipped (not made yet): {rel}")
            continue
        pd.read_csv(path).to_excel(writer, sheet_name=tab, index=False)
        contents.append({"Tab": tab, "What it is": about, "File": rel})
        print(f"  {tab:<22} <- {rel}")
    pd.DataFrame(contents).to_excel(writer, sheet_name="Contents", index=False)

print(f"\nSaved {out_path} ({len(contents)} tabs + Contents)")