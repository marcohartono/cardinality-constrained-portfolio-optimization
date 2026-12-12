"""
IEMS 313 Phase II - Task 3 (extra): models vs. top-k Sharpe at the SAME expected return.

Reads matched_results.csv and matched_holdings.csv (from matched_return.run) and the scenario files.
Scores every portfolio the same way as Phase I (weights @ annual_net, std dev with S - 1).
Writes outputs/Task3_matched.csv and prints the comparison.

Run from the project root:  /usr/local/bin/python3 Python/Matched_Compare.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_FOLDERS = [HERE]
for _ in range(3):
    SEARCH_FOLDERS.append(os.path.dirname(SEARCH_FOLDERS[-1]))
K_VALUES = [3, 5, 10, 20]


def find_file(*names):
    for folder in SEARCH_FOLDERS:
        for name in names:
            hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True)
                    if "outputs" not in h and "backtest_cache" not in h]
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Can't find {names[0]}.")


OUT_DIR = os.path.join(os.path.dirname(HERE) if os.path.basename(HERE) == "Python" else HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

with np.load(find_file("scenarios_d393.npz"), allow_pickle=False) as bundle:
    tickers = bundle["tickers"].tolist()
    annual_net = bundle["returns"].prod(axis=1) - 1.0
with open(find_file("scenarios_d393_metadata.json", "scenario_metadata_d393.json")) as f:
    sector_of = json.load(f)["sectors"]
sectors = np.array([sector_of[t] for t in tickers])
index_of = {t: i for i, t in enumerate(tickers)}
mean, std = annual_net.mean(axis=1), annual_net.std(axis=1, ddof=1)

results = pd.read_csv(find_file("matched_results.csv"))
holdings = pd.read_csv(find_file("matched_holdings.csv"))
holdings["ticker"] = holdings["ticker"].astype(str).str.strip("'\"")


def score(w):
    port = w @ annual_net
    shares = pd.Series(w, index=sectors).groupby(level=0).sum()
    shares = shares[shares > 1e-9]
    return {"mean_return": port.mean(), "std_dev": port.std(ddof=1), "sharpe": port.mean() / port.std(ddof=1),
            "sectors_held": len(shares), "largest_sector": shares.idxmax(),
            "largest_sector_share": shares.max()}


rows = []
for k in K_VALUES:
    w = np.zeros(len(tickers))
    w[np.argsort(mean / std)[::-1][:k]] = 1.0 / k
    rows.append({"k": k, "strategy": "Top-k Sharpe (Phase I)", **score(w)})
    for model, name in [(1, "Model 1 (optimized weights)"), (2, "Model 2 (equal weights)")]:
        info = results[(results["model"] == model) & (results["k"] == k)]
        if info.empty or info["status"].iloc[0] not in ("solved", "limit"):
            continue
        w = np.zeros(len(tickers))
        for t, x in holdings[(holdings["model"] == model) & (holdings["k"] == k)][["ticker", "weight"]].values:
            w[index_of[t]] = x
        r = info.iloc[0]
        rows.append({"k": k, "strategy": name, **score(w / w.sum()), "R_target": r["R_target"],
                     "gap": r["gap"], "solve_time_s": r["solve_time"], "timed_out": int(r["timed_out"])})

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT_DIR, "Task3_matched.csv"), index=False)

pd.set_option("display.width", 200)
print("\nSAME RETURN AS TOP-K SHARPE: does optimizing reduce risk?\n")
print(table[["k", "strategy", "mean_return", "std_dev", "sharpe", "sectors_held", "largest_sector",
             "gap", "solve_time_s", "timed_out"]].round(4).to_string(index=False))
print("\nRisk change vs. top-k Sharpe at the same return:")
for k in K_VALUES:
    sub = table[table["k"] == k].set_index("strategy")["std_dev"]
    base = sub["Top-k Sharpe (Phase I)"]
    parts = [f"{name.split(' (')[0]}: {(sub[name] - base) / base:+.1%}"
             for name in ("Model 2 (equal weights)", "Model 1 (optimized weights)") if name in sub]
    print(f"  k = {k:>2}:  " + "   ".join(parts))
print("\nSaved outputs/Task3_matched.csv")
