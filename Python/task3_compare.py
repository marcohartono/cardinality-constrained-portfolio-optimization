"""
IEMS 313 Phase II - Task 3: compare the optimized k-stock portfolios with the Phase I top-k heuristics.

Reads (all in this folder):
    cardinality_results.csv   from correct_stock_hold.run (status, gap, solve time per model and k)
    cardinality_holdings.csv  from correct_stock_hold.run (which stocks each model holds, and how much)
    scenarios_d393.npz and the metadata json (same files as Phase I)
Writes (to outputs/):
    Task3_comparison.csv  one row per strategy and k: return, std dev, Sharpe, sectors, gap, time
    Task3_sectors.csv     share of money in each sector, per strategy and k

Every portfolio (models AND heuristics) is scored the same way as Phase I:
portfolio return in each scenario = weights @ annual_net, then mean, std dev (S - 1) and Sharpe.

Run:  /usr/local/bin/python3 task3_compare.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(HERE), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
K_VALUES = [3, 5, 10, 20]


def find_file(*names):
    """Look in this folder, then the folder above, for the first matching file name."""
    for folder in [HERE, os.path.dirname(HERE)]:
        for name in names:
            hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if "outputs" not in h]
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Can't find {names[0]}.")


# ---------- Step 1: load the scenarios (same as Phase I) ----------
with np.load(find_file("scenarios_d393.npz"), allow_pickle=False) as bundle:
    tickers = bundle["tickers"].tolist()
    annual_net = bundle["returns"].prod(axis=1) - 1.0          # (393, 1000)
with open(find_file("scenarios_d393_metadata.json", "scenario_metadata_d393.json")) as f:
    sector_of = json.load(f)["sectors"]
sectors = np.array([sector_of[t] for t in tickers])
index_of = {t: i for i, t in enumerate(tickers)}


# ---------- Step 2: Phase I heuristics (copied from Phase I so this file runs on its own) ----------
def equal_weight_on_best(scores, k):
    w = np.zeros(len(scores))
    w[np.argsort(scores)[::-1][:k]] = 1.0 / k
    return w


def top_k_by_mean(k):
    return equal_weight_on_best(annual_net.mean(axis=1), k)


def top_k_by_sharpe(k):
    return equal_weight_on_best(annual_net.mean(axis=1) / annual_net.std(axis=1, ddof=1), k)


def sector_balanced_sharpe(k):
    sharpe = annual_net.mean(axis=1) / annual_net.std(axis=1, ddof=1)
    within_rank = pd.Series(sharpe).groupby(sectors).rank(ascending=False).to_numpy()
    order = np.lexsort((-sharpe, within_rank))
    w = np.zeros(len(sharpe))
    w[order[:k]] = 1.0 / k
    return w


# ---------- Step 3: turn the AMPL holdings into weight vectors ----------
results = pd.read_csv(find_file("cardinality_results.csv"))
holdings = pd.read_csv(find_file("cardinality_holdings.csv"))
holdings["ticker"] = holdings["ticker"].astype(str).str.strip("'\"")


def model_weights(model, k):
    w = np.zeros(len(tickers))
    rows = holdings[(holdings["model"] == model) & (holdings["k"] == k)]
    for t, x in zip(rows["ticker"], rows["weight"]):
        w[index_of[t]] = x
    return w / w.sum()          # rescale away tiny rounding so weights sum to exactly 1


# ---------- Step 4: score every portfolio the same way ----------
def score(w):
    port = w @ annual_net
    shares = pd.Series(w, index=sectors).groupby(level=0).sum()
    shares = shares[shares > 1e-9]
    return {"mean_return": port.mean(), "std_dev": port.std(ddof=1),
            "sharpe": port.mean() / port.std(ddof=1),
            "n_assets": int((w > 1e-6).sum()), "sectors_held": len(shares),
            "largest_sector": shares.idxmax(), "largest_sector_share": shares.max()}, shares


rows, sector_rows = [], []
for k in K_VALUES:
    candidates = []
    for model, name in [(1, "Model 1 (optimized weights)"), (2, "Model 2 (equal weights)")]:
        info = results[(results["model"] == model) & (results["k"] == k)]
        if info.empty or info["status"].iloc[0] not in ("solved", "limit"):
            print(f"  Skipping {name}, k = {k}: no solution in cardinality_results.csv")
            continue
        r = info.iloc[0]
        candidates.append((name, model_weights(model, k),
                           {"gap": r["gap"], "solve_time_s": r["solve_time"], "timed_out": int(r["timed_out"])}))
    candidates += [("Top-k mean (Phase I)", top_k_by_mean(k), {}),
                   ("Top-k Sharpe (Phase I)", top_k_by_sharpe(k), {}),
                   ("Sector-balanced Sharpe (Phase I)", sector_balanced_sharpe(k), {})]

    for name, w, extra in candidates:
        metrics, shares = score(w)
        rows.append({"k": k, "strategy": name, **metrics, **extra})
        sector_rows.append({"k": k, "strategy": name, **shares.to_dict()})

table = pd.DataFrame(rows)
sector_table = pd.DataFrame(sector_rows).fillna(0.0)
table.to_csv(os.path.join(OUTPUT_DIR, "Task3_comparison.csv"), index=False)
sector_table.to_csv(os.path.join(OUTPUT_DIR, "Task3_sectors.csv"), index=False)


# ---------- Step 5: print a readable summary ----------
pd.set_option("display.width", 200)
print(f"\nTarget return used by both models: R = {results['R_target'].iloc[0]:.4f}\n")
show = table[["k", "strategy", "mean_return", "std_dev", "sharpe", "sectors_held",
              "largest_sector", "largest_sector_share", "gap", "solve_time_s", "timed_out"]]
print(show.round(4).to_string(index=False))

print("\nStd dev by k (lower = less risk):")
print(table.pivot(index="k", columns="strategy", values="std_dev").round(4).to_string())


def pct_change(new, old):
    return (new - old) / old


print("\nHow much do the models reduce risk?")
for k in K_VALUES:
    sub = table[table["k"] == k].set_index("strategy")["std_dev"]
    if "Model 2 (equal weights)" in sub and "Model 1 (optimized weights)" in sub:
        print(f"  k = {k:>2}: Model 2 vs top-k Sharpe: {pct_change(sub['Model 2 (equal weights)'], sub['Top-k Sharpe (Phase I)']):+.1%}   "
              f"Model 1 vs Model 2: {pct_change(sub['Model 1 (optimized weights)'], sub['Model 2 (equal weights)']):+.1%}")
print("  (Note: the heuristics are NOT forced to earn R, so compare their mean_return too.)")
print(f"\nSaved outputs/Task3_comparison.csv and outputs/Task3_sectors.csv")