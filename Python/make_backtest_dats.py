"""
IEMS 313 Phase II - Task 4 (and Task 5): build one AMPL data file per rebalancing date.

For each rebalancing date tau (last trading day of 2007 ... 2024):
  1. get that date's oracle scenarios (annual net returns, 393 stocks x n scenarios)
       - "default" reuses the Phase I scenario cache if it can find it (no oracle needed)
       - other settings call the oracle and save their own cache
  2. compute mu and Sigma exactly like Find_Data.py
  3. write backtest_dats/<CONFIG>/<date>.dat   (ASSETS, mu, Sigma)
Also writes backtest_dats/<CONFIG>/dates.dat and backtest_config.run (tells the .run files which CONFIG to use).

Run from the project root, e.g.
       /usr/local/bin/python3 Python/make_backtest_dats.py              (default settings, same as Phase I)
       /usr/local/bin/python3 Python/make_backtest_dats.py student_t    (Task 5 sensitivity runs)
       /usr/local/bin/python3 Python/make_backtest_dats.py n250
       /usr/local/bin/python3 Python/make_backtest_dats.py n2000
"""
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ----- Oracle settings for each configuration (Task 5 changes ONE thing at a time) -----
# Phase I defaults: lognormal, 1000 scenarios, 2-year lookback, seed 123.
# !! Check the asset-oracle README for the exact Student-t names (distribution string and
#    the upside clip quantile argument) and edit the "student_t" line if they differ.
BASE = dict(d=393, horizon=252, n_scenarios=1000, lookback_years=2.0, distribution="lognormal", seed=123)
CONFIGS = {
    "default":   {},
    "student_t": {"distribution": "student_t", "upside_clip_quantile": 0.99},
    "n250":      {"n_scenarios": 250},
    "n2000":     {"n_scenarios": 2000},
}

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "default"
if CONFIG not in CONFIGS:
    raise SystemExit(f"Unknown config '{CONFIG}'. Choose one of: {', '.join(CONFIGS)}")
SETTINGS = {**BASE, **CONFIGS[CONFIG]}

# Folders to search: this script's folder and up to 3 folders above it (Phase I files live higher up)
SEARCH_FOLDERS = [HERE]
for _ in range(3):
    SEARCH_FOLDERS.append(os.path.dirname(SEARCH_FOLDERS[-1]))


def find_file(name):
    """Return the first file with this name, searching nearby folders first."""
    for folder in SEARCH_FOLDERS:
        hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True)
                if "backtest_cache" not in h and "backtest_dats" not in h]
        if hits:
            print(f"  Using {hits[0]}")
            return hits[0]
    raise FileNotFoundError(f"Can't find {name} in {SEARCH_FOLDERS[-1]} or below.")


def find_folder(name):
    """Return the first folder with this name (e.g. the Phase I scenario_cache)."""
    for folder in SEARCH_FOLDERS:
        hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if os.path.isdir(h)]
        if hits:
            return hits[0]
    return None


# The AMPL files (.mod/.run) live in AMPL_DIR; the backtest data must go there so AMPL can find it
AMPL_DIR = os.path.dirname(find_file("model1.mod"))
CACHE_DIR = os.path.join(AMPL_DIR, "backtest_cache", CONFIG)
DAT_DIR = os.path.join(AMPL_DIR, "backtest_dats", CONFIG)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DAT_DIR, exist_ok=True)
print(f"  Writing backtest files next to model1.mod: {AMPL_DIR}")


# ---------- Rebalancing dates: same convention as Phase I ----------
prices = pd.read_csv(find_file("sp393_prices.csv"), index_col=0, parse_dates=True).sort_index()
last_day = prices.groupby(prices.index.year).apply(lambda df: df.index.max())
REBALANCE_DATES = [last_day[y] for y in range(2007, 2025)]

phase1_cache = find_folder("scenario_cache") if CONFIG == "default" else None
if CONFIG == "default":
    print("Phase I scenario cache:", phase1_cache or "not found (will call the oracle)")

oracle = None  # only created if we actually need to generate scenarios


def scenarios_at(tau):
    """Annual net returns (stocks x scenarios) and tickers for date tau, using the caches."""
    name = f"{tau.date()}.npz"
    mine = os.path.join(CACHE_DIR, name)
    if not os.path.exists(mine) and phase1_cache and os.path.exists(os.path.join(phase1_cache, name)):
        shutil.copy(os.path.join(phase1_cache, name), mine)          # reuse Phase I scenarios
    if os.path.exists(mine):
        with np.load(mine, allow_pickle=False) as f:
            return f["annual_net"], f["tickers"].tolist()

    global oracle
    if oracle is None:
        from asset_oracle import ReturnScenarioOracle
        universe = pd.read_csv(find_file("curated_universe_393.csv"))
        oracle = ReturnScenarioOracle(prices, sectors=dict(zip(universe["ticker"], universe["sector"])),
                                      universe=universe)
    print(f"  generating scenarios for {tau.date()} with {SETTINGS} (slow)...")
    result = oracle.generate(historical_today=str(tau.date()), **SETTINGS)
    annual = result.returns.prod(axis=1) - 1.0
    tick = list(result.tickers) if hasattr(result, "tickers") else list(result.metadata["fit"]["tickers"])
    np.savez(mine, annual_net=annual, tickers=np.array(tick))
    return annual, tick


def write_dat(path, tickers, mu, Sigma):
    """Same AMPL format as Find_Data.py."""
    names = [f"'{t}'" for t in tickers]
    with open(path, "w") as f:
        f.write("set ASSETS :=\n")
        for i in range(0, len(names), 10):
            f.write("  " + " ".join(names[i:i + 10]) + "\n")
        f.write(";\n\nparam mu :=\n")
        for name, m in zip(names, mu):
            f.write(f"  {name} {m:.10g}\n")
        f.write(";\n\nparam Sigma :\n  " + " ".join(names) + " :=\n")
        for name, row in zip(names, Sigma):
            f.write(f"  {name} " + " ".join(f"{v:.10g}" for v in row) + "\n")
        f.write(";\n")


print(f"Config '{CONFIG}': {SETTINGS}")
for tau in REBALANCE_DATES:
    annual, tick = scenarios_at(tau)
    mu = annual.mean(axis=1)
    Sigma = np.cov(annual, ddof=1)
    Sigma = (Sigma + Sigma.T) / 2
    smallest = np.linalg.eigvalsh(Sigma).min()
    write_dat(os.path.join(DAT_DIR, f"{tau.date()}.dat"), tick, mu, Sigma)
    print(f"  {tau.date()}: {annual.shape[0]} stocks x {annual.shape[1]} scenarios, "
          f"smallest eigenvalue {smallest:.2e}{'  <-- NOT PSD!' if smallest < -1e-10 else ''}")

with open(os.path.join(DAT_DIR, "dates.dat"), "w") as f:
    f.write("set DATES := " + " ".join(f"'{tau.date()}'" for tau in REBALANCE_DATES) + ";\n")
with open(os.path.join(AMPL_DIR, "backtest_config.run"), "w") as f:
    f.write(f"param CONFIG symbolic := '{CONFIG}';\n")
print(f"\nWrote {len(REBALANCE_DATES)} data files to backtest_dats/{CONFIG}/")
print(f"backtest_config.run now points the .run files at '{CONFIG}'")