"""
IEMS 313 Phase II - Task 4: evaluate the backtest with REAL prices.

Reads (from the AMPL folder):
    bt_results_model1_<CONFIG>.csv, bt_weights_model1_<CONFIG>.csv   (from backtest_model1.run)
    bt_results_model2_<CONFIG>.csv, bt_weights_model2_<CONFIG>.csv   (from backtest_model2.run)
    backtest_cache/<CONFIG>/*.npz  (the scenarios, used to rebuild the Phase I heuristics)
and sp393_prices.csv (Phase I).

For every strategy and every year: realized return = sum of weight * (price at end / price at tau - 1),
exactly like Phase I PartB.py. Stocks are matched by ticker.

Writes to outputs/backtest_<CONFIG>/:
    summary.csv        mean, std dev, Sharpe, worst year, final wealth of $1 (Task 4 / deliverable d)
    yearly_returns.csv one row per year, one column per strategy
    crisis_years.csv   2008, 2020 and 2022 returns
    solve_stats.csv    timeouts, average gap and solve time per model configuration (Task 6)
    wealth.png         cumulative wealth of $1, with the crisis years shaded

Run from the project root:  /usr/local/bin/python3 Python/backtest_eval.py
                          (Task 5):   /usr/local/bin/python3 Python/backtest_eval.py student_t
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "default"
HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_FOLDERS = [HERE]
for _ in range(3):
    SEARCH_FOLDERS.append(os.path.dirname(SEARCH_FOLDERS[-1]))

# Phase I heuristics to compare against (Task 4 needs equal weight + at least one more)
HEURISTIC_K = [5, 10, 20]        # top-k Sharpe at the same k values as the models
LOW_RISK_DROP = 0.25             # our Phase I low-risk strategy
CRISIS_YEARS = [2008, 2020, 2022]
LOG_SCALE = False                # True = log scale on the wealth plot


def find_file(name):
    for folder in SEARCH_FOLDERS:
        hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if "outputs" not in h]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Can't find {name}.")


AMPL_DIR = os.path.dirname(find_file("model1.mod"))
OUT_DIR = os.path.join(os.path.dirname(HERE) if os.path.basename(HERE) == "Python" else HERE,
                       "outputs", f"backtest_{CONFIG}")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Prices and dates (same convention as Phase I) ----------
prices = pd.read_csv(find_file("sp393_prices.csv"), index_col=0, parse_dates=True).sort_index()
last_day = prices.groupby(prices.index.year).apply(lambda df: df.index.max())
REBALANCE_DATES = [last_day[y] for y in range(2007, 2025)]
END_DATES = [last_day[y] for y in range(2008, 2026)]


def realized_return(w, tau, end):
    """Same as Phase I: drop stocks with no price, rescale, then sum weight * stock return."""
    tick = list(w.index)
    p_start, p_end = prices.loc[tau, tick], prices.loc[end, tick]
    stock_returns = p_end / p_start - 1.0
    tradable = p_start.notna() & p_end.notna()
    if not tradable[w > 0].all():
        w = w.where(tradable, 0.0)
        w = w / w.sum()
    return float((w * stock_returns.fillna(0.0)).sum())


def metrics(r):
    wealth = (1 + r).cumprod()
    return {"mean_return": r.mean(), "std_dev": r.std(ddof=1), "realized_sharpe": r.mean() / r.std(ddof=1),
            "worst_year": r.min(), "worst_year_ending": int(r.idxmin()), "final_wealth_of_$1": wealth.iloc[-1]}


yearly = {}   # strategy label -> Series of realized returns indexed by holding year (2008 ... 2025)
years = [end.year for end in END_DATES]

# ---------- Optimization models ----------
results, weights = [], []
for model in (1, 2):
    try:
        results.append(pd.read_csv(os.path.join(AMPL_DIR, f"bt_results_model{model}_{CONFIG}.csv")))
        weights.append(pd.read_csv(os.path.join(AMPL_DIR, f"bt_weights_model{model}_{CONFIG}.csv")))
    except FileNotFoundError:
        print(f"  Model {model}: no backtest files for '{CONFIG}' yet (run backtest_model{model}.run). Skipping.")
results = pd.concat(results) if results else pd.DataFrame()
weights = pd.concat(weights) if weights else pd.DataFrame()
if not weights.empty:
    weights["ticker"] = weights["ticker"].astype(str).str.strip("'\"")
    weights["date"] = weights["date"].astype(str).str.strip("'\"")
    results["date"] = results["date"].astype(str).str.strip("'\"")

for (model, k, c), grp in (weights.groupby(["model", "k", "c"]) if not weights.empty else []):
    label = f"Model {model} (k={k}, c={c:g})"
    rets = []
    for tau, end in zip(REBALANCE_DATES, END_DATES):
        w = grp[grp["date"] == str(tau.date())].set_index("ticker")["weight"]
        if w.empty:
            print(f"  WARNING: {label} has no solution for {tau.date()} - left out of the summary")
            rets = None
            break
        rets.append(realized_return(w / w.sum(), tau, end))
    if rets is not None:
        yearly[label] = pd.Series(rets, index=years)

# ---------- Phase I heuristics, rebuilt from the same scenarios ----------
cache = os.path.join(AMPL_DIR, "backtest_cache", CONFIG)
heur_rets = {"Equal weight (Phase I)": [], f"Low-risk drop {LOW_RISK_DROP:.0%} (Phase I)": []}
heur_rets.update({f"Top-k Sharpe k={k} (Phase I)": [] for k in HEURISTIC_K})
for tau, end in zip(REBALANCE_DATES, END_DATES):
    with np.load(os.path.join(cache, f"{tau.date()}.npz"), allow_pickle=False) as f:
        annual, tick = f["annual_net"], f["tickers"].tolist()
    mean, std = annual.mean(axis=1), annual.std(axis=1, ddof=1)
    ew = pd.Series(1.0 / len(tick), index=tick)
    keep = std <= np.quantile(std, 1 - LOW_RISK_DROP)
    heur_rets["Equal weight (Phase I)"].append(realized_return(ew, tau, end))
    heur_rets[f"Low-risk drop {LOW_RISK_DROP:.0%} (Phase I)"].append(
        realized_return(pd.Series(keep / keep.sum(), index=tick), tau, end))
    for k in HEURISTIC_K:
        w = np.zeros(len(tick))
        w[np.argsort(mean / std)[::-1][:k]] = 1.0 / k
        heur_rets[f"Top-k Sharpe k={k} (Phase I)"].append(realized_return(pd.Series(w, index=tick), tau, end))
for label, rets in heur_rets.items():
    yearly[label] = pd.Series(rets, index=years)

# ---------- Tables ----------
yearly_table = pd.DataFrame(yearly)
yearly_table.index.name = "year"
summary = pd.DataFrame({label: metrics(r) for label, r in yearly.items()}).T
summary.index.name = "strategy"
summary = summary.sort_values("realized_sharpe", ascending=False)
crisis = yearly_table.loc[[y for y in CRISIS_YEARS if y in yearly_table.index]].T

solve_stats = pd.DataFrame()
if not results.empty:
    solve_stats = (results.groupby(["model", "k", "c"])
                   .agg(solves=("status", "size"),
                        timed_out=("timed_out", "sum"),
                        no_solution=("status", lambda s: (~s.isin(["solved", "limit"])).sum()),
                        avg_gap=("gap", "mean"), max_gap=("gap", "max"),
                        avg_time_s=("solve_time", "mean"), max_time_s=("solve_time", "max"))
                   .reset_index())

summary.to_csv(os.path.join(OUT_DIR, "summary.csv"))
yearly_table.to_csv(os.path.join(OUT_DIR, "yearly_returns.csv"))
crisis.to_csv(os.path.join(OUT_DIR, "crisis_years.csv"))
solve_stats.to_csv(os.path.join(OUT_DIR, "solve_stats.csv"), index=False)

pd.set_option("display.width", 220)
print(f"\nBACKTEST SUMMARY ({CONFIG}), best realized Sharpe first:")
print(summary.astype({"worst_year_ending": int}).round(4).to_string())
print("\nCrisis years (realized annual return):")
print(crisis.round(4).to_string())
if not solve_stats.empty:
    print("\nSolve statistics (Task 6):")
    print(solve_stats.round(4).to_string(index=False))

# ---------- Wealth plot ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5"})
wealth = (1 + yearly_table).cumprod()
wealth.loc[2007] = 1.0
wealth = wealth.sort_index()

highlight = {}
for model in (1, 2):
    best = [s for s in summary.index if s.startswith(f"Model {model}")]
    if best:
        highlight[best[0]] = "#2a78d6" if model == 1 else "#1baf7a"     # best realized Sharpe per model
highlight["Equal weight (Phase I)"] = "#3d3d3a"
highlight[f"Low-risk drop {LOW_RISK_DROP:.0%} (Phase I)"] = "#eda100"
best_topk = "Top-k Sharpe k=5 (Phase I)"   # most final wealth, but the worst Sharpe and 2008 loss
highlight[best_topk] = "#e34948"

fig, ax = plt.subplots(figsize=(11, 6))
for y in CRISIS_YEARS:
    ax.axvspan(y - 1, y, color="#f0f0ee", zorder=0)
for col in wealth.columns:
    if col not in highlight:
        ax.plot(wealth.index, wealth[col], color="#c9c9c4", linewidth=0.8, zorder=1)
for col, color in highlight.items():
    ax.plot(wealth.index, wealth[col], color=color, linewidth=2.2, zorder=3,
            label=f"{col}: ${wealth[col].iloc[-1]:.2f}")
if LOG_SCALE:
    ax.set_yscale("log")
ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
ax.set_xticks(range(2007, 2026, 2))
ax.set_xlabel("Year (end of)")
ax.set_ylabel("Wealth of $1 Invested at End of 2007")
ax.set_title(f"Backtest Cumulative Wealth, 2008–2025 (Grey: Other Model Settings; Shaded: {', '.join(map(str, CRISIS_YEARS))})")
ax.legend(loc="upper left", frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "wealth.png"), dpi=150)
print(f"\nSaved everything to {OUT_DIR}")