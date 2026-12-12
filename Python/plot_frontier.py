"""
IEMS 313 Phase II - Task 2: plot the in-sample efficient frontiers with the Phase I heuristics.

Reads frontier_results.csv (from efficiency.run), minvar.dat, and the Phase I scenario files.
Writes outputs/Task2_frontiers.png  (left: full range, right: zoomed in on the low-risk region)
       outputs/Task2_heuristics.csv (the Phase I points plotted)

Run:  /usr/local/bin/python3 plot_frontier.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(HERE), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_COLORS = {3: "#e34948", 5: "#eda100", 10: "#1baf7a", 20: "#2a78d6"}
ZOOM_MAX_STD = 0.30          # right panel shows std dev up to this value; change if needed

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8})


def find_file(*names):
    for folder in [HERE, os.path.dirname(HERE)]:
        for name in names:
            hits = [h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if "outputs" not in h]
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Can't find {names[0]}.")


# ---------- Load the frontier results ----------
front = pd.read_csv(find_file("frontier_results.csv"))
front = front[front["status"].isin(["solved", "limit"])].copy()
print(f"Frontier points with a solution: {len(front)} "
      f"({int(front['timed_out'].sum())} hit the time limit)")

minvar = {}
with open(find_file("minvar.dat")) as f:
    for line in f:
        name, value = line.replace("param", "").replace(";", "").split(":=")
        minvar[name.strip()] = float(value)

# ---------- Phase I heuristics, scored in-sample exactly as in Phase I ----------
with np.load(find_file("scenarios_d393.npz"), allow_pickle=False) as bundle:
    tickers = bundle["tickers"].tolist()
    annual_net = bundle["returns"].prod(axis=1) - 1.0
with open(find_file("scenarios_d393_metadata.json", "scenario_metadata_d393.json")) as f:
    sector_of = json.load(f)["sectors"]
sectors = np.array([sector_of[t] for t in tickers])

mean, std = annual_net.mean(axis=1), annual_net.std(axis=1, ddof=1)
sharpe = mean / std


def best_k(scores, k):
    w = np.zeros(len(scores))
    w[np.argsort(scores)[::-1][:k]] = 1.0 / k
    return w


def sector_balanced(k):
    within = pd.Series(sharpe).groupby(sectors).rank(ascending=False).to_numpy()
    w = np.zeros(len(sharpe))
    w[np.lexsort((-sharpe, within))[:k]] = 1.0 / k
    return w


def low_risk(drop):
    keep = std <= np.quantile(std, 1 - drop)
    return keep / keep.sum()


heuristics = [("Equal weight", "393", np.ones(len(mean)) / len(mean), "*")]
heuristics += [("Low-risk", f"drop {d:.0%}", low_risk(d), "P") for d in (0.25, 0.5, 0.75)]
for k in (3, 5, 10, 20):
    heuristics += [("Top-k mean", f"k={k}", best_k(mean, k), "^"),
                   ("Top-k Sharpe", f"k={k}", best_k(sharpe, k), "s"),
                   ("Sector-balanced", f"k={k}", sector_balanced(k), "D")]

h_rows = []
for name, setting, w, marker in heuristics:
    port = w @ annual_net
    h_rows.append({"strategy": name, "setting": setting, "mean_return": port.mean(),
                   "std_dev": port.std(ddof=1), "marker": marker})
h = pd.DataFrame(h_rows)
h.drop(columns="marker").to_csv(os.path.join(OUTPUT_DIR, "Task2_heuristics.csv"), index=False)


# ---------- Plot ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, zoom in zip(axes, [False, True]):
    for (model, k), grp in front.groupby(["model", "k"]):
        grp = grp.sort_values("R_achieved")
        style = "-" if model == 1 else "--"
        ax.plot(grp["std_dev"], grp["R_achieved"], style, color=K_COLORS.get(k, "grey"), linewidth=1.8)
        done = grp[grp["timed_out"] == 0]
        late = grp[grp["timed_out"] == 1]
        ax.scatter(done["std_dev"], done["R_achieved"], s=14, color=K_COLORS.get(k, "grey"))
        ax.scatter(late["std_dev"], late["R_achieved"], s=30, facecolors="white",
                   edgecolors=K_COLORS.get(k, "grey"), linewidths=1.2, zorder=3)

    for name, grp in h.groupby("strategy"):
        ax.scatter(grp["std_dev"], grp["mean_return"], marker=grp["marker"].iloc[0], s=55,
                   color="#3d3d3a", edgecolor="white", linewidth=0.6, zorder=4)
        if zoom:
            for _, r in grp.iterrows():
                if r["std_dev"] <= ZOOM_MAX_STD:
                    ax.annotate(r["setting"], (r["std_dev"], r["mean_return"]), fontsize=7,
                                xytext=(4, 3), textcoords="offset points", color="#3d3d3a")

    ax.scatter([minvar["sd_mv"]], [minvar["R_mv"]], marker="X", s=80, color="#6250d6", zorder=5)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Standard Deviation of Annual Net Return (Risk)")
    ax.set_ylabel("Expected Annual Net Return")
    if zoom:
        ax.set_xlim(0, ZOOM_MAX_STD)
        in_view = pd.concat([front.loc[front["std_dev"] <= ZOOM_MAX_STD, "R_achieved"],
                             h.loc[h["std_dev"] <= ZOOM_MAX_STD, "mean_return"]])
        ax.set_ylim(min(0, in_view.min() - 0.02), in_view.max() + 0.05)
        ax.set_title(f"Zoomed In: Standard Deviation up to {ZOOM_MAX_STD:.0%}")
    else:
        ax.set_title("Full Range")

legend = [Line2D([], [], color=c, linewidth=2, label=f"k = {k}") for k, c in K_COLORS.items()]
legend += [Line2D([], [], color="#3d3d3a", linestyle="-", label="Model 1 (optimized weights)"),
           Line2D([], [], color="#3d3d3a", linestyle="--", label="Model 2 (equal weights)"),
           Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#3d3d3a",
                  label="Hit time limit"),
           Line2D([], [], marker="X", linestyle="", color="#6250d6", markersize=8,
                  label="Min-variance (no k limit)")]
legend += [Line2D([], [], marker=m, linestyle="", color="#3d3d3a", markersize=7, label=f"{n} (Phase I)")
           for n, m in h.groupby("strategy")["marker"].first().items()]
fig.legend(handles=legend, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
fig.suptitle("In-Sample Efficient Frontiers With Phase I Heuristics", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Task2_frontiers.png"), dpi=150, bbox_inches="tight")
print("Saved outputs/Task2_frontiers.png and outputs/Task2_heuristics.csv")