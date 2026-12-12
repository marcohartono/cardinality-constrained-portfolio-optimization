"""
IEMS 313 Phase II - Task 2 figure: in-sample frontiers for models (1) and (2), k = 3, 5, 10, 20,
with the continuous Markowitz frontier (k = 393) and the Phase I heuristics.

Reads  frontier_results.csv               (Efficiency.run)
       outputs/Task2_heuristics.csv       (Phase I points, scored on the same mu / Sigma)
       outputs/Task2_continuous_frontier.csv (continuous_frontier.py)
       AMPL/minvar.dat
Writes outputs/Task2_frontier_with_heuristics.png (left: full range, right: low-risk zoom)
"""
import os
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e1e0d9"
K_COLORS = {3: "#2a78d6", 5: "#eb6834", 10: "#1baf7a", 20: "#6250d6"}   # validated categorical slots
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

front = pd.read_csv(os.path.join(ROOT, "AMPL", "frontier_results.csv"))
front = front[front.status.isin(["solved", "limit"])].sort_values(["model", "k", "std_dev"])
heur = pd.read_csv(os.path.join(OUT, "Task2_heuristics.csv"))
cont = pd.read_csv(os.path.join(OUT, "Task2_continuous_frontier.csv")).sort_values("std_dev")
mv = dict(l.replace("param", "").replace(";", "").split(":=") for l in open(os.path.join(ROOT, "AMPL", "minvar.dat")))
R_mv, sd_mv = float(mv[" R_mv "]), float(mv[" sd_mv "])

# hand-placed labels for the zoom panel: (text, dx, dy, ha) in points
LABELS = {("Equal weight", "393"): ("Equal weight (all 393)", 7, 0, "left"),
          ("Low-risk", "drop 25%"): ("Low-risk, drop 25%", 6, 0, "left"),
          ("Low-risk", "drop 50%"): ("drop 50%", 6, 0, "left"),
          ("Low-risk", "drop 75%"): ("drop 75%", 0, -9, "center"),
          ("Top-k Sharpe", "k=3"): ("S3 = B3", 0, -9, "center"),
          ("Sector-balanced", "k=5"): ("B5", 0, -9, "center"),
          ("Top-k Sharpe", "k=5"): ("S5", 6, 0, "left"),
          ("Top-k Sharpe", "k=20"): ("S20", 0, -9, "center"),
          ("Top-k Sharpe", "k=10"): ("S10", 0, 8, "center"),
          ("Sector-balanced", "k=10"): ("B10", 2, -9, "center"),
          ("Sector-balanced", "k=20"): ("B20", -6, 0, "right")}

H_STYLE = {"Equal weight": ("*", 11), "Low-risk": ("v", 7), "Top-k mean": ("D", 6),
           "Top-k Sharpe": ("^", 7), "Sector-balanced": ("P", 7)}


def draw(ax, xmax, ymax, label_heur):
    ax.plot(cont.std_dev, cont.R_achieved, color="#9a998f", lw=2, zorder=1)
    for (model, k), g in front.groupby(["model", "k"]):
        g = g[(g.std_dev <= xmax * 1.05)]
        c = K_COLORS[k]; ls = "-" if model == 1 else (0, (4, 2))
        mk = "o" if model == 1 else "s"
        ax.plot(g.std_dev, g.R_achieved, ls=ls, color=c, lw=1.6, zorder=3)
        ok, lim = g[g.timed_out == 0], g[g.timed_out == 1]
        ax.scatter(ok.std_dev, ok.R_achieved, marker=mk, s=22, color=c, edgecolor="white", lw=0.8, zorder=4)
        ax.scatter(lim.std_dev, lim.R_achieved, marker=mk, s=34, facecolor="white", edgecolor=c, lw=1.4, zorder=5)
    ax.scatter([sd_mv], [R_mv], marker="X", s=60, color=INK, edgecolor="white", lw=0.8, zorder=6)
    for _, h in heur.iterrows():
        if h.std_dev > xmax or h.mean_return > ymax:
            continue
        mk, s = H_STYLE[h.strategy]
        ax.scatter(h.std_dev, h.mean_return, marker=mk, s=s ** 2, color="#3d3d3a", edgecolor="white", lw=0.8, zorder=6)
        key = (h.strategy, h.setting)
        if label_heur and key in LABELS:
            txt, dx, dy, ha = LABELS[key]
            ax.annotate(txt, (h.std_dev, h.mean_return), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7, color=INK, ha=ha, va="center", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0.08 if xmax < 1 else 0, xmax); ax.set_ylim(0.0 if ymax < 1 else 0, ymax)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Portfolio standard deviation (annual)"); ax.set_ylabel("Expected annual net return")


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
draw(a1, 2.05, 1.8, label_heur=False); a1.set_title("Full range", loc="left", fontsize=10, color=INK)
draw(a2, 0.33, 0.70, label_heur=True); a2.set_title("Zoom: low-risk region (std dev ≤ 33%)", loc="left", fontsize=10, color=INK)
a2.text(0.98, 0.04, "Phase I tags: Sk = Top-k by Sharpe, Bk = sector-balanced Sharpe (k stocks).\nTop-k by mean lies outside this window (see left panel).",
         transform=a2.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED)
a1.add_patch(plt.Rectangle((0.08, 0), 0.25, 0.70, fill=False, ec=MUTED, lw=1, ls=":", zorder=7))
a1.annotate("zoom →", (0.33, 0.70), xytext=(4, 4), textcoords="offset points", fontsize=7, color=MUTED)

leg = [Line2D([], [], color=K_COLORS[k], lw=2.5, label=f"k = {k}") for k in K_COLORS]
leg += [Line2D([], [], color="#9a998f", lw=2, label="Continuous, k = 393"),
        Line2D([], [], color=INK, lw=1.6, marker="o", ms=5, label="Model (1) optimized weights"),
        Line2D([], [], color=INK, lw=1.6, ls=(0, (4, 2)), marker="s", ms=5, label="Model (2) equal weights"),
        Line2D([], [], color=INK, lw=0, marker="o", ms=6, mfc="white", mew=1.4, label="Hit 60 s limit (gap > 1%)"),
        Line2D([], [], color=INK, lw=0, marker="X", ms=8, label="Min-variance (R_mv)")]
leg += [Line2D([], [], color="#3d3d3a", lw=0, marker=m, ms=s * 0.8, label=f"Phase I: {n}") for n, (m, s) in H_STYLE.items()]
fig.legend(handles=leg, loc="lower center", ncol=7, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.07))
fig.suptitle("In-sample efficient frontiers, models (1) and (2), with Phase I heuristics", x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 1))
path = os.path.join(OUT, "Task2_frontier_with_heuristics.png")
fig.savefig(path, dpi=220, bbox_inches="tight"); print("wrote", path)
