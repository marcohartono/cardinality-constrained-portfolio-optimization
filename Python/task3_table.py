"""IEMS 313 Phase II - Task 3 report table (k, strategy, sectors, std dev, gap, time) from outputs/Task3_comparison.csv."""
import os, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = pd.read_csv(os.path.join(ROOT, "outputs", "Task3_comparison.csv"))
t = t[~t.strategy.str.startswith("Sector-balanced")]
out = pd.DataFrame({
    "k": t.k, "strategy": t.strategy.str.replace(" (Phase I)", "", regex=False),
    "exp_return_%": (100 * t.mean_return).round(1), "std_dev_%": (100 * t.std_dev).round(2),
    "sharpe": t.sharpe.round(2), "sectors_held": t.sectors_held,
    "largest_sector": t.largest_sector + " " + (100 * t.largest_sector_share).round(0).astype(int).astype(str) + "%",
    "gap_%": (100 * t.gap).round(2), "time_s": t.solve_time_s.round(1),
    "timed_out": t.timed_out.map({0.0: "no", 1.0: "yes"})})
path = os.path.join(ROOT, "outputs", "Task3_cardinality_table.csv"); out.to_csv(path, index=False)
print(out.to_string(index=False))
