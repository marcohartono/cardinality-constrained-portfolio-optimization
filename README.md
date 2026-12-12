# Cardinality-Constrained Portfolio Optimization

**A class project for IEMS 313 – Foundations of Optimization (Phase II of the course project)**

Mean–variance portfolio selection over **393 S&P 500 stocks**, with a hard limit on how many stocks the portfolio may hold. The project compares two mixed-integer quadratic programs (MIQPs) solved in AMPL + Gurobi, with simple rule-based heuristics from the course's Phase I as baselines. It evaluates them in-sample and in an **18-year out-of-sample backtest (2008–2025)** that covers the 2008, 2020 and 2022 drawdowns.

![Efficient frontiers](outputs/Task2_frontier_with_heuristics.png)

---

## Highlights

- At the same expected return as the equal-weight portfolio (19.7%), a **10-stock optimized portfolio cuts risk from 18.2% to 10.8%**, roughly 40% less volatility with 2.5% of the stocks.
- **Equal-weight cardinality (Model 2) is as good as optimized weights in practice.** It comes within 0.5 pp of Model 1's risk, solves in about 1 s instead of hitting the 60 s limit, and never timed out in its 162 backtest solves.
- **Out of sample, Model 2 (k = 10, c = 1) halved the crash losses.** In 2008 it lost −11.9%, against −32.8% for equal weight and −37.4% for top-10 by Sharpe, and it ranked 2nd of 23 strategies by realized Sharpe (0.93).
- **Robustness is mixed:** under different scenario settings no single model setting stays on top, and plain equal weight remains a hard benchmark to beat on Sharpe.

---

## Problem

Given expected annual returns μ and covariance Σ for *d* = 393 stocks, choose weights *x* that minimize variance subject to a return target *R* and a cardinality limit of *k* stocks.

**Model 1: optimized weights (MIQP)**

$$
\min_{x,\,y}\; x^\top \Sigma x \quad \text{s.t.}\quad \mathbf 1^\top x = 1,\;\; \mu^\top x \ge R,\;\; \mathbf 1^\top y = k,\;\; 0 \le x_i \le y_i,\;\; y_i \in \{0,1\}
$$

**Model 2: equal weights (binary QP)**, where every chosen stock gets weight 1/*k*:

$$
\min_{y}\; \tfrac{1}{k^2}\, y^\top \Sigma y \quad \text{s.t.}\quad \tfrac{1}{k}\,\mu^\top y \ge R,\;\; \mathbf 1^\top y = k,\;\; y_i \in \{0,1\}
$$

In the backtest the target is set relative to the minimum-variance portfolio, **R = R_mv + c · sd_mv**, with c ∈ {0, 0.5, 1} running from most defensive to most aggressive.

## Data

- **Universe:** 393 curated S&P 500 stocks (course-provided `curated_universe_393.csv`, `sp393_prices.csv`).
- **Scenarios:** the course `asset_allocation_oracle` package generates annual return scenarios. The default settings are lognormal, 1,000 scenarios, a 2-year lookback and seed 123. μ and Σ are computed from the scenarios with an *S − 1* divisor.
- **Backtest:** rebalanced at the last trading day of each year from 2007 to 2024 (18 periods). Realized returns use actual prices.

- **Baselines (Phase I heuristics):** equal weight across all 393 stocks, low-risk (drop the riskiest 25%), and top-k by Sharpe ratio.

> The course data files and oracle package are not included in this repository.

---

## Results

### In-sample, at the same return target as equal weight (R = 19.7%)

| k | Model 1 std dev | Model 2 std dev | Model 1 solve | Model 2 solve | Sectors held (M1 / M2) |
|---|---|---|---|---|---|
| 3  | 13.96% | 14.12% | 42 s | 0.9 s | 3 / 3 |
| 5  | 12.18% | 12.51% | 60 s (limit, 18% gap) | 1.4 s | 4 / 5 |
| 10 | 10.76% | 11.16% | 60 s (limit, 9% gap) | 1.8 s | 7 / 8 |
| 20 | 10.06% | 10.53% | 9.8 s | 1.3 s | 8 / 8 |
| *Equal weight, all 393* | *18.18%* | | | | |

When the target is matched to the **Top-k Sharpe** heuristic's return, Model 1 lowers risk at every k. At k = 10 it falls from 22.3% to 20.1%, and at k = 20 from 24.6% to 19.0%.

### Out-of-sample backtest, 2008–2025

![Backtest wealth](outputs/backtest_default/wealth.png)

Default oracle settings (lognormal, 1,000 scenarios); top 6 of 23 strategies by realized Sharpe:

| Strategy | Mean return | Std dev | Sharpe | Worst year | $1 grows to |
|---|---|---|---|---|---|
| Model 2 (k=5, c=1)  | 12.7% | 13.4% | **0.95** | −10.3% (2023) | $7.60 |
| Model 2 (k=10, c=1) | 13.9% | 15.0% | 0.93 | −11.9% (2008) | $8.93 |
| Model 1 (k=5, c=0.5) | 15.3% | 17.0% | 0.90 | −11.9% (2022) | $10.95 |
| Model 1 (k=20, c=1) | 13.1% | 14.9% | 0.88 | −16.4% (2008) | $7.87 |
| Equal weight (Phase I) | 15.6% | 18.0% | 0.87 | −32.8% (2008) | $10.75 |
| Model 1 (k=10, c=1) | 13.1% | 15.3% | 0.86 | −17.7% (2022) | $7.82 |
| *Top-k Sharpe k=5 (Phase I)* | *18.9%* | *32.8%* | *0.58* | *−35.6% (2008)* | *$12.15* |

**Crisis years:**

| Strategy | 2008 | 2020 | 2022 |
|---|---|---|---|
| Model 2 (k=10, c=1) | −11.9% | +9.0% | −10.9% |
| Model 1 (k=10, c=1) | −10.0% | +3.8% | −17.7% |
| Equal weight | −32.8% | +14.1% | −7.3% |
| Top-k Sharpe k=10 | −37.4% | +10.5% | −31.5% |

The optimized portfolios trade some upside for much smaller drawdowns. The heuristics end with more wealth but suffer losses of 30% or more in 2008.

### Sensitivity to scenario settings (Task 5)

The backtest was rerun with one oracle setting changed at a time. Ranks are out of 23 strategies by realized Sharpe:

| Strategy | Lognormal, n=1000 | Student-t | n = 250 | n = 2000 |
|---|---|---|---|---|
| Model 2 (k=10, c=1) | 2 | 3 | 11 | 7 |
| Model 2 (k=5, c=1)  | 1 | 13 | 3 | 14 |
| Model 1 (k=10, c=1) | 6 | 6 | 12 | 2 |
| Equal weight | 5 | 1 | 2 | 3 |

k = 10 holds up better than k = 5 across settings. Equal weight is consistently near the top on Sharpe, but every setting gives it the worst 2008 drawdown.

### Solver behavior and warm starts (Task 6)

| | Solves | Timed out (30 s) | Avg gap | Avg time |
|---|---|---|---|---|
| Model 1 | 162 | 31 | 0.6–5.0% | 2–14 s |
| Model 2 | 162 | 0 | < 1% | < 1 s |

Model 2's equal-weight answer is always feasible for Model 1, so it was tried as a **warm start** for the 31 timed-out Model 1 solves. It did not help. The average gap went from 8.89% to 8.86%, and the final risk changed in only 3 of 31 cases, each by ≤ 0.1%. The bottleneck is proving the lower bound, not finding a good solution.

---

## Repository structure

```
.
├── AMPL/                        models, run scripts, solver results and logs
│   ├── Model1.mod               optimized-weight cardinality MIQP
│   ├── Model2.mod               equal-weight cardinality BQP
│   ├── Minimize_Var.run         min-variance portfolio → minvar.dat
│   ├── Efficiency.run           Task 2: frontiers → frontier_*.csv
│   ├── Correct_Stock_Hold.run   Task 3: R = equal-weight return → cardinality_*.csv
│   ├── Matched_Return.run       Task 3: R = top-k Sharpe return → matched_*.csv
│   ├── backtest_model1.run      Task 4/5: backtest → bt_results_*, bt_weights_*
│   ├── backtest_model2.run
│   ├── ShortcutAttempt.run      Task 6: warm starts
│   ├── ShortcutAttempt/         warm-start data files
│   └── insample.dat, minvar.dat, *_log.txt
├── Python/
│   ├── Find_Data.py             scenarios → μ, Σ (AMPL/insample.dat)
│   ├── continuous_frontier.py   unconstrained Markowitz frontier (Clarabel)
│   ├── plot_frontier.py, plot_frontier_phase2.py   Task 2 figures
│   ├── task3_compare.py, task3_table.py, Matched_Compare.py   Task 3 tables
│   ├── make_backtest_dats.py    per-year .dat files for each oracle config
│   ├── backtest_eval.py         realized returns, summary, wealth plot
│   ├── ShortcutAttempt.py, ShortcutAttempt_summary.py   Task 6
│   └── Combine.py               all tables → outputs/Phase2_all_results.xlsx
└── outputs/                     result tables (CSV/XLSX) and figures
    └── backtest_<config>/       summary, yearly returns, crisis years, solve stats, wealth.png
```

`AMPL/backtest_cache/` and `AMPL/backtest_dats/` (~380 MB of generated scenarios and data files) are git-ignored. `make_backtest_dats.py` rebuilds them.

## Reproducing

**Requirements:** Python 3.12, AMPL with Gurobi, and the course `asset_allocation_oracle` package.

```bash
pip install numpy pandas scipy matplotlib clarabel amplpy
```

```bash
# from the repository root; AMPL commands run inside AMPL/
python3 Python/Find_Data.py                 # μ, Σ → AMPL/insample.dat
python3 Python/continuous_frontier.py       # reference frontier
# In AMPL:  include Efficiency.run;  include Correct_Stock_Hold.run;  include Matched_Return.run;

python3 Python/make_backtest_dats.py        # default | student_t | n250 | n2000
# In AMPL:  include backtest_model1.run;  include backtest_model2.run;
python3 Python/backtest_eval.py             # → outputs/backtest_default/

python3 Python/ShortcutAttempt.py           # Task 6 warm starts
# In AMPL:  include ShortcutAttempt.run;
python3 Python/ShortcutAttempt_summary.py
```

The scripts search up to three parent folders of `Python/` for the course data files (`sp393_prices.csv`, the scenario cache).

Solver settings: Gurobi `mipgap = 0.01`, with a 60 s time limit in-sample and 30 s per solve in the backtest.

## Caveats

- μ and Σ are estimated from simulated scenarios, so in-sample risk is optimistic. Realized backtest volatility was about 15% against about 11% in-sample for the k = 10 portfolios.
- Prices are not dividend-adjusted.
- Transaction costs and taxes are ignored, and portfolios are rebalanced once a year.
- This is a course project, not investment advice.
