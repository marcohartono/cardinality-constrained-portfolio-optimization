"""
IEMS 313 Phase II - Task 2 reference curve: continuous Markowitz frontier (k = d = 393, no cardinality).

Reads AMPL/insample.dat (same mu and Sigma as the AMPL models) and solves
    min x'Sigma x  s.t. sum x = 1, mu'x >= R, x >= 0
for a grid of R from R_mv to max(mu), plus R = 0.197081 (the Task 3 target).
Pure convex QP, so it solves to optimality (gap 0). Uses the open-source Clarabel QP solver (pip install clarabel).
Writes outputs/Task2_continuous_frontier.csv
"""
import os, re
import numpy as np, pandas as pd
import clarabel
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
txt = open(os.path.join(ROOT, "AMPL", "insample.dat")).read()
mu = np.array([float(v) for v in re.search(r"param mu :=(.*?);", txt, re.S).group(1).split()[1::2]])
vals = re.search(r"param Sigma :(.*?):=(.*?);", txt, re.S).group(2).split()
d = len(mu)
S = np.array([float(v) for i, v in enumerate(vals) if i % (d + 1) != 0]).reshape(d, d)

def solve(R):
    """min x'Sx s.t. 1'x = 1, mu'x >= R (skipped if R is None), x >= 0."""
    P = sparse.csc_matrix(2 * S); q = np.zeros(d)
    A = [np.ones((1, d)), -np.eye(d)]; b = [1.0, *np.zeros(d)]; cones = [clarabel.ZeroConeT(1)]
    nonneg = d
    if R is not None:
        A.insert(1, -mu.reshape(1, -1)); b.insert(1, -R); nonneg += 1
    cones.append(clarabel.NonnegativeConeT(nonneg))
    st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_rel = 1e-10; st.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(P, q, sparse.csc_matrix(np.vstack(A)), np.array(b), cones, st).solve()
    w = np.maximum(np.array(sol.x), 0); w /= w.sum()
    return w, sol

w, sol = solve(None); R_mv = float(mu @ w)
print(f"check vs AMPL minvar.dat: R_mv = {R_mv:.8f}, sd_mv = {np.sqrt(w @ S @ w):.8f}")
grid = sorted(set(list(R_mv + (0.999 * mu.max() - R_mv) * np.linspace(0, 1, 40) ** 1.5) + [0.197081]))
rows = []
for R in grid:
    w, sol = solve(R)
    rows.append(dict(R_target=R, R_achieved=float(mu @ w), std_dev=float(np.sqrt(w @ S @ w)),
                     n_held=int((w > 1e-6).sum()), solve_time=sol.solve_time, status=str(sol.status)))
out = os.path.join(ROOT, "outputs", "Task2_continuous_frontier.csv")
pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out)
print(pd.DataFrame(rows).iloc[[0, 1, -1]].to_string())
print(pd.DataFrame(rows).query('abs(R_target-0.197081)<1e-6').to_string())
