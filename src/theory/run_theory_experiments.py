"""Generate all theory artifacts in results/theory/."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import gae_leakage as gl
from . import symbolic_checks as sc
from .simplex_solvers import METHODS, solve, tau_of

KS = [3, 4, 8, 16, 32, 64, 128]
EPSS = [0.1, 0.2]
DBS = np.linspace(-15, 15, 121)
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "theory")


def make_A(K, seed=None):
    rng = np.random.default_rng(K if seed is None else seed)
    p = np.full(K, 1.0 / K)
    A = rng.normal(size=K)
    A = A - np.sum(p * A)
    return p, A


def solve_all(p, A, db, eps):
    tau = tau_of(p, A)
    return {m: solve(m, p, A + db, eps, tau) for m in METHODS}


def simplex_sweep():
    data, summary = [], {}
    for K in KS:
        p, A = make_A(K)
        order = np.argsort(-A)
        top, sec, third = order[0], order[1], order[2]
        for eps in EPSS:
            base = solve_all(p, A, 0.0, eps)
            rows = []
            for db in DBS:
                rs = solve_all(p, A, db, eps)
                row = dict(db=float(db), regime=("I" if db < -A.max() else "III" if db > -A.min() else "mixed"))
                for m, r in rs.items():
                    row[m] = dict(r_top=float(r[top]), r_2=float(r[sec]), r_3=float(r[third]),
                                  r_min=float(r.min()), n_zero=int((r < 1e-12).sum()),
                                  l1_vs_db0=float(np.sum(p * np.abs(r - base[m]))))
                rows.append(row)
            data.append(dict(K=K, eps=eps, A_max=float(A.max()), A_min=float(A.min()),
                             A_sorted3=[float(A[order[i]]) for i in range(3)], rows=rows))
            reg1 = [r for r in rows if r["regime"] == "I"]
            reg3 = [r for r in rows if r["regime"] == "III"]
            pred = 1 + (K - 1) * eps
            # mixed regime II: top action Ahat>0 while rank-3 action (A>0) has Ahat<0
            reg2 = [r for r in rows if (A[top] + r["db"] > 0) and (A[third] + r["db"] < 0) and A[third] > 0]
            key = f"K={K},eps={eps}"
            summary[key] = dict(
                regimeI_n=len(reg1), regimeI_ppo_pred=pred,
                regimeI_ppo_max_abs_err=max((abs(r["ppo_clip"]["r_top"] - pred) for r in reg1), default=None),
                regimeII_n=len(reg2),
                regimeII_ppo_r3_max_abs_err_vs_1m_eps=max((abs(r["ppo_clip"]["r_3"] - (1 - eps)) for r in reg2), default=None),
                regimeIII_n=len(reg3),
                regimeIII_ppo_min_n_zero=min((r["ppo_clip"]["n_zero"] for r in reg3), default=None),
                regimeIII_ppo_r_min_max=max((r["ppo_clip"]["r_min"] for r in reg3), default=None),
            )
    return data, summary


def spo_paralysis():
    out = []
    for K in KS:
        p, A = make_A(K)
        for eps in EPSS:
            top = int(np.argmax(A))
            pred = 1 + (K - 1) * eps
            near = []
            for d in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
                r = solve("spo", p, A + (-A.max() - d), eps)
                near.append(dict(delta=d, r_top=float(r[top]), pred_ppo=pred))
            far = []
            for db in (-10, -100, -1e3, -1e4, -1e5, -1e6):
                r = solve("spo", p, A + db, eps)
                far.append(dict(db=db, r_top_minus1=float(r[top] - 1),
                                abs_db_times=float(abs(db) * (r[top] - 1))))
            out.append(dict(K=K, eps=eps, near_boundary=near, far=far))
    return out


def invariance():
    out = {}
    dbs = np.linspace(-100, 100, 201)
    for K in KS:
        p, A = make_A(K)
        rng = np.random.default_rng(100 + K)
        pn = rng.dirichlet(np.ones(K))
        An = rng.normal(size=K)
        An -= np.sum(pn * An)
        for eps in EPSS:
            e = {}
            for m in ("bipo_chi2", "bipo_kl"):
                worst = 0.0
                for (pp, AA) in ((p, A), (pn, An)):
                    tau = tau_of(pp, AA)
                    pi0 = pp * solve(m, pp, AA, eps, tau)
                    for db in dbs:
                        pid = pp * solve(m, pp, AA + db, eps, tau)
                        worst = max(worst, float(np.abs(pid - pi0).sum()))
                e[m] = worst
            out[f"K={K},eps={eps}"] = e
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    dump = lambda name, obj: json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1)
    data, summary = simplex_sweep()
    inv = invariance()
    par = spo_paralysis()
    dump("simplex_sweeps.json", dict(sweeps=data, summary=summary, invariance_max_L1=inv,
                                     spo_paralysis=par,
                                     max_invariance_violation=max(max(v.values()) for v in inv.values())))
    print("simplex done", time.time() - t0)
    nd = sc.noise_drift_sweep(0.2)
    nd["symbolic"] = dict(
        pbrs_finite_H1_to_10=[sc.pbrs_gae_finite(H) for H in range(1, 11)],
        pbrs_infinite=sc.pbrs_gae_infinite(),
        mixed_partials=sc.mixed_partial_verdicts(),
        shift_difference=sc.shift_invariance_symbolic())
    dump("noise_drift_sweeps.json", nd)
    print("symbolic done", time.time() - t0, nd["max_abs_err_vs_quad"])
    mdp = gl.GridMDP()
    rows = gl.gradient_sweep(mdp)
    ident = gl.leakage_identity_check(mdp)
    opt = gl.optimisation_sweep(mdp)
    dump("gae_leakage_sweeps.json", dict(
        gamma=mdp.gamma, J_star=float(mdp.rho0 @ mdp.v_star),
        J_uniform=mdp.quantities(np.full((mdp.S, 4), .25))["J"],
        identities=ident, gradient_sweep=rows, optimisation=opt))
    print("gae done", time.time() - t0)


if __name__ == "__main__":
    main()
