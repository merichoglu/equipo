"""Exact simplex solvers for per-state surrogate maximisation (Theorems 1 & 3).

max_{pi in simplex} sum_a p_a psi(r_a, Ahat_a, tau),  r_a = pi_a / p_a.

Note on PPO-clip: for a fixed sign of Ahat each per-action term is CONCAVE in r
(Ahat>0: Ahat*min(r,1+eps); Ahat<0: Ahat*max(r,1-eps)), so the simplex problem is a
separable concave piecewise-linear program.  We solve it EXACTLY by greedy
water-filling over linear segments (sorted by slope), which is the exact LP optimum
(no solver tolerance).  scipy linprog / random search are used only as cross-checks.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

METHODS = ("ppo_clip", "spo", "bipo_chi2", "bipo_kl")


def tau_of(p, A):
    """Shift-independent scale tau = sqrt(sum_a p_a A_a^2) from centered advantages."""
    p = np.asarray(p, float)
    A = np.asarray(A, float)
    return float(np.sqrt(np.sum(p * A**2)))


def psi(method, r, Ah, eps, tau=None):
    r = np.asarray(r, float)
    Ah = np.asarray(Ah, float)
    if method == "ppo_clip":
        return np.minimum(r * Ah, np.clip(r, 1 - eps, 1 + eps) * Ah)
    if method == "spo":
        return r * Ah - np.abs(Ah) / (2 * eps) * (r - 1) ** 2
    if method == "bipo_chi2":
        return r * Ah - tau / (2 * eps) * (r - 1) ** 2
    if method == "bipo_kl":
        with np.errstate(divide="ignore", invalid="ignore"):
            rl = np.where(r > 0, r * np.log(np.where(r > 0, r, 1.0)), 0.0)
        return r * Ah - tau / eps * (rl - r + 1)
    raise ValueError(method)


def objective(method, r, p, Ah, eps, tau=None):
    return float(np.sum(np.asarray(p) * psi(method, r, Ah, eps, tau)))


# ---------------------------------------------------------------- PPO-clip (exact)
def solve_ppo_clip(p, Ah, eps):
    """Exact global maximiser via greedy fill of concave piecewise-linear segments.

    Work in pi-units (mass).  Segments per action a: (slope, length_in_pi, action).
    Ahat>0 : slope Ahat on r in [0,1+eps], then slope 0 (infinite).
    Ahat<0 : slope 0 on r in [0,1-eps], then slope Ahat (infinite).
    Ahat=0 : slope 0 (infinite).
    """
    p = np.asarray(p, float)
    Ah = np.asarray(Ah, float)
    segs = []  # (-slope, is_infinite, idx, length)
    for a, (pa, x) in enumerate(zip(p, Ah)):
        if x > 0:
            segs.append((-x, 0, a, pa * (1 + eps)))
            segs.append((0.0, 1, a, np.inf))
        elif x < 0:
            segs.append((0.0, 0, a, pa * (1 - eps)))
            segs.append((-x, 1, a, np.inf))  # slope x<0 -> key -x>0
        else:
            segs.append((0.0, 1, a, np.inf))
    # sort: higher slope first (key=-slope ascending); finite before infinite at ties
    segs.sort(key=lambda s: (s[0], s[1]))
    pi = np.zeros_like(p)
    budget = 1.0
    for _, _, a, ln in segs:
        take = min(budget, ln)
        pi[a] += take
        budget -= take
        if budget <= 1e-16:
            break
    return pi / p


def ppo_lp_crosscheck(p, Ah, eps):
    """scipy linprog epigraph LP (tolerance ~1e-7) for cross-checking the greedy value."""
    from scipy.optimize import linprog

    K = len(p)
    c = np.concatenate([np.zeros(K), -p])
    A_ub = np.hstack([-np.diag(Ah), np.eye(K)])
    b_ub = np.zeros(K)
    cap = np.where(Ah > 0, Ah * (1 + eps), np.where(Ah < 0, Ah * (1 - eps), 0.0))
    bounds = [(0, None)] * K + [(None, float(cp)) for cp in cap]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.concatenate([p, np.zeros(K)])[None],
                  b_eq=[1.0], bounds=bounds, method="highs")
    return -res.fun, res.x[:K]


# ---------------------------------------------------------------- quadratic KKT
def _kkt_quadratic(p, Ah, eps, scale):
    """r_a = max(0, 1 + eps (Ah_a - mu)/s_a); find mu with sum p r = 1. scale: array s_a (0 allowed)."""
    p = np.asarray(p, float)
    Ah = np.asarray(Ah, float)
    s = np.asarray(scale, float)
    nz = s > 1e-14
    if not nz.any():
        return np.ones_like(p)

    def rr(mu):
        r = np.zeros_like(p)
        r[nz] = np.maximum(0.0, 1 + eps * (Ah[nz] - mu) / s[nz])
        return r

    def S(mu):
        return float(np.sum(p * rr(mu))) - 1.0

    if (~nz).any():  # zero-scale actions (flat objective): absorb surplus mass only when mu = 0
        if S(0.0) < 0:
            r = rr(0.0)
            r[~nz] = -S(0.0) / p[~nz].sum()
            return r
        lo = max(0.0, Ah[nz].min())
    else:
        lo = Ah.min()
    hi = float(np.max(Ah[nz] + s[nz] / eps))
    lo = min(lo, hi)
    if S(lo) <= 0:
        mu = lo
    else:
        mu = brentq(S, lo, hi, xtol=1e-15, rtol=8.9e-16, maxiter=1000)
    r = rr(mu)
    return r / np.sum(p * r)


def solve_spo(p, Ah, eps):
    return _kkt_quadratic(p, Ah, eps, np.abs(Ah))


def solve_bipo_chi2(p, Ah, eps, tau):
    return _kkt_quadratic(p, Ah, eps, np.full(len(p), float(tau)))


def solve_bipo_kl(p, Ah, eps, tau):
    z = eps / tau * np.asarray(Ah, float)
    z = z - z.max()
    w = np.exp(z)
    return w / np.sum(np.asarray(p) * w)


def solve(method, p, Ah, eps, tau=None):
    """Return ratio vector r* = pi*/p."""
    if method == "ppo_clip":
        return solve_ppo_clip(p, Ah, eps)
    if method == "spo":
        return solve_spo(p, Ah, eps)
    if tau is None:
        raise ValueError("tau required")
    if method == "bipo_chi2":
        return solve_bipo_chi2(p, Ah, eps, tau)
    if method == "bipo_kl":
        return solve_bipo_kl(p, Ah, eps, tau)
    raise ValueError(method)


def numeric_crosscheck(method, p, Ah, eps, tau=None, n_random=2000, seed=0):
    """Independent check: SLSQP multistart + random Dirichlet search must not beat the solver.
    Returns (solver_value, best_other_value)."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    K = len(p)
    r_star = solve(method, p, Ah, eps, tau)
    v_star = objective(method, r_star, p, Ah, eps, tau)
    best = -np.inf
    f = lambda pi: -objective(method, pi / p, p, Ah, eps, tau)
    starts = [p.copy()] + [rng.dirichlet(np.ones(K)) for _ in range(5)]
    for x0 in starts:
        res = minimize(f, x0, method="SLSQP", bounds=[(0, 1)] * K,
                       constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                       options={"maxiter": 300, "ftol": 1e-14})
        pi = np.clip(res.x, 0, None)
        pi /= pi.sum()
        best = max(best, -f(pi))
    for _ in range(n_random):
        pi = rng.dirichlet(np.ones(K) * rng.choice([0.2, 1, 5]))
        best = max(best, -f(pi))
    return v_star, best
