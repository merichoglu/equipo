"""V2 Theoretical & Methodological Extensions resolving the 5 review gaps:

1. Finite-Step Softmax SGD/Adam Dynamics vs. LP Optima (finite_sgd_bridge.json)
2. Non-Smooth Cauchy Functional Characterization of Theorem 3 (nonsmooth_characterization.json)
3. Exact Conditional vs. Unconditional Variance Crossover in Theorem 4 & K=128 Geometry (rb_variance_regimes.json)
4. Bias Bound of Nearest-Neighbor State-Paired Variance Estimator tau_NN (nndiff_scale_theory.json)
5. Zero-Truncation-Bias Boundary-Corrected APRP (bc_aprp_theory.json)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from . import gae_leakage as gl
from .simplex_solvers import objective, solve, tau_of


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z_shift = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-15
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], 1e-30))))


# ---------------------------------------------------------------------------
# 1. Finite-Step Softmax SGD/Adam Dynamics vs. LP Optima (Gap 1.1)
# ---------------------------------------------------------------------------
def ppo_logit_grad_symbolic(K: int = 4) -> dict[str, Any]:
    """Symbolically verify the Finite-Epoch Softmax Logit Gradient Identity for K actions.

    Let pi = softmax(z), r_a = pi_a / pi_old_a. For a fixed active unclipped set A_act
    (and clipped constant terms), L_PPO = sum_{a in A_act} pi_a (A_a + db) + const.
    Verify grad_z L_PPO == pi * (1_act * A - (sum_{a in A_act} pi_a A_a) * 1)
                         + db * pi * (1_act - M_act * 1),
    and at Epoch 1 (A_act = all), the db coefficient vanishes identically.
    """
    z = sp.symbols(f"z0:{K}", real=True)
    A = sp.symbols(f"A0:{K}", real=True)
    db = sp.Symbol("db", real=True)
    exp_z = [sp.exp(zi) for zi in z]
    Z = sum(exp_z)
    pi = [ez / Z for ez in exp_z]

    # Example partial active set: actions 0..(K-2) active, action K-1 clipped
    act_mask = [1] * (K - 1) + [0]
    L_partial = sum(pi[a] * (A[a] + db) for a in range(K) if act_mask[a])
    M_act = sum(pi[a] for a in range(K) if act_mask[a])
    S_act_A = sum(pi[a] * A[a] for a in range(K) if act_mask[a])

    partial_errs = []
    for b in range(K):
        lhs = sp.diff(L_partial, z[b])
        rhs = pi[b] * (act_mask[b] * A[b] - S_act_A) + db * pi[b] * (act_mask[b] - M_act)
        partial_errs.append(sp.simplify(lhs - rhs) == 0)

    # Full active set (Epoch 1: r = 1 => A_act = A => M_act = 1)
    L_full = sum(pi[a] * (A[a] + db) for a in range(K))
    epoch1_db_free = []
    for b in range(K):
        g_full = sp.diff(L_full, z[b])
        epoch1_db_free.append(sp.simplify(sp.diff(g_full, db)) == 0)

    return {
        "K": K,
        "partial_active_identity_exact": all(partial_errs),
        "epoch1_full_active_db_invariant_exact": all(epoch1_db_free),
    }


def ppo_logit_grad_numeric_check(seed: int = 0, K: int = 16, eps: float = 0.2) -> dict[str, Any]:
    """Numerically verify the Finite-Epoch Softmax Logit Gradient Identity against finite differences."""
    rng = np.random.default_rng(seed)
    max_err = 0.0
    max_epoch1_db_diff = 0.0

    for trial in range(20):
        z_old = rng.normal(scale=0.5, size=K)
        pi_old = _softmax(z_old)
        A = rng.normal(size=K)
        A = A - np.sum(pi_old * A)

        # Epoch 1 check (z == z_old)
        g1_0 = _ppo_surrogate_logit_grad(z_old, pi_old, A, 0.0, eps)
        g1_p = _ppo_surrogate_logit_grad(z_old, pi_old, A, 5.0, eps)
        g1_m = _ppo_surrogate_logit_grad(z_old, pi_old, A, -5.0, eps)
        max_epoch1_db_diff = max(
            max_epoch1_db_diff,
            float(np.max(np.abs(g1_p - g1_0))),
            float(np.max(np.abs(g1_m - g1_0))),
        )

        # General z away from kinks
        z = z_old + rng.normal(scale=0.35, size=K)
        db = float(rng.choice([-5.0, 0.0, 5.0]))
        g_analytic = _ppo_surrogate_logit_grad(z, pi_old, A, db, eps)
        # Central finite difference of L_PPO
        h = 1e-6
        g_fd = np.zeros(K)
        for b in range(K):
            zp = z.copy()
            zm = z.copy()
            zp[b] += h
            zm[b] -= h
            Lp = objective("ppo_clip", _softmax(zp) / pi_old, pi_old, A + db, eps)
            Lm = objective("ppo_clip", _softmax(zm) / pi_old, pi_old, A + db, eps)
            g_fd[b] = (Lp - Lm) / (2 * h)
        max_err = max(max_err, float(np.max(np.abs(g_analytic - g_fd))))

    return {
        "max_analytic_vs_fd_err": max_err,
        "max_epoch1_db_drift": max_epoch1_db_diff,
    }


def _ppo_surrogate_logit_grad(
    z: np.ndarray, pi_old: np.ndarray, A: np.ndarray, db: float, eps: float
) -> np.ndarray:
    """Exact logit gradient (ascent direction) of per-state PPO-Clip surrogate."""
    pi = _softmax(z)
    r = pi / pi_old
    Ah = A + db
    act = ((Ah > 0) & (r < 1.0 + eps)) | ((Ah < 0) & (r > 1.0 - eps))
    act_f = act.astype(float)
    M_act = float(np.sum(pi * act_f))
    S_act_A = float(np.sum(pi * act_f * A))
    return pi * (act_f * A - S_act_A) + db * pi * (act_f - M_act)


def _spo_surrogate_logit_grad(
    z: np.ndarray, pi_old: np.ndarray, A: np.ndarray, db: float, eps: float
) -> np.ndarray:
    pi = _softmax(z)
    r = pi / pi_old
    Ah = A + db
    dpsi_dr = Ah - (np.abs(Ah) / eps) * (r - 1.0)
    # dL/dpi_a = dpsi_dr_a; grad_z L = pi * (dL/dpi - sum_b pi_b dL/dpi_b)
    return pi * (dpsi_dr - float(np.sum(pi * dpsi_dr)))


def _bipo_chi2_rb_logit_grad(
    z: np.ndarray, pi_old: np.ndarray, A: np.ndarray, db: float, eps: float, tau: float
) -> np.ndarray:
    pi = _softmax(z)
    r = pi / pi_old
    Ah = A + db
    dpsi_dr = Ah - (tau / eps) * (r - 1.0)
    return pi * (dpsi_dr - float(np.sum(pi * dpsi_dr)))


def _run_finite_optimizer(
    method: str,
    optimizer: str,
    E_pi: int,
    z_old: np.ndarray,
    pi_old: np.ndarray,
    A: np.ndarray,
    db: float,
    eps: float,
    tau: np.ndarray,
    features: np.ndarray | None = None,
    lr: float = 0.1,
    grad_clip: float = 0.5,
) -> np.ndarray:
    """Run E_pi steps of ascent on mean_s L_s(pi_s; A_s + db)."""
    S, K = z_old.shape
    if optimizer == "lowrank_adam":
        assert features is not None
        d = features.shape[1]
        # Fit initial W by least squares to match z_old as closely as possible
        W, *_ = np.linalg.lstsq(features, z_old, rcond=None)
        W = W.copy()  # (d, K)
        m = np.zeros_like(W)
        v = np.zeros_like(W)
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        for step in range(1, E_pi + 1):
            z = features @ W
            g_z = np.zeros_like(z)
            for s in range(S):
                if method == "ppo_clip":
                    g_z[s] = _ppo_surrogate_logit_grad(z[s], pi_old[s], A[s], db, eps)
                elif method == "spo":
                    g_z[s] = _spo_surrogate_logit_grad(z[s], pi_old[s], A[s], db, eps)
                elif method == "bipo_chi2_rb":
                    g_z[s] = _bipo_chi2_rb_logit_grad(z[s], pi_old[s], A[s], db, eps, float(tau[s]))
                else:
                    raise ValueError(method)
            g_W = (features.T @ g_z) / S
            gn = float(np.linalg.norm(g_W))
            if gn > grad_clip:
                g_W = g_W * (grad_clip / gn)
            m = beta1 * m + (1 - beta1) * g_W
            v = beta2 * v + (1 - beta2) * (g_W ** 2)
            m_hat = m / (1 - beta1 ** step)
            v_hat = v / (1 - beta2 ** step)
            W = W + lr * m_hat / (np.sqrt(v_hat) + adam_eps)
        return _softmax(features @ W)

    # Tabular logits
    z = z_old.copy()
    m = np.zeros_like(z)
    v = np.zeros_like(z)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    for step in range(1, E_pi + 1):
        g_z = np.zeros_like(z)
        for s in range(S):
            if method == "ppo_clip":
                g_z[s] = _ppo_surrogate_logit_grad(z[s], pi_old[s], A[s], db, eps)
            elif method == "spo":
                g_z[s] = _spo_surrogate_logit_grad(z[s], pi_old[s], A[s], db, eps)
            elif method == "bipo_chi2_rb":
                g_z[s] = _bipo_chi2_rb_logit_grad(z[s], pi_old[s], A[s], db, eps, float(tau[s]))
            else:
                raise ValueError(method)
        g_z = g_z / S
        if optimizer == "sgd":
            z = z + lr * g_z
        elif optimizer == "adam_clip":
            gn = float(np.linalg.norm(g_z))
            if gn > grad_clip:
                g_z = g_z * (grad_clip / gn)
            m = beta1 * m + (1 - beta1) * g_z
            v = beta2 * v + (1 - beta2) * (g_z ** 2)
            m_hat = m / (1 - beta1 ** step)
            v_hat = v / (1 - beta2 ** step)
            z = z + lr * m_hat / (np.sqrt(v_hat) + adam_eps)
        else:
            raise ValueError(optimizer)
    return _softmax(z)


def finite_sgd_bridge_experiment(
    S: int = 16, K: int = 32, eps: float = 0.2, seed: int = 42
) -> dict[str, Any]:
    """Simulate finite-step optimization (SGD, Adam+clip, Low-rank Adam+clip) vs. exact LP/simplex limits."""
    rng = np.random.default_rng(seed)
    z_old = rng.normal(scale=0.1, size=(S, K))
    pi_old = _softmax(z_old)
    A = rng.normal(size=(S, K))
    A = A - np.sum(pi_old * A, axis=1, keepdims=True)
    tau = np.array([tau_of(pi_old[s], A[s]) for s in range(S)])
    features = rng.normal(size=(S, 4))

    # Exact simplex limits (E_pi = inf)
    limits: dict[tuple[str, float], dict[str, Any]] = {}
    for method in ("ppo_clip", "spo", "bipo_chi2_rb"):
        solver_name = "bipo_chi2" if method == "bipo_chi2_rb" else method
        for db in (-5.0, 0.0, 5.0):
            pis = np.zeros((S, K))
            for s in range(S):
                r = solve(solver_name, pi_old[s], A[s] + db, eps, float(tau[s]))
                pis[s] = pi_old[s] * r
            ratios = pis / pi_old
            limits[(method, db)] = {
                "pi": pis,
                "max_ratio": float(np.max(ratios)),
                "mean_max_ratio": float(np.mean(np.max(ratios, axis=1))),
                "min_prob": float(np.min(pis)),
                "zero_prob_frac": float(np.mean(pis < 1e-12)),
            }

    epochs = [1, 2, 4, 8, 16, 32, 64, 256]
    opt_configs = [
        ("sgd", 2.0),
        ("adam_clip", 0.2),
        ("lowrank_adam", 0.2),
    ]
    rows = []
    for opt_name, lr in opt_configs:
        for method in ("ppo_clip", "spo", "bipo_chi2_rb"):
            for E_pi in epochs:
                pis_by_db = {}
                for db in (-5.0, 0.0, 5.0):
                    pis = _run_finite_optimizer(
                        method=method,
                        optimizer=opt_name,
                        E_pi=E_pi,
                        z_old=z_old,
                        pi_old=pi_old,
                        A=A,
                        db=db,
                        eps=eps,
                        tau=tau,
                        features=features,
                        lr=lr,
                        grad_clip=0.5,
                    )
                    pis_by_db[db] = pis

                for db in (-5.0, 0.0, 5.0):
                    pis = pis_by_db[db]
                    ratios = pis / pi_old
                    l1_shift = float(np.mean(np.sum(np.abs(pis - pis_by_db[0.0]), axis=1)))
                    kl_old = float(np.mean([_kl_div(pis[s], pi_old[s]) for s in range(S)]))
                    rows.append({
                        "optimizer": opt_name,
                        "method": method,
                        "E_pi": E_pi,
                        "db": db,
                        "max_ratio": float(np.max(ratios)),
                        "mean_max_ratio": float(np.mean(np.max(ratios, axis=1))),
                        "min_prob": float(np.min(pis)),
                        "kl_to_old": kl_old,
                        "l1_shift_from_db0": l1_shift,
                        "limit_max_ratio": limits[(method, db)]["max_ratio"],
                        "limit_min_prob": limits[(method, db)]["min_prob"],
                    })

    return {
        "S": S,
        "K": K,
        "eps": eps,
        "lp_corner_bound": 1.0 + (K - 1) * eps,
        "symbolic_identity": ppo_logit_grad_symbolic(K=4),
        "numeric_identity": ppo_logit_grad_numeric_check(seed=seed, K=16, eps=eps),
        "limits": {
            f"{m}_db{db}": {k: v for k, v in val.items() if k != "pi"}
            for (m, db), val in limits.items()
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Non-Smooth Cauchy Functional Characterization of Theorem 3 (Gap 1.2)
# ---------------------------------------------------------------------------
def psi_extended(method: str, r: np.ndarray, Ah: np.ndarray, eps: float, tau: float, delta_huber: float = 0.1) -> np.ndarray:
    """Evaluate smooth and non-smooth surrogates psi(r, Ahat, tau)."""
    r = np.asarray(r, float)
    Ah = np.asarray(Ah, float)
    if method in ("ppo_clip", "spo", "bipo_chi2", "bipo_kl"):
        from .simplex_solvers import psi
        return psi(method, r, Ah, eps, tau)
    if method == "bipo_l1_nonsmooth":
        # Non-smooth decoupled L1 BIPO: kinked at r = 1
        return r * Ah - (tau / eps) * np.abs(r - 1.0)
    if method == "bipo_huber_nonsmooth":
        # C^1 but not C^2 decoupled Huber BIPO
        u = np.abs(r - 1.0)
        huber = np.where(u <= delta_huber, 0.5 * u ** 2 / delta_huber, u - 0.5 * delta_huber)
        return r * Ah - (tau / eps) * huber
    if method == "huber_coupled_clip":
        # Non-C^2 coupled Huber surrogate
        u = np.abs(r - 1.0)
        huber = np.where(u <= delta_huber, 0.5 * u ** 2 / delta_huber, u - 0.5 * delta_huber)
        return r * Ah - (np.abs(Ah) / eps) * huber
    raise ValueError(method)


def nonsmooth_cauchy_experiment(seed: int = 7, eps: float = 0.2) -> dict[str, Any]:
    """Verify the non-smooth finite-difference Cauchy characterization of Theorem 3.

    Tests both smooth (bipo_chi2, bipo_kl) and non-smooth/non-C2 (bipo_l1_nonsmooth,
    bipo_huber_nonsmooth, ppo_clip, spo, huber_coupled_clip) surrogates.
    """
    rng = np.random.default_rng(seed)
    methods = [
        "bipo_chi2",
        "bipo_kl",
        "bipo_l1_nonsmooth",
        "bipo_huber_nonsmooth",
        "ppo_clip",
        "spo",
        "huber_coupled_clip",
    ]
    K = 4
    p_old = np.array([0.2, 0.3, 0.25, 0.25])
    A = np.array([1.2, -0.4, -0.5, -0.3])
    A = A - np.sum(p_old * A)
    tau = tau_of(p_old, A)

    # Sample interior simplex points for invariance check
    pis = rng.dirichlet(np.ones(K) * 2.0, size=60)
    dbs = [-3.5, -0.7, 1.5, 4.0]

    results = {}
    for m in methods:
        # 1. Simplex invariance residual: max_{pi, pi', db} |sum_a p_a (g(r_a) - g(r'_a))|
        max_simplex_res = 0.0
        for db in dbs:
            vals = []
            for pi in pis:
                r = pi / p_old
                g = psi_extended(m, r, A + db, eps, tau) - psi_extended(m, r, A, eps, tau)
                vals.append(float(np.sum(p_old * g)))
            max_simplex_res = max(max_simplex_res, float(np.max(vals) - np.min(vals)))

        # 2. Finite-difference quotient constancy: [g(r1+h, A1, db) - g(r1, A1, db)] / h
        # across varied (r1, A1, h)
        r1_grid = [0.4, 0.85, 1.0, 1.15, 1.8]
        h_grid = [0.05, 0.2, 0.5]
        A1_grid = [-1.5, -0.2, 0.3, 1.4]
        db_test = 2.5
        fd_quotients = []
        for r1 in r1_grid:
            for h in h_grid:
                for A1 in A1_grid:
                    g_hi = float(psi_extended(m, np.array([r1 + h]), np.array([A1 + db_test]), eps, tau)[0]
                                 - psi_extended(m, np.array([r1 + h]), np.array([A1]), eps, tau)[0])
                    g_lo = float(psi_extended(m, np.array([r1]), np.array([A1 + db_test]), eps, tau)[0]
                                 - psi_extended(m, np.array([r1]), np.array([A1]), eps, tau)[0])
                    fd_quotients.append((g_hi - g_lo) / h)
        fd_spread = float(np.max(fd_quotients) - np.min(fd_quotients))

        # 3. Cauchy additivity residual: |alpha(db1 + db2) - alpha(db1) - alpha(db2)|
        def alpha_est(db_val: float) -> float:
            g_hi = float(psi_extended(m, np.array([1.3]), np.array([0.4 + db_val]), eps, tau)[0]
                         - psi_extended(m, np.array([1.3]), np.array([0.4]), eps, tau)[0])
            g_lo = float(psi_extended(m, np.array([0.7]), np.array([0.4 + db_val]), eps, tau)[0]
                         - psi_extended(m, np.array([0.7]), np.array([0.4]), eps, tau)[0])
            return (g_hi - g_lo) / 0.6

        cauchy_res = abs(alpha_est(1.2 + 2.3) - alpha_est(1.2) - alpha_est(2.3))

        results[m] = {
            "is_smooth_c2": m in ("bipo_chi2", "bipo_kl"),
            "is_decoupled": m in ("bipo_chi2", "bipo_kl", "bipo_l1_nonsmooth", "bipo_huber_nonsmooth"),
            "max_simplex_invariance_residual": max_simplex_res,
            "fd_quotient_spread": fd_spread,
            "cauchy_additivity_residual": float(cauchy_res),
            "baseline_invariant": max_simplex_res < 1e-10,
        }

    return {
        "eps": eps,
        "K": K,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 3. Exact Conditional vs. Unconditional Variance Crossover (Gaps 1.3 & 3.3)
# ---------------------------------------------------------------------------
def rb_variance_regimes_experiment(eps: float = 0.2, seed: int = 11) -> dict[str, Any]:
    """Compute exact Tr Cov(g_sample) vs. Tr Cov(g_RB) across (db, sigma_noise, K),
    and analyze the K=128 ratio geometry (Gap 3.3).
    """
    rng = np.random.default_rng(seed)

    def compute_covariances(K: int, db: float, sigma_noise: float, step_alpha: float = 0.4) -> dict[str, float]:
        p = np.full(K, 1.0 / K)
        # Deterministic centered advantages with one strong positive action and spread
        A = rng.normal(size=K)
        A = A - np.sum(p * A)
        tau = tau_of(p, A)
        # Policy stepped along positive A
        theta = step_alpha * A
        pi = _softmax(theta)
        r = pi / p

        # Z_a = r_a (e_a - pi) in R^K; W_a = -(tau/eps) (r_a - 1) Z_a
        eye_K = np.eye(K)
        Z = r[:, None] * (eye_K - pi[None, :])  # (K, K)
        W = -(tau / eps) * (r - 1.0)[:, None] * Z  # (K, K)

        # Trace of Cov_{a~p}(V_a) = sum_a p_a ||V_a - E[V]||^2
        def tr_cov(V: np.ndarray) -> float:
            mean_V = np.sum(p[:, None] * V, axis=0, keepdims=True)
            diff = V - mean_V
            return float(np.sum(p * np.sum(diff ** 2, axis=1)))

        def tr_cross_cov(U: np.ndarray, V: np.ndarray) -> float:
            mu_U = np.sum(p[:, None] * U, axis=0, keepdims=True)
            mu_V = np.sum(p[:, None] * V, axis=0, keepdims=True)
            return float(np.sum(p * np.sum((U - mu_U) * (V - mu_V), axis=1)))

        AZ = (A + db)[:, None] * Z
        noise_var_tr = (sigma_noise ** 2) * float(np.sum(p * np.sum(Z ** 2, axis=1)))

        tr_rb = tr_cov(AZ) + noise_var_tr
        tr_W = tr_cov(W)
        tr_cross_A = tr_cross_cov(A[:, None] * Z, W)
        tr_E_ZW = tr_cross_cov(Z, W)  # since E[Z] = 0
        tr_sample = tr_cov(AZ + W) + noise_var_tr

        # Identity check: tr_sample - tr_rb == tr_W + 2*tr_cross_A + 2*db*tr_E_ZW
        identity_err = abs((tr_sample - tr_rb) - (tr_W + 2.0 * tr_cross_A + 2.0 * db * tr_E_ZW))

        return {
            "tr_cov_sample": tr_sample,
            "tr_cov_rb": tr_rb,
            "ratio_sample_over_rb": tr_sample / max(tr_rb, 1e-30),
            "tr_cov_W": tr_W,
            "two_sym_cov_AZ_W": 2.0 * tr_cross_A,
            "two_db_E_ZW": 2.0 * db * tr_E_ZW,
            "identity_err": identity_err,
        }

    # Regime A: noiseless aligned (db=0, sigma=0) where sample can be slightly < RB
    # Regime B: negative shift / noisy / large-K where sample >> RB
    sweep_rows = []
    for K in (8, 32, 128):
        # Reset rng per K for reproducibility
        rng = np.random.default_rng(seed + K)
        for db in (-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0):
            for sigma in (0.0, 0.5, 1.5, 3.0):
                res = compute_covariances(K, db, sigma, step_alpha=0.5)
                sweep_rows.append({"K": K, "db": db, "sigma_noise": sigma, **res})

    # Also test a sharper aligned step for db=0, sigma=0 to highlight the reviewer's crossover
    rng = np.random.default_rng(seed + 999)
    noiseless_aligned_crossover = []
    for K in (8, 32, 128):
        for alpha in (0.2, 0.5, 1.0):
            res = compute_covariances(K, 0.0, 0.0, step_alpha=alpha)
            noiseless_aligned_crossover.append({"K": K, "step_alpha": alpha, **res})

    # Gap 3.3: K=128 ratio geometry with 1-hot gap Delta
    K_geo = 128
    p_geo = np.full(K_geo, 1.0 / K_geo)
    Delta = 1.0
    A_geo = np.full(K_geo, -Delta / K_geo)
    A_geo[0] = Delta * (1.0 - 1.0 / K_geo)
    tau_geo = tau_of(p_geo, A_geo)  # ~ Delta / sqrt(K)
    r_kl = solve("bipo_kl", p_geo, A_geo, eps, tau_geo)
    pi_kl = p_geo * r_kl
    r_chi2 = solve("bipo_chi2", p_geo, A_geo, eps, tau_geo)
    pi_chi2 = p_geo * r_chi2

    geometry_128 = {
        "K": K_geo,
        "eps": eps,
        "Delta": Delta,
        "tau": float(tau_geo),
        "normalized_top_adv": float(A_geo[0] / tau_geo),
        "sqrt_K": float(np.sqrt(K_geo)),
        "bipo_kl_top_prob": float(pi_kl[0]),
        "bipo_kl_top_ratio": float(r_kl[0]),
        "bipo_kl_div": _kl_div(pi_kl, p_geo),
        "bipo_chi2_top_prob": float(pi_chi2[0]),
        "bipo_chi2_top_ratio": float(r_chi2[0]),
        "bipo_chi2_kl_div": _kl_div(pi_chi2, p_geo),
    }

    return {
        "eps": eps,
        "sweep_rows": sweep_rows,
        "noiseless_aligned_crossover": noiseless_aligned_crossover,
        "geometry_k128": geometry_128,
    }


# ---------------------------------------------------------------------------
# 4. Nearest-Neighbor State-Paired Variance Estimator tau_NN (Gap 2.1)
# ---------------------------------------------------------------------------
def estimate_tau_nn(states: np.ndarray, advantages: np.ndarray) -> float:
    """Compute tau_NN = sqrt( (1 / 2B) sum_i (A_i - A_{j(i)})^2 ) where j(i) = argmin_{j != i} ||s_i - s_j||_2."""
    states = np.asarray(states, float)
    advantages = np.asarray(advantages, float)
    B = len(advantages)
    # Pairwise squared distances
    sq_norms = np.sum(states ** 2, axis=1, keepdims=True)
    dist2 = sq_norms + sq_norms.T - 2.0 * (states @ states.T)
    np.fill_diagonal(dist2, np.inf)
    nn_idx = np.argmin(dist2, axis=1)
    diffs = advantages - advantages[nn_idx]
    return float(np.sqrt(0.5 * np.mean(diffs ** 2)))


def nndiff_scale_theory_experiment(seed: int = 123) -> dict[str, Any]:
    """Verify tau_NN bias bound O(B^{-2/d}) under massive L-Lipschitz state offsets and exact equivariance."""
    rng = np.random.default_rng(seed)
    tau_star = 1.0
    offset_amp = 100.0
    dims = [1, 3, 10]
    batch_sizes = [64, 256, 512, 2048]
    n_trials = 25

    rows = []
    slopes = {}
    for d in dims:
        w = rng.normal(size=d)
        w = w / np.linalg.norm(w)
        lip_bias_by_B = []
        for B in batch_sizes:
            tau_nn_vals = []
            batch_std_vals = []
            lip_bias_vals = []
            for _ in range(n_trials):
                s = rng.uniform(-np.pi, np.pi, size=(B, d))
                A_true = rng.normal(0.0, tau_star, size=B)
                delta_b = offset_amp * np.sin(s @ w)
                A_obs = A_true + delta_b
                tau_nn_vals.append(estimate_tau_nn(s, A_obs))
                batch_std_vals.append(float(np.std(A_obs)))
                # Exact deterministic Lipschitz bias term: (1 / 2B) sum_i (db(s_i) - db(s_{j(i)}))^2
                lip_bias_vals.append(estimate_tau_nn(s, delta_b) ** 2)

            mean_tau_nn = float(np.mean(tau_nn_vals))
            mean_lip_bias = float(np.mean(lip_bias_vals))
            rel_err_nn = abs(mean_tau_nn - tau_star) / tau_star
            mean_batch_std = float(np.mean(batch_std_vals))
            rel_err_batch = abs(mean_batch_std - tau_star) / tau_star
            lip_bias_by_B.append(mean_lip_bias)

            rows.append({
                "d": d,
                "B": B,
                "tau_star": tau_star,
                "mean_tau_nn": mean_tau_nn,
                "rel_err_tau_nn": rel_err_nn,
                "mean_lipschitz_sq_bias": mean_lip_bias,
                "mean_batch_std": mean_batch_std,
                "rel_err_batch_std": rel_err_batch,
                "theoretical_rate_B_neg2_over_d": float(B ** (-2.0 / d)),
            })
        # Log-log slope of Lipschitz squared bias vs B
        log_B = np.log(batch_sizes)
        log_err = np.log(np.maximum(lip_bias_by_B, 1e-16))
        slope = float(np.polyfit(log_B, log_err, 1)[0])
        slopes[f"d={d}"] = {
            "empirical_log_slope": slope,
            "theoretical_slope": -2.0 / d,
        }

    # Exact positive homogeneity / equivariance check: tau_NN(c * A) == c * tau_NN(A)
    s_eq = rng.uniform(0.0, 1.0, size=(128, 3))
    A_eq = rng.normal(size=128) + 100.0 * np.sin(s_eq[:, 0])
    base_tau = estimate_tau_nn(s_eq, A_eq)
    equivariance_errs = {}
    for c in (0.1, 0.5, 2.5, 10.0, 100.0):
        scaled_tau = estimate_tau_nn(s_eq, c * A_eq)
        equivariance_errs[str(c)] = float(abs(scaled_tau - c * base_tau))

    return {
        "tau_star": tau_star,
        "offset_amplitude": offset_amp,
        "rows": rows,
        "scaling_slopes": slopes,
        "max_equivariance_err": max(equivariance_errs.values()),
        "equivariance_errs": equivariance_errs,
    }


# ---------------------------------------------------------------------------
# 5. Zero-Truncation-Bias Boundary-Corrected APRP (Gap 2.3)
# ---------------------------------------------------------------------------
def bc_aprp_symbolic_check(T: int = 4) -> dict[str, Any]:
    """Symbolically verify the Boundary-Corrected APRP identity for horizon T.

    Let G_t^raw(V_psi) = sum_{k=t}^{T-1} gamma^{k-t} (r_k + beta*(gamma*Phi_{k+1} - Phi_k))
                         + gamma^{T-t} V_psi(s_T).
    With V_psi = V^pi + c (arbitrary constant shift c) and eta* = -beta,
    using the Bellman expectation r_k + gamma V^pi_{k+1} - V^pi_k = 0:
      G_t^raw(V_psi) - V_psi(s_t) == -c*(1 - tau_t) + eta* * (Phi_t - tau_t * Phi_T),
    where tau_t = gamma^{T-t}.
    """
    gamma, beta, c = sp.symbols("gamma beta c", real=True)
    Phi = sp.symbols(f"Phi0:{T + 1}", real=True)
    V = sp.symbols(f"V0:{T + 1}", real=True)
    # In expectation under pi, E[r_k] = V_k - gamma * V_{k+1}
    r_exp = [V[k] - gamma * V[k + 1] for k in range(T)]
    V_psi = [V[k] + c for k in range(T + 1)]

    errs = []
    for t in range(T):
        tau_t = gamma ** (T - t)
        G_raw = sum((gamma ** (k - t)) * (r_exp[k] + beta * (gamma * Phi[k + 1] - Phi[k])) for k in range(t, T))
        G_raw += tau_t * V_psi[T]
        lhs = G_raw - V_psi[t]
        rhs = -c * (1 - tau_t) + (-beta) * (Phi[t] - tau_t * Phi[T])
        errs.append(sp.simplify(sp.expand(lhs - rhs)) == 0)

    return {
        "T": T,
        "all_t_exact_zero_truncation_bias": all(errs),
    }


def bc_aprp_numeric_experiment(beta: float = 25.0, seed: int = 0) -> dict[str, Any]:
    """Compare Boundary-Corrected APRP vs. naive APRP on GridMDP for T in {1, 2, 4, 8, 16, 32}."""
    mdp = gl.GridMDP()
    pi = gl.softmax(gl.deceptive_policy(mdp))
    q = mdp.quantities(pi)
    Ppi = q["Ppi"]
    gamma = mdp.gamma
    Phi = mdp.phi_euclid
    eta_star = -beta
    d = q["d"]

    # Expected unshaped reward per state under pi
    r_pi = (pi * mdp.R).sum(1)
    # Expected shaped reward per state under pi
    r_shaped_pi = r_pi + beta * (gamma * (Ppi @ Phi) - Phi)

    # Test under two wrong/lagging critics:
    # 1) Shifted oracle V_psi = V^pi + 5.0
    # 2) Lagging/scaled wrong critic V_psi = 0.4 * V^pi + 3.0 * feat[:, 1] - 5.0
    rng = np.random.default_rng(seed)
    critics = {
        "oracle_plus_const": q["V"] + 5.0,
        "lagging_wrong_critic": 0.4 * q["V"] + 3.0 * mdp.feat[:, 1] - 5.0 + 0.2 * rng.normal(size=mdp.S),
    }

    horizons = [1, 2, 4, 8, 16, 32]
    rows = []
    for cname, Vpsi in critics.items():
        for T in horizons:
            # Exact expected T-step return from t=0:
            # E[G_0^raw(Vpsi) | s_0=s] = sum_{k=0}^{T-1} gamma^k (Ppi^k r_shaped_pi)(s) + gamma^T (Ppi^T Vpsi)(s)
            G_exp = np.zeros(mdp.S)
            P_pow = np.eye(mdp.S)
            for k in range(T):
                G_exp += (gamma ** k) * (P_pow @ r_shaped_pi)
                P_pow = P_pow @ Ppi
            tau_0 = gamma ** T
            G_exp += tau_0 * (P_pow @ Vpsi)
            E_Phi_T = P_pow @ Phi

            y = G_exp - Vpsi  # Target: G_t^raw(V_psi) - V_psi(s_t)
            D = np.diag(d + 1e-12)

            # Naive APRP: regress y onto [1, Phi(s)]
            X_naive = np.column_stack([np.ones(mdp.S), Phi])
            coef_naive = np.linalg.solve(X_naive.T @ D @ X_naive + 1e-14 * np.eye(2), X_naive.T @ D @ y)
            eta_naive = float(coef_naive[1])

            # Boundary-Corrected APRP: regress y onto [1 - tau_0, Phi(s) - tau_0 * E[Phi(s_T)|s]]
            X_bc = np.column_stack([np.full(mdp.S, 1.0 - tau_0), Phi - tau_0 * E_Phi_T])
            coef_bc = np.linalg.solve(X_bc.T @ D @ X_bc + 1e-14 * np.eye(2), X_bc.T @ D @ y)
            eta_bc = float(coef_bc[1])

            rows.append({
                "critic": cname,
                "T": T,
                "tau_0": float(tau_0),
                "eta_star": eta_star,
                "eta_naive": eta_naive,
                "err_naive": abs(eta_naive - eta_star),
                "eta_bc": eta_bc,
                "err_bc": abs(eta_bc - eta_star),
            })

    return {
        "beta": beta,
        "eta_star": eta_star,
        "gamma": gamma,
        "symbolic_checks": {f"T={T}": bc_aprp_symbolic_check(T)["all_t_exact_zero_truncation_bias"] for T in (1, 2, 4, 8)},
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Runner: generate all 5 JSON artifacts in results/v2_theory/
# ---------------------------------------------------------------------------
def run_all_v2_theory(out_dir: str | Path = "results/v2_theory") -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    outputs = {
        "finite_sgd_bridge.json": finite_sgd_bridge_experiment(),
        "nonsmooth_characterization.json": nonsmooth_cauchy_experiment(),
        "rb_variance_regimes.json": rb_variance_regimes_experiment(),
        "nndiff_scale_theory.json": nndiff_scale_theory_experiment(),
        "bc_aprp_theory.json": bc_aprp_numeric_experiment(),
    }

    paths = {}
    for fname, payload in outputs.items():
        p = out / fname
        p.write_text(json.dumps(payload, indent=2))
        paths[fname] = p
    return paths


if __name__ == "__main__":
    written = run_all_v2_theory()
    for name, path in written.items():
        print(f"Wrote {path} ({path.stat().st_size} bytes)")
