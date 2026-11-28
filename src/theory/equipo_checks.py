"""Theoretical verification checks for EQUIPO, BPPO, BTRPO, and GLS-BC-APRP.

Outputs: results/v3_final/equipo_theory_checks.json
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.rl.algorithms import policy_objective
from src.rl.aprp import aprp_ols, mc_returns
from src.rl.continuous_gaussian import gaussian_bhattacharyya, gaussian_chi2
from src.rl.v2_upgrades import bc_aprp_ols, compute_tau_boot, discrete_bhattacharyya, gls_bc_aprp_ols

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "v3_final" / "equipo_theory_checks.json"


def check_gaussian_divergences():
    """(1) Gaussian D_B smoothness vs chi^2 blowup vs H^2 high-d_a gradient vanishing."""
    rows = []
    for da in [1, 2, 6, 12, 24]:
        mu0 = jnp.zeros((da,))
        ls0 = jnp.zeros((da,))
        # Moderate shift where sigma_1^2 < 2*sigma_0^2 vs blowup shift where sigma_1^2 >= 2*sigma_0^2
        mu1_mod = jnp.full((da,), 0.3)
        ls1_mod = jnp.full((da,), 0.15)
        mu1_blow = jnp.full((da,), 0.5)
        ls1_blow = jnp.full((da,), 0.45)  # exp(0.9) = 2.46 >= 2.0

        chi2_mod, blow_mod = gaussian_chi2(mu1_mod, ls1_mod, mu0, ls0, safe_barrier=False)
        chi2_blow, blow_blow = gaussian_chi2(mu1_blow, ls1_blow, mu0, ls0, safe_barrier=False)

        db_mod = gaussian_bhattacharyya(mu1_mod, ls1_mod, mu0, ls0)
        db_blow = gaussian_bhattacharyya(mu1_blow, ls1_blow, mu0, ls0)

        # Gradient of D_B vs H^2 = 1 - exp(-D_B) wrt mu1 at moderate shift
        g_db = jax.grad(lambda m: gaussian_bhattacharyya(m, ls1_mod, mu0, ls0))(mu1_mod)
        g_h2 = jax.grad(lambda m: -jnp.expm1(-gaussian_bhattacharyya(m, ls1_mod, mu0, ls0)))(mu1_mod)

        rows.append(dict(
            d_a=da,
            chi2_moderate=float(chi2_mod),
            chi2_blowup_is_inf=bool(jnp.isinf(chi2_blow)),
            db_moderate=float(db_mod),
            db_at_chi2_blowup=float(db_blow),
            db_grad_norm=float(jnp.linalg.norm(g_db)),
            h2_grad_norm=float(jnp.linalg.norm(g_h2)),
            h2_to_db_grad_ratio=float(jnp.linalg.norm(g_h2) / (jnp.linalg.norm(g_db) + 1e-12)),
        ))
    return rows


def check_bppo_baseline_non_invariance():
    """(2) BPPO simplex baseline non-invariance under constant state-only shift Delta_b."""
    K = 8
    logits0 = jnp.zeros((K,))
    old_lp = jax.nn.log_softmax(logits0)
    # Perturbed policy where action 0 has ratio > (1 + eps/2)^2 = 1.21
    logits1 = jnp.array([0.8, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1])
    A_base = jnp.array([1.0, -0.5, 0.2, -0.3, 0.1, -0.2, 0.0, -0.3])

    def grad_for(loss_name, db):
        def loss(l):
            lp = jax.nn.log_softmax(l)
            pi_old = jnp.exp(old_lp)
            r = jnp.exp(lp - old_lp)
            db_div = discrete_bhattacharyya(old_lp, lp)
            # Expected surrogate over old policy
            objs = jax.vmap(lambda ri, ai: policy_objective(loss_name, ri, ai + db, 0.2, tau=1.0, bhat_div=db_div))(r, A_base)
            return jnp.sum(pi_old * objs)
        return jax.grad(loss)(logits1)

    rows = []
    for loss_name in ("bppo", "btrpo", "equipo"):
        g0 = grad_for(loss_name, 0.0)
        n0 = float(jnp.linalg.norm(g0)) + 1e-12
        for db in [-5.0, -2.0, 2.0, 5.0]:
            gdb = grad_for(loss_name, db)
            cos = float(jnp.dot(gdb, g0) / ((float(jnp.linalg.norm(gdb)) + 1e-12) * n0))
            rows.append(dict(
                method=loss_name,
                db=db,
                cos_sim_to_db0=cos,
                grad_norm_db0=float(jnp.linalg.norm(g0)),
                grad_norm_db=float(jnp.linalg.norm(gdb)),
            ))
    return rows


def check_gls_bc_aprp_vs_aprp_and_ols():
    """(3) GLS-BC-APRP bias/variance vs Basic APRP & OLS BC-APRP across T in {4,8,16,32,64} at Phi!=0 and Phi==0."""
    gamma = 0.99
    N = 16
    M_trials = 200
    eta_true = -2.5
    c_true = 4.0
    rows = []

    for phi_mode in ("nonzero", "zero"):
        for T in [4, 8, 16, 32, 64]:
            rng = np.random.default_rng(1000 + T)
            errs_basic, errs_ols, errs_gls = [], [], []
            c_errs_basic, c_errs_ols, c_errs_gls = [], [], []

            for _ in range(M_trials):
                dones = jnp.zeros((T, N), dtype=jnp.float32)
                tau = compute_tau_boot(dones, gamma)
                if phi_mode == "nonzero":
                    phi = jnp.array(rng.normal(size=(T, N)), dtype=jnp.float32)
                    phi_last = jnp.array(rng.normal(size=(N,)), dtype=jnp.float32)
                else:
                    phi = jnp.zeros((T, N), dtype=jnp.float32)
                    phi_last = jnp.zeros((N,), dtype=jnp.float32)

                # Heteroskedastic return noise proportional to (1 - tau_t)
                noise = jnp.array(rng.normal(scale=0.5, size=(T, N)), dtype=jnp.float32) * jnp.sqrt(1.0 - tau)
                v = jnp.zeros((T, N), dtype=jnp.float32)
                g_raw = c_true * (1.0 - tau) + (eta_true * (phi - tau * phi_last[None, :]) if phi_mode == "nonzero" else 0.0) + noise

                eta_b, c_b = aprp_ols(g_raw, v, phi)
                eta_o, c_o = bc_aprp_ols(g_raw, v, phi, phi_last, dones, gamma)
                eta_g, c_g = gls_bc_aprp_ols(g_raw, v, phi, phi_last, dones, gamma)

                if phi_mode == "nonzero":
                    errs_basic.append(float(eta_b) - eta_true)
                    errs_ols.append(float(eta_o) - eta_true)
                    errs_gls.append(float(eta_g) - eta_true)
                c_errs_basic.append(float(c_b) - c_true)
                c_errs_ols.append(float(c_o) - c_true)
                c_errs_gls.append(float(c_g) - c_true)

            row = dict(
                phi_mode=phi_mode,
                T=T,
                c_bias_basic=float(np.mean(c_errs_basic)),
                c_bias_ols=float(np.mean(c_errs_ols)),
                c_bias_gls=float(np.mean(c_errs_gls)),
                c_rmse_basic=float(np.sqrt(np.mean(np.square(c_errs_basic)))),
                c_rmse_ols=float(np.sqrt(np.mean(np.square(c_errs_ols)))),
                c_rmse_gls=float(np.sqrt(np.mean(np.square(c_errs_gls)))),
            )
            if phi_mode == "nonzero":
                row.update(dict(
                    eta_bias_basic=float(np.mean(errs_basic)),
                    eta_bias_ols=float(np.mean(errs_ols)),
                    eta_bias_gls=float(np.mean(errs_gls)),
                    eta_rmse_basic=float(np.sqrt(np.mean(np.square(errs_basic)))),
                    eta_rmse_ols=float(np.sqrt(np.mean(np.square(errs_ols)))),
                    eta_rmse_gls=float(np.sqrt(np.mean(np.square(errs_gls)))),
                ))
            rows.append(row)
    return rows


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = dict(
        gaussian_divergences=check_gaussian_divergences(),
        bppo_baseline_non_invariance=check_bppo_baseline_non_invariance(),
        gls_bc_aprp_bias_variance=check_gls_bc_aprp_vs_aprp_and_ols(),
    )
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
