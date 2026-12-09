"""Revision-3 Experiment 1: Shrunk IV-APRP MSE trade-off & 40-seed UWall check.

Tests convex shrinkage of IV-APRP toward weighted APRP:
    theta_alpha = (1 - alpha) * theta_GLS + alpha * theta_IV
for alpha in {0.0, 0.25, 0.50, 0.75, 1.0} on:
  1. Synthetic endogenous MDP (exact Prop 4 MDP, N=16, 200 trials, T in {1, 16, 64}, eta*=2.0).
  2. 40-seed deceptive UWall (K=16, beta=10, lambda=0.95) with unified EQUIPO.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.run_equipo import clear_caches, iqm_ci  # noqa: E402
from src.rl.envs import UWallGridWorldEnv  # noqa: E402
from src.rl.v2_upgrades import V2TrainConfig, gls_bc_aprp_ols, iv_bc_aprp, train_multi_seed_v2  # noqa: E402

OUT_PATH = ROOT / "results" / "v4_revised" / "revision3_aprp_shrink.json"

EQUIPO_V2_BASE = dict(
    loss_type="equipo_v2",
    adv_norm_mode="none",
    center_adv=True,
    return_rms_critic=True,
    scale_decoupled=True,
    hinge_coef=1.0,
    adapt_beta=True,
    use_batch_std_scale=False,
    dual_lr=0.2,
    target_div=0.015,
)


def run_synthetic_endogenous_mse() -> list[dict]:
    gam, eta_true, c_true = 0.97, 2.0, 1.0
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    rows = []
    jit_gls = jax.jit(lambda g, v, p, pl, d: gls_bc_aprp_ols(g, v, p, pl, d, gam, ridge=1e-6))
    jit_iv = jax.jit(lambda g, v, p, pl, d: iv_bc_aprp(g, v, p, pl, d, gam, ridge=1e-6))

    for T in (1, 16, 64):
        rng = np.random.default_rng(100 + T)
        N, n_trials = 16, 200
        est = {a: [] for a in alphas}
        dones = jnp.zeros((T, N), dtype=jnp.float32)
        for _ in range(n_trials):
            st = rng.integers(0, 2, size=(T + 1, N))
            rew = st[1:].astype(np.float32)
            Vpi = 0.5 / (1.0 - gam)
            Vpsi = Vpi - eta_true * st - c_true
            g_raw = np.zeros((T, N), dtype=np.float32)
            acc = Vpsi[T].copy()
            for t in range(T - 1, -1, -1):
                acc = rew[t] + gam * acc
                g_raw[t] = acc
            phi = jnp.asarray(st[:-1], jnp.float32)
            phi_last = jnp.asarray(st[T], jnp.float32)
            v = jnp.asarray(Vpsi[:-1], jnp.float32)
            g_j = jnp.asarray(g_raw, jnp.float32)
            eg = float(jit_gls(g_j, v, phi, phi_last, dones)[0])
            ei = float(jit_iv(g_j, v, phi, phi_last, dones)[0])
            for a in alphas:
                est[a].append((1.0 - a) * eg + a * ei)
        for a in alphas:
            arr = np.asarray(est[a], dtype=np.float64)
            row = dict(
                T=T, N=N, trials=n_trials, alpha=a,
                mean=float(np.mean(arr)),
                bias=float(np.mean(arr) - eta_true),
                std=float(np.std(arr)),
                rmse=float(np.sqrt(np.mean((arr - eta_true) ** 2))),
            )
            rows.append(row)
            print(
                f"  T={T:2d} alpha={a:.2f}: mean={row['mean']:.3f} bias={row['bias']:+.3f} "
                f"std={row['std']:.3f} RMSE={row['rmse']:.3f}",
                flush=True,
            )
    return rows


def run_uwall_40seed_shrink() -> list[dict]:
    env = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    seeds = list(range(40))
    rows = []
    for alpha, mode in (
        (0.00, "gls_bc_aprp"),
        (0.25, "shrunk_iv_25"),
        (0.50, "shrunk_iv_50"),
        (0.75, "shrunk_iv_75"),
        (1.00, "iv_aprp"),
    ):
        t0 = time.time()
        cfg = V2TrainConfig(
            env=env, num_envs=16, rollout_len=64, num_updates=200,
            shaping_coef=10.0, gamma=0.99, lam=0.95,
            actor_lr=1e-3, critic_lr=1e-3, ent_coef=0.05,
            mode=mode, **EQUIPO_V2_BASE,
        )
        m = train_multi_seed_v2(cfg, seeds)
        jax.block_until_ready(m)
        r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
        tail = max(1, r.shape[1] // 5)
        finals = r[:, -tail:].mean(axis=1)
        row = dict(
            alpha=alpha,
            mode=mode,
            num_seeds=len(seeds),
            final_return=iqm_ci(finals),
            per_seed_final=[float(x) for x in finals],
            elapsed_sec=round(time.time() - t0, 2),
        )
        rows.append(row)
        fr = row["final_return"]
        print(
            f"  UWall 40-seed alpha={alpha:.2f} ({mode}): "
            f"IQM={fr['iqm']:.3f} [{fr['ci_low']:.3f}, {fr['ci_high']:.3f}] ({row['elapsed_sec']}s)",
            flush=True,
        )
        clear_caches()
    return rows


def main():
    print("=== 1. Synthetic Endogenous MDP (N=16, 200 trials) ===", flush=True)
    synth = run_synthetic_endogenous_mse()
    print("=== 2. 40-seed Deceptive UWall (K=16, beta=10, lam=0.95) ===", flush=True)
    uwall = run_uwall_40seed_shrink()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dict(synthetic_mse=synth, uwall_40seed_shrink=uwall), indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
