"""Run unified EQUIPO v2 across all local symmetry stress tests -> results/v4_revised/equipo_v2_symmetry_suite.json.

Matches the exact environments, budgets, and seed counts of suite_equipo.json and local_core_suite.json.
Strictly sequential single-process JAX vmap with atomic JSON checkpointing.
"""
from __future__ import annotations

import argparse
import gc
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
from src.rl import continuous_gaussian as CG  # noqa: E402
from src.rl.envs import (  # noqa: E402
    AcrobotEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    UWallGridWorldEnv,
)
from src.rl.v2_upgrades import V2TrainConfig, train_multi_seed_v2  # noqa: E402

OUT_PATH = ROOT / "results" / "v4_revised" / "equipo_v2_symmetry_suite.json"
EQUIPO_V2_D = dict(
    loss_type="equipo_v2",
    adv_norm_mode="none",
    center_adv=True,
    mode="gls_bc_aprp",
    return_rms_critic=True,
    scale_decoupled=True,
    hinge_coef=1.0,
    dual_lr=0.2,
    target_div=0.015,
)
EQUIPO_V2_C = dict(
    loss_type="equipo_v2",
    adv_norm_mode="none",
    center_adv=True,
    mode="gls_bc_aprp",
    return_rms_critic=True,
    scale_decoupled=True,
    hinge_coef=1.0,
    dual_lr=0.2,
    target_div=0.015,
)


def load_res() -> dict:
    default = dict(
        bandit_const_shift=[],
        bandit_state_shift=[],
        reward_scale_pendulum=[],
        discretized_pendulum=[],
        acrobot_20seed=[],
        uwall_k16_lambda_40seed=[],
        uwall_shaping_controls=[],
        continuous_gaussian=[],
    )
    if OUT_PATH.exists():
        try:
            d = json.loads(OUT_PATH.read_text())
            for k, v in default.items():
                d.setdefault(k, v)
            return d
        except Exception:
            pass
    return default


def save_res(res: dict):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT_PATH)


def _has(rows: list, **tags) -> bool:
    return any(all(r.get(k) == v for k, v in tags.items()) for r in rows)


def run_d(cfg: V2TrainConfig, seeds: list[int], opt_ret=None, **tags) -> dict:
    t0 = time.time()
    m = train_multi_seed_v2(cfg, seeds)
    jax.block_until_ready(m)
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    finals = r[:, -tail:].mean(axis=1)
    aucs = r.mean(axis=1)
    row = {
        **tags,
        "num_seeds": len(seeds),
        "final_return": iqm_ci(finals),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": float(np.mean(~np.isfinite(finals))),
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "mean_frac_ratio_clipped": float(np.nanmean(np.asarray(m["frac_ratio_clipped"]))),
        "mean_beta_final": float(np.nanmean(np.asarray(m["mean_tau"])[:, -1])),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if opt_ret is not None:
        row["opt_return"] = float(opt_ret)
    fr = row["final_return"]
    print(f"  [D] {tags} | {fr['iqm']:.3f} [{fr['ci_low']:.3f}, {fr['ci_high']:.3f}] ({row['elapsed_sec']}s)", flush=True)
    return row


def run_c(cfg: CG.ContTrainConfig, seeds: list[int], **tags) -> dict:
    t0 = time.time()
    m = CG.train_continuous_multi_seed(cfg, seeds)
    jax.block_until_ready(m)
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    finals = r[:, -tail:].mean(axis=1)
    aucs = r.mean(axis=1)
    row = {
        **tags,
        "num_seeds": len(seeds),
        "final_return": iqm_ci(finals),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": float(np.mean(~np.isfinite(finals))),
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "mean_frac_ratio_clipped": float(np.nanmean(np.asarray(m["frac_ratio_clipped"]))),
        "mean_beta_final": float(np.nanmean(np.asarray(m["mean_tau"])[:, -1])),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    fr = row["final_return"]
    print(f"  [C] {tags} | {fr['iqm']:.2f} [{fr['ci_low']:.2f}, {fr['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    res = load_res()
    s20 = list(range(4 if args.smoke else 20))
    s40 = list(range(4 if args.smoke else 40))
    s16 = list(range(4 if args.smoke else 16))
    nu200 = 20 if args.smoke else 200
    nu250 = 20 if args.smoke else 250
    nu300 = 20 if args.smoke else 300

    # 1. Bandit K=64 constant shifts (b0 in {-5, 0, +5})
    print("=== 1. Bandit K=64 Constant Shift (20 seeds) ===", flush=True)
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b64 = float(jnp.mean(jnp.max(band64.A, axis=1)) * 10.0)
    for db in (-5.0, 0.0, 5.0):
        if not _has(res["bandit_const_shift"], method="equipo_v2", db=db):
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                const_adv_shift=db, **EQUIPO_V2_D,
            )
            res["bandit_const_shift"].append(run_d(cfg, s20, opt_ret=opt_b64, method="equipo_v2", db=db))
            save_res(res)
    clear_caches()

    # 2. Bandit K=64 state-dependent shifts (db in {-5, 0, +5})
    print("=== 2. Bandit K=64 State Shift (20 seeds) ===", flush=True)
    for db in (-5.0, 0.0, 5.0):
        if not _has(res["bandit_state_shift"], method="equipo_v2", db=db):
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                state_bias_scale=db, state_bias_before_norm=True, **EQUIPO_V2_D,
            )
            res["bandit_state_shift"].append(run_d(cfg, s20, opt_ret=opt_b64, method="equipo_v2", db=db))
            save_res(res)
    clear_caches()

    # 3. 10,000x Reward-Scale Pendulum (c in {0.01, 1.0, 100.0})
    print("=== 3. 10,000x Reward-Scale Pendulum (20 seeds) ===", flush=True)
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    for c in (0.01, 1.0, 100.0):
        if not _has(res["reward_scale_pendulum"], method="equipo_v2", c=c):
            cfg = V2TrainConfig(
                env=pend41, reward_scale=c, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **EQUIPO_V2_D,
            )
            res["reward_scale_pendulum"].append(run_d(cfg, s20, method="equipo_v2", c=c))
            save_res(res)
    clear_caches()

    # 4. Discretized Pendulum clean & lagged (K in {5, 41, 81})
    print("=== 4. Discretized Pendulum Clean & Lagged (20 seeds) ===", flush=True)
    for K in (5, 41, 81):
        pend = DiscretizedPendulumEnv(num_actions=K)
        for regime, rkw in (("clean", dict(critic_epochs=4, reward_offset=0.0)),
                            ("lag_bias", dict(critic_epochs=1, reward_offset=10.0))):
            if not _has(res["discretized_pendulum"], method="equipo_v2", K=K, regime=regime):
                cfg = V2TrainConfig(
                    env=pend, num_envs=16, rollout_len=64, num_updates=nu250,
                    actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **rkw, **EQUIPO_V2_D,
                )
                res["discretized_pendulum"].append(run_d(cfg, s20, method="equipo_v2", K=K, regime=regime))
                save_res(res)
        clear_caches()

    # 5. Deceptive Acrobot (beta = -10, 20 seeds)
    print("=== 5. Deceptive Acrobot (20 seeds) ===", flush=True)
    acro = AcrobotEnv(potential="height")
    if not _has(res["acrobot_20seed"], method="equipo_v2"):
        cfg = V2TrainConfig(
            env=acro, shaping_coef=-10.0, num_envs=16, rollout_len=64, num_updates=nu200,
            actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01, **EQUIPO_V2_D,
        )
        res["acrobot_20seed"].append(run_d(cfg, s20, method="equipo_v2"))
        save_res(res)
    clear_caches()

    # 6. 40-seed UWall K=16 across lambda in {0.5, 0.8, 0.95, 1.0}
    print("=== 6. 40-Seed UWall K=16 Complementarity ===", flush=True)
    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    for lam in (0.5, 0.8, 0.95, 1.0):
        if not _has(res["uwall_k16_lambda_40seed"], method="equipo_v2", lam=lam):
            cfg = V2TrainConfig(
                env=uenv, shaping_coef=10.0, lam=lam, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **EQUIPO_V2_D,
            )
            res["uwall_k16_lambda_40seed"].append(run_d(cfg, s40, method="equipo_v2", lam=lam))
            save_res(res)
    clear_caches()

    # 7. 20-seed UWall shaping controls (no shaping & helpful BFS)
    print("=== 7. 20-Seed UWall Shaping Controls ===", flush=True)
    for cname, pot, beta in (("no_shaping", "none", 0.0), ("helpful_bfs", "bfs_optimal", 10.0)):
        if not _has(res["uwall_shaping_controls"], method="equipo_v2", condition=cname):
            ue = UWallGridWorldEnv(num_dummy_actions=12, potential=pot)
            cfg = V2TrainConfig(
                env=ue, shaping_coef=beta, lam=0.95, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **EQUIPO_V2_D,
            )
            res["uwall_shaping_controls"].append(run_d(cfg, s20, method="equipo_v2", condition=cname))
            save_res(res)
    clear_caches()

    # 8. Continuous Gaussian Pendulum (shared & separate) + Swimmer d_a=12 (16 seeds)
    print("=== 8. Continuous Gaussian Control (16 seeds) ===", flush=True)
    common_c = dict(
        num_envs=16, rollout_len=64, num_updates=nu300, lr=3e-3, actor_lr=3e-3, critic_lr=3e-3,
        gamma=0.95, hidden_dim=64, state_bias_scale=0.0, shaping_coef=0.0,
    )
    for env_name, env_obj, shared, extra in (
        ("Pendulum", CG.PendulumContinuousJAX(), True, dict(lr=1e-3, epochs=10, num_minibatches=8)),
        ("Pendulum", CG.PendulumContinuousJAX(), False, dict(actor_epochs=10, critic_epochs=10, num_minibatches=8)),
        ("Swimmer_da12", CG.MultiJointSwimmerJAX(num_joints=12), True, dict()),
    ):
        if not _has(res["continuous_gaussian"], method="equipo_v2", env=env_name, shared=shared):
            cfg = CG.ContTrainConfig(env=env_obj, shared_trunk=shared, **{**common_c, **extra, **EQUIPO_V2_C})
            res["continuous_gaussian"].append(run_c(cfg, s16, method="equipo_v2", env=env_name, shared=shared))
            save_res(res)
        clear_caches()

    print(f"DONE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
