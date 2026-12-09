"""Revision-2 local JAX experiment suite -> results/v4_revised/revision2_suite.json.

Closes Revision-2 review items 3, 4, 10, and Fig 3c:
  1. Adaptive-KL PPO + Return-RMS head-to-head on every symmetry test (Item 3).
  2. Single-component ablation of the final unified EQUIPO algorithm (Item 4):
     hinge, beta_TR adaptation, sigma_scale vs batch_std, Return-RMS, and APRP.
  3. BTRPO without batch whitening at lambda=1.0 on 40-seed UWall (Item 10).
  4. Unified EQUIPO and Adaptive-KL PPO + Ret-RMS on 16-seed Cloned-Action Bandit (Fig 3c).

Strictly sequential single-process JAX vmap with atomic JSON checkpointing.
"""
from __future__ import annotations

import argparse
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
from src.rl.envs import (  # noqa: E402
    AcrobotEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    Env,
    UWallGridWorldEnv,
)
from src.rl.v2_upgrades import V2TrainConfig, train_multi_seed_v2  # noqa: E402


class ClonedActionBanditEnv(Env):
    """Exact copy of ClonedActionBanditEnv from run_v2_all.py."""

    def __init__(self, num_actions: int = 16, num_states: int = 16, horizon: int = 64,
                 offset_scale: float = 0.0, seed: int = 0):
        assert num_actions % 4 == 0
        self.num_actions, self.S, self.horizon = num_actions, num_states, horizon
        self.obs_dim = num_states + 4
        self.potential_name = "none"
        rng = np.random.RandomState(seed)
        u = rng.uniform(-1, 1, num_states)
        base_A = np.array([1.2, 0.2, -0.4, -1.0], dtype=np.float32)[None, :] + 0.1 * rng.randn(num_states, 4)
        base_A -= base_A.mean(1, keepdims=True)
        base_sig = np.array([0.05, 0.5, 1.0, 1.0], dtype=np.float32)[None, :] * np.ones((num_states, 1))
        reps = num_actions // 4
        A = np.repeat(base_A, reps, axis=1)
        sigma = np.repeat(base_sig, reps, axis=1)
        best = np.zeros(num_states, dtype=np.int32)
        self.u, self.A, self.sigma, self.best = (jnp.asarray(x, jnp.float32) for x in (u, A, sigma, best))
        self.V0 = offset_scale * self.u
        ang = 2 * np.pi * np.arange(num_states) / num_states
        feats = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1)
        self.table = jnp.asarray(np.concatenate([np.eye(num_states), feats], 1), jnp.float32)

    def _reset_inner(self, key):
        return jax.random.randint(key, (), 0, self.S)

    def _obs(self, s):
        return self.table[s]

    def _phi(self, s):
        return jnp.float32(0.0)

    def _dynamics(self, key, s, a):
        k1, k2 = jax.random.split(key)
        r = self.V0[s] + self.A[s, a] + self.sigma[s, a] * jax.random.normal(k1)
        return jax.random.randint(k2, (), 0, self.S), r, jnp.bool_(False)

OUT_PATH = ROOT / "results" / "v4_revised" / "revision2_suite.json"

EQUIPO_V2_D = dict(
    loss_type="equipo_v2",
    adv_norm_mode="none",
    center_adv=True,
    mode="gls_bc_aprp",
    return_rms_critic=True,
    scale_decoupled=True,
    hinge_coef=1.0,
    adapt_beta=True,
    use_batch_std_scale=False,
    dual_lr=0.2,
    target_div=0.015,
)

ADKL_RMS_D = dict(
    loss_type="kl_ppo_adaptive",
    adv_norm_mode="batch_norm",
    center_adv=True,
    mode="standard_pbrs",
    return_rms_critic=True,
    scale_decoupled=False,
    target_div=0.015,
    kl_beta=1.0,
)


def load_res() -> dict:
    default = dict(
        adkl_bandit_const=[],
        adkl_bandit_state=[],
        adkl_reward_scale=[],
        adkl_pendulum=[],
        adkl_acrobot=[],
        adkl_uwall_40seed=[],
        adkl_uwall_controls=[],
        equipo_v2_ablation=[],
        btrpo_uwall_lam1_diag=[],
        cloned_bandit_rev2=[],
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


def run_d(cfg: V2TrainConfig, seeds: list[int], opt_ret: float | None = None, **tags) -> dict:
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
        "max_ratio_final": float(np.nanmean(np.asarray(m["max_ratio"])[:, -tail:])),
        "mean_frac_ratio_clipped": float(np.nanmean(np.asarray(m["frac_ratio_clipped"]))),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if opt_ret is not None:
        row["optimal_return"] = float(opt_ret)
        row["optimality_gap"] = iqm_ci(opt_ret - finals)
    fr = row["optimality_gap"] if opt_ret is not None else row["final_return"]
    lbl = "gap" if opt_ret is not None else "ret"
    print(f"  {tags} | {lbl}={fr['iqm']:.3f} [{fr['ci_low']:.3f}, {fr['ci_high']:.3f}] ({row['elapsed_sec']}s)", flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    res = load_res()
    s16 = list(range(4 if args.smoke else 16))
    s20 = list(range(4 if args.smoke else 20))
    s40 = list(range(4 if args.smoke else 40))
    nu80 = 15 if args.smoke else 80
    nu200 = 20 if args.smoke else 200
    nu250 = 20 if args.smoke else 250

    # ==================================================================
    # Block 1: Adaptive-KL PPO + Return-RMS on EVERY symmetry test (Item 3)
    # ==================================================================
    print("=== 1. Adaptive-KL PPO + Ret-RMS: Bandit K=64 Const & State Shift ===", flush=True)
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    for db in (-5.0, 0.0, 5.0):
        if not _has(res["adkl_bandit_const"], method="kl_ppo_adaptive_ret_rms", db=db):
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                const_adv_shift=db, **ADKL_RMS_D,
            )
            res["adkl_bandit_const"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms", db=db))
            save_res(res)
        if not _has(res["adkl_bandit_state"], method="kl_ppo_adaptive_ret_rms", db=db):
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                state_bias_scale=db, state_bias_before_norm=True, **ADKL_RMS_D,
            )
            res["adkl_bandit_state"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms", db=db))
            save_res(res)
    clear_caches()

    print("=== 2. Adaptive-KL PPO + Ret-RMS: 10,000x Reward-Scale Pendulum ===", flush=True)
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    for c in (0.01, 1.0, 100.0):
        if not _has(res["adkl_reward_scale"], method="kl_ppo_adaptive_ret_rms", c=c):
            cfg = V2TrainConfig(
                env=pend41, reward_scale=c, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **ADKL_RMS_D,
            )
            res["adkl_reward_scale"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms", c=c))
            save_res(res)
    clear_caches()

    print("=== 3. Adaptive-KL PPO + Ret-RMS: Discretized Pendulum Clean & Lagged ===", flush=True)
    for K in (5, 41, 81):
        pend = DiscretizedPendulumEnv(num_actions=K)
        for regime, rkw in (("clean", dict(critic_epochs=4, reward_offset=0.0)),
                            ("lag_bias", dict(critic_epochs=1, reward_offset=10.0))):
            if not _has(res["adkl_pendulum"], method="kl_ppo_adaptive_ret_rms", K=K, regime=regime):
                cfg = V2TrainConfig(
                    env=pend, num_envs=16, rollout_len=64, num_updates=nu250,
                    actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **rkw, **ADKL_RMS_D,
                )
                res["adkl_pendulum"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms", K=K, regime=regime))
                save_res(res)
        clear_caches()

    print("=== 4. Adaptive-KL PPO + Ret-RMS: Deceptive Acrobot & 40-Seed UWall ===", flush=True)
    acro = AcrobotEnv(potential="height")
    if not _has(res["adkl_acrobot"], method="kl_ppo_adaptive_ret_rms"):
        cfg = V2TrainConfig(
            env=acro, shaping_coef=-10.0, num_envs=16, rollout_len=64, num_updates=nu200,
            actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01, **ADKL_RMS_D,
        )
        res["adkl_acrobot"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms"))
        save_res(res)
    clear_caches()

    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    for lam in (0.5, 0.8, 0.95, 1.0):
        if not _has(res["adkl_uwall_40seed"], method="kl_ppo_adaptive_ret_rms", lam=lam):
            cfg = V2TrainConfig(
                env=uenv, shaping_coef=10.0, lam=lam, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **ADKL_RMS_D,
            )
            res["adkl_uwall_40seed"].append(run_d(cfg, s40, method="kl_ppo_adaptive_ret_rms", lam=lam))
            save_res(res)
    clear_caches()

    for cname, pot, beta in (("no_shaping", "none", 0.0), ("helpful_bfs", "bfs_optimal", 10.0)):
        if not _has(res["adkl_uwall_controls"], method="kl_ppo_adaptive_ret_rms", condition=cname):
            ue = UWallGridWorldEnv(num_dummy_actions=12, potential=pot)
            cfg = V2TrainConfig(
                env=ue, shaping_coef=beta, lam=0.95, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **ADKL_RMS_D,
            )
            res["adkl_uwall_controls"].append(run_d(cfg, s20, method="kl_ppo_adaptive_ret_rms", condition=cname))
            save_res(res)
    clear_caches()

    # ==================================================================
    # Block 2: Final Unified EQUIPO Single-Component Ablation (Item 4)
    # ==================================================================
    print("=== 5. Final Unified EQUIPO Single-Component Ablation (20 seeds) ===", flush=True)
    ablation_variants = [
        ("full_equipo_v2", dict()),
        ("no_hinge", dict(hinge_coef=0.0)),
        ("fix_beta_1", dict(adapt_beta=False)),
        ("batch_std_scale", dict(use_batch_std_scale=True)),
        ("no_ret_rms", dict(return_rms_critic=False)),
        ("no_aprp", dict(mode="standard_pbrs")),
    ]
    abl_tasks = [
        ("Bandit_K64_shift5", dict(env=band64, num_envs=16, rollout_len=64, num_updates=nu200,
                                   actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                                   state_bias_scale=5.0, state_bias_before_norm=True)),
        ("Pendulum_K41_lag", dict(env=pend41, num_envs=16, rollout_len=64, num_updates=nu250,
                                  actor_lr=3e-3, critic_lr=3e-3, gamma=0.95,
                                  critic_epochs=1, reward_offset=10.0)),
        ("UWall_K16_b10_lam95", dict(env=uenv, shaping_coef=10.0, lam=0.95,
                                     num_envs=16, rollout_len=64, num_updates=nu200,
                                     actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
    ]
    for tname, tkw in abl_tasks:
        for vname, vkw in ablation_variants:
            if not _has(res["equipo_v2_ablation"], task=tname, variant=vname):
                kw = {**EQUIPO_V2_D, **tkw, **vkw}
                cfg = V2TrainConfig(**kw)
                res["equipo_v2_ablation"].append(run_d(cfg, s20, task=tname, variant=vname))
                save_res(res)
        clear_caches()

    # ==================================================================
    # Block 3: BTRPO at lambda=1.0 without batch whitening (Item 10)
    # ==================================================================
    print("=== 6. BTRPO lambda=1.0 Without Batch Whitening (40 seeds UWall) ===", flush=True)
    btrpo_tests = [
        ("btrpo_no_whiten", dict(loss_type="btrpo", mode="standard_pbrs", adv_norm_mode="none",
                                 center_adv=True, return_rms_critic=False)),
        ("btrpo_ret_rms_no_whiten", dict(loss_type="btrpo", mode="standard_pbrs", adv_norm_mode="none",
                                         center_adv=True, return_rms_critic=True)),
        ("btrpo_batch_norm_ret_rms", dict(loss_type="btrpo", mode="standard_pbrs", adv_norm_mode="batch_norm",
                                          center_adv=True, return_rms_critic=True)),
    ]
    for mname, mkw in btrpo_tests:
        if not _has(res["btrpo_uwall_lam1_diag"], variant=mname):
            cfg = V2TrainConfig(
                env=uenv, shaping_coef=10.0, lam=1.0, num_envs=16, rollout_len=64, num_updates=nu200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw,
            )
            res["btrpo_uwall_lam1_diag"].append(run_d(cfg, s40, variant=mname, lam=1.0))
            save_res(res)
    clear_caches()

    # ==================================================================
    # Block 4: Cloned-Action Bandit (K in {4, 16, 64, 128}, 16 seeds)
    # ==================================================================
    print("=== 7. Cloned-Action Bandit: EQUIPO & Adaptive-KL PPO + Ret-RMS (16 seeds) ===", flush=True)
    for K in (4, 16, 64, 128):
        cenv = ClonedActionBanditEnv(num_actions=K)
        opt = float(jnp.mean(jnp.max(cenv.A, axis=1) + cenv.V0) * cenv.horizon)
        for mname, mkw in (("equipo_v2", EQUIPO_V2_D), ("kl_ppo_adaptive_ret_rms", ADKL_RMS_D)):
            for db in (0.0, 3.0):
                if not _has(res["cloned_bandit_rev2"], K=K, method=mname, db=db):
                    cfg = V2TrainConfig(
                        env=cenv, state_bias_scale=db, num_envs=16, rollout_len=64,
                        num_updates=nu80, actor_lr=3e-3, critic_lr=1e-3, **mkw,
                    )
                    res["cloned_bandit_rev2"].append(run_d(cfg, s16, opt_ret=opt, K=K, method=mname, db=db))
                    save_res(res)
        clear_caches()

    print(f"DONE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
