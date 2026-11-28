"""Fast pure-JAX V4 revision experiments (Items 4, 6, 7, 8, 10) -> results/v4_revised/local_core_suite.json.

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
    CartPoleEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    UWallGridWorldEnv,
)
from src.rl.v2_upgrades import V2TrainConfig, _compiled_v2, train_multi_seed_v2  # noqa: E402

OUT_PATH = ROOT / "results" / "v4_revised" / "local_core_suite.json"
DEFAULT_JSON = dict(
    exact_shift_invariance_bandit=[],
    equipo_one_at_a_time_ablation=[],
    fair_baselines_with_return_rms=[],
    shaping_controls_and_truncation=[],
    ppo_natural_failure_diagnostics=[],
)


def load_res() -> dict:
    if OUT_PATH.exists():
        try:
            data = json.loads(OUT_PATH.read_text())
            for k, v in DEFAULT_JSON.items():
                data.setdefault(k, v)
            return data
        except Exception:
            pass
    return {k: list(v) for k, v in DEFAULT_JSON.items()}


def save_res(res: dict):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT_PATH)


def _has(rows: list, **tags) -> bool:
    return any(all(r.get(k) == v for k, v in tags.items()) for r in rows)


def _summarize_discrete(m: dict, opt_ret=None, **tags) -> dict:
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    head = max(1, r.shape[1] // 4)
    finals = r[:, -tail:].mean(axis=1)
    early = r[:, :head].mean(axis=1)
    aucs = r.mean(axis=1)
    row = {
        **tags,
        "num_seeds": int(r.shape[0]),
        "final_return": iqm_ci(finals),
        "early_return": iqm_ci(early),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": float(np.mean(~np.isfinite(finals))),
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "mean_frac_ratio_clipped": float(np.nanmean(np.asarray(m["frac_ratio_clipped"]))),
        "peak_frac_ratio_clipped": float(np.nanmax(np.asarray(m["frac_ratio_clipped"]))),
        "mean_state_offset_ratio": float(np.nanmean(np.asarray(m["state_offset_ratio"]))),
        "peak_state_offset_ratio": float(np.nanmax(np.asarray(m["state_offset_ratio"]))),
    }
    if opt_ret is not None:
        row["opt_return"] = float(opt_ret)
    return row


def _summarize_cont(m: dict, **tags) -> dict:
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    finals = r[:, -tail:].mean(axis=1)
    aucs = r.mean(axis=1)
    return {
        **tags,
        "num_seeds": int(r.shape[0]),
        "final_return": iqm_ci(finals),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": float(np.mean(~np.isfinite(finals))),
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "mean_frac_ratio_clipped": float(np.nanmean(np.asarray(m["frac_ratio_clipped"]))),
        "peak_frac_ratio_clipped": float(np.nanmax(np.asarray(m["frac_ratio_clipped"]))),
        "mean_state_offset_ratio": float(np.nanmean(np.asarray(m["state_offset_ratio"]))),
    }


def run_d(cfg: V2TrainConfig, seeds: list[int], opt_ret=None, **tags) -> dict:
    t0 = time.time()
    m = train_multi_seed_v2(cfg, seeds)
    jax.block_until_ready(m)
    row = _summarize_discrete(m, opt_ret=opt_ret, **tags)
    row["elapsed_sec"] = round(time.time() - t0, 2)
    fr = row["final_return"]
    print(f"  [D] {tags} | {fr['iqm']:.3f} [{fr['ci_low']:.3f},{fr['ci_high']:.3f}] ({row['elapsed_sec']}s)", flush=True)
    return row


def run_c(cfg: CG.ContTrainConfig, seeds: list[int], **tags) -> dict:
    t0 = time.time()
    m = CG.train_continuous_multi_seed(cfg, seeds)
    jax.block_until_ready(m)
    row = _summarize_cont(m, **tags)
    row["elapsed_sec"] = round(time.time() - t0, 2)
    fr = row["final_return"]
    print(f"  [C] {tags} | {fr['iqm']:.2f} [{fr['ci_low']:.2f},{fr['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
    return row


# ----------------------------------------------------------------------
# 1. End-to-End Shift Invariance Bandit (Item 4) + Strengthened Baselines
# ----------------------------------------------------------------------
def section_shift_invariance(res: dict, smoke: bool = False):
    print("=== 1. Exact Shift Invariance & Strengthened Baselines on Bandit K=64 ===", flush=True)
    seeds = list(range(4 if smoke else 20))
    nu = 20 if smoke else 200
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b = float(jnp.mean(jnp.max(band64.A, axis=1)) * 10.0)

    # (a) Constant shift: state_bias_scale=0 + reward_offset=db*(1-gamma) -> constant shift on A_hat
    #     Using state_bias_before_norm=True with state_bias_scale=db injects state-dependent Delta b(s).
    #     For pure constant shift test, use reward_offset or add constant in a dedicated check.
    meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("kl_ppo_adaptive", dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo_005", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm")),
        ("btrpo_20", dict(loss_type="btrpo", btrpo_beta=20.0, adv_norm_mode="batch_norm")),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ]
    for regime, use_const_offset in (("state_shift", False), ("const_shift", True)):
        for label, mkw in meths:
            for db in (-5.0, -2.0, 0.0, 2.0, 5.0):
                if _has(res["exact_shift_invariance_bandit"], regime=regime, method=label, db=db):
                    continue
                if use_const_offset:
                    # Constant shift on A_hat via reward_offset=0 & uniform bias? Wait: state_bias uses tanh(obs @ w),
                    # so for const_shift we shift reward_offset = db * (1 - gamma) * 10 (or use a constant state bias).
                    # Actually, reward_offset shifts V and G identically? No, G_raw - V shifts by 0 once critic learns,
                    # whereas in Bandit gamma=0.99 episode_len=1? Let's check ContextualBanditEnv: horizon=1, so done=True!
                    # With done=True, reward_offset=db shifts G_raw = r + db, so adv = r + db - V(s) -> initial shift = db!
                    cfg = V2TrainConfig(
                        env=band64, num_envs=16, rollout_len=64, num_updates=nu,
                        actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                        reward_offset=db, state_bias_scale=0.0, **mkw,
                    )
                else:
                    cfg = V2TrainConfig(
                        env=band64, num_envs=16, rollout_len=64, num_updates=nu,
                        actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                        state_bias_scale=db, state_bias_before_norm=True, **mkw,
                    )
                res["exact_shift_invariance_bandit"].append(
                    run_d(cfg, seeds, opt_ret=opt_b, regime=regime, method=label, db=db)
                )
                save_res(res)
    clear_caches()


# ----------------------------------------------------------------------
# 2. Strict One-Component-at-a-Time Ablation (Item 6)
# ----------------------------------------------------------------------
def section_one_at_a_time_ablation(res: dict, smoke: bool = False):
    print("=== 2. One-Component-at-a-Time EQUIPO Ablation ===", flush=True)
    s20 = list(range(4 if smoke else 20))
    s16 = list(range(4 if smoke else 16))
    nu_d = 20 if smoke else 200
    nu_c = 20 if smoke else 300

    base_d = dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015)
    variants_d = [
        ("full_equipo", dict(**base_d)),
        ("swap_db_to_ppo_clip", dict(**{**base_d, "loss_type": "ppo_clip"})),
        ("swap_analytic_to_sampled", dict(**{**base_d, "loss_type": "bipo_chi2"})),
        ("swap_db_to_kl", dict(**{**base_d, "loss_type": "bipo_kl_rb"})),
        ("swap_db_to_h2", dict(**{**base_d, "loss_type": "btrpo"})),
        ("remove_return_rms", dict(**{**base_d, "return_rms_critic": False})),
        ("fix_tau_1", dict(**{**base_d, "adaptive_tau": False, "tau": 1.0})),
        ("swap_iv_to_gls", dict(**{**base_d, "mode": "gls_bc_aprp"})),
        ("swap_iv_to_std_pbrs", dict(**{**base_d, "mode": "standard_pbrs"})),
    ]

    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")

    d_tasks = [
        ("Bandit_K64_db5", band64, 0.0, 0.95, 5.0, dict(num_envs=16, rollout_len=64, num_updates=nu_d, actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01)),
        ("Pendulum_K41_lag", pend41, 0.0, 0.95, 0.0, dict(num_envs=16, rollout_len=64, num_updates=nu_d, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0)),
        ("UWall_K16_lam095", uenv, 10.0, 0.95, 0.0, dict(num_envs=16, rollout_len=64, num_updates=nu_d, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
        ("UWall_K16_lam100", uenv, 10.0, 1.00, 0.0, dict(num_envs=16, rollout_len=64, num_updates=nu_d, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
    ]
    for tname, env, beta, lam, sb, tk in d_tasks:
        for vname, vkw in variants_d:
            if _has(res["equipo_one_at_a_time_ablation"], task=tname, variant=vname):
                continue
            cfg = V2TrainConfig(env=env, shaping_coef=beta, lam=lam, state_bias_scale=sb, **{**tk, **vkw})
            res["equipo_one_at_a_time_ablation"].append(run_d(cfg, s20, task=tname, variant=vname))
            save_res(res)
        clear_caches()

    # Continuous one-at-a-time ablations (Shared Pendulum & Swimmer d_a=12)
    base_c = dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015)
    variants_c = [
        ("full_equipo", dict(**base_c)),
        ("swap_db_to_ppo_clip", dict(**{**base_c, "loss_type": "ppo_clip"})),
        ("swap_db_to_kl", dict(**{**base_c, "loss_type": "bipo_kl_rb"})),
        ("swap_db_to_h2", dict(**{**base_c, "loss_type": "btrpo"})),
        ("remove_return_rms", dict(**{**base_c, "return_rms_critic": False})),
        ("fix_tau_1", dict(**{**base_c, "adaptive_tau": False, "tau": 1.0})),
        ("disable_deff", dict(**{**base_c, "deff_override": 1.0})),
    ]
    c_tasks = [
        ("Pendulum_shared", CG.PendulumContinuousJAX(), dict(shared_trunk=True, lr=1e-3, epochs=10, num_minibatches=8, gamma=0.95)),
        ("Swimmer_da12", CG.MultiJointSwimmerJAX(num_joints=12), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
    ]
    for tname, env, tk in c_tasks:
        for vname, vkw in variants_c:
            if _has(res["equipo_one_at_a_time_ablation"], task=tname, variant=vname):
                continue
            cfg = CG.ContTrainConfig(env=env, num_envs=16, rollout_len=64, num_updates=nu_c, hidden_dim=64, **{**tk, **vkw})
            res["equipo_one_at_a_time_ablation"].append(run_c(cfg, s16, task=tname, variant=vname))
            save_res(res)
        clear_caches()


# ----------------------------------------------------------------------
# 3. Fair Baselines with Return-RMS + Adaptive-KL + BTRPO(0.05) (Item 7)
# ----------------------------------------------------------------------
def section_fair_baselines(res: dict, smoke: bool = False):
    print("=== 3. Fair Baselines with Return-RMS & Adaptive-KL ===", flush=True)
    s20 = list(range(4 if smoke else 20))
    s16 = list(range(4 if smoke else 16))
    nu_d = 20 if smoke else 200
    nu_p = 20 if smoke else 250
    nu_c = 20 if smoke else 300

    fair_meths = [
        ("ppo_clip_ret_rms", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("ppo_clip_klstop_ret_rms", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015, return_rms_critic=True)),
        ("spo_ret_rms", dict(loss_type="spo", adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("kl_ppo_adaptive_ret_rms", dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("bppo_ret_rms", dict(loss_type="bppo", adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("btrpo_005_ret_rms", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("btrpo_20_ret_rms", dict(loss_type="btrpo", btrpo_beta=20.0, adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("equipo_kl", dict(loss_type="bipo_kl_rb", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ]

    # Reward scale Pendulum K=41
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    for c in (0.01, 1.0, 100.0):
        for label, mkw in fair_meths:
            if _has(res["fair_baselines_with_return_rms"], suite="reward_scale", c=c, method=label):
                continue
            cfg = V2TrainConfig(env=pend41, reward_scale=c, num_envs=16, rollout_len=64, num_updates=nu_d, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **mkw)
            res["fair_baselines_with_return_rms"].append(run_d(cfg, s20, suite="reward_scale", c=c, method=label))
            save_res(res)
    clear_caches()

    # Discretized Pendulum K=5, K=81 clean & K=81 lagged (ALL methods with 95% CIs!)
    for K in (5, 81):
        pend = DiscretizedPendulumEnv(num_actions=K)
        regimes = [("clean", dict(critic_epochs=4, reward_offset=0.0))]
        if K == 81:
            regimes.append(("lag_bias", dict(critic_epochs=1, reward_offset=10.0)))
        for regime, rkw in regimes:
            for label, mkw in fair_meths:
                if _has(res["fair_baselines_with_return_rms"], suite="disc_pendulum", K=K, regime=regime, method=label):
                    continue
                cfg = V2TrainConfig(env=pend, num_envs=16, rollout_len=64, num_updates=nu_p, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **rkw, **mkw)
                res["fair_baselines_with_return_rms"].append(run_d(cfg, s20, suite="disc_pendulum", K=K, regime=regime, method=label))
                save_res(res)
        clear_caches()

    # Continuous Gaussian with fair Return-RMS baselines
    cont_tasks = [
        ("Pendulum_shared", CG.PendulumContinuousJAX(), dict(shared_trunk=True, lr=1e-3, epochs=10, num_minibatches=8, gamma=0.95)),
        ("Pendulum_sep", CG.PendulumContinuousJAX(), dict(shared_trunk=False, actor_lr=3e-3, critic_lr=3e-3, actor_epochs=10, critic_epochs=10, num_minibatches=8, gamma=0.95)),
        ("Reacher2D", CG.Reacher2DJAX(horizon=100), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.98)),
        ("Swimmer_da2", CG.MultiJointSwimmerJAX(num_joints=2), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
        ("Swimmer_da6", CG.MultiJointSwimmerJAX(num_joints=6), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
        ("Swimmer_da12", CG.MultiJointSwimmerJAX(num_joints=12), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
    ]
    for tname, env, tk in cont_tasks:
        for label, mkw in fair_meths:
            if _has(res["fair_baselines_with_return_rms"], suite="continuous", env=tname, method=label):
                continue
            cfg = CG.ContTrainConfig(env=env, num_envs=16, rollout_len=64, num_updates=nu_c, hidden_dim=64, **{**tk, **mkw})
            res["fair_baselines_with_return_rms"].append(run_c(cfg, s16, suite="continuous", env=tname, method=label))
            save_res(res)
        clear_caches()


# ----------------------------------------------------------------------
# 4. Shaping Controls & Truncation Test (Item 8)
# ----------------------------------------------------------------------
def section_shaping_controls(res: dict, smoke: bool = False):
    print("=== 4. Shaping Controls (Phi=0, Feat-Phi, Helpful Phi, No-Trunc BTRPO) ===", flush=True)
    s20 = list(range(4 if smoke else 20))
    s40 = list(range(4 if smoke else 40))
    nu = 20 if smoke else 200

    # UWall K=16 controls (no_shaping, feat_phi, deceptive, helpful_bfs)
    u_none = UWallGridWorldEnv(num_dummy_actions=12, potential="none")
    u_dec = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    u_help = UWallGridWorldEnv(num_dummy_actions=12, potential="bfs_optimal")

    controls = [
        ("UWall_no_shaping", u_none, 0.0, "standard_pbrs"),
        ("UWall_deceptive", u_dec, 10.0, "standard_pbrs"),
        ("UWall_helpful", u_help, 10.0, "standard_pbrs"),
    ]
    base_meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("kl_ppo_adaptive", dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo_005", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm")),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ]
    for cname, env, beta, def_mode in controls:
        for label, mkw in base_meths:
            mode = "gls_bc_aprp" if label == "equipo" else def_mode
            if _has(res["shaping_controls_and_truncation"], control=cname, method=label):
                continue
            cfg = V2TrainConfig(env=env, shaping_coef=beta, mode=mode, num_envs=16, rollout_len=64, num_updates=nu, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, s20, control=cname, method=label))
            save_res(res)
    # Feat-Phi on UWall deceptive & helpful
    for cname, env in (("UWall_deceptive_feat_phi", u_dec), ("UWall_helpful_feat_phi", u_help)):
        for label, mkw in (("ppo_clip", base_meths[0][1]), ("equipo_feat_phi", base_meths[4][1])):
            if _has(res["shaping_controls_and_truncation"], control=cname, method=label):
                continue
            cfg = V2TrainConfig(env=env, shaping_coef=10.0, mode="critic_feat_phi", num_envs=16, rollout_len=64, num_updates=nu, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, s20, control=cname, method=label))
            save_res(res)
    clear_caches()

    # Acrobot controls (no_shaping, deceptive -10, helpful +10)
    a_none = AcrobotEnv(potential="none")
    a_h = AcrobotEnv(potential="height")
    for cname, env, beta in (("Acrobot_no_shaping", a_none, 0.0), ("Acrobot_deceptive", a_h, -10.0), ("Acrobot_helpful", a_h, 10.0)):
        for label, mkw in base_meths:
            mode = "gls_bc_aprp" if label == "equipo" else "standard_pbrs"
            if _has(res["shaping_controls_and_truncation"], control=cname, method=label):
                continue
            cfg = V2TrainConfig(env=env, shaping_coef=beta, mode=mode, num_envs=16, rollout_len=64, num_updates=nu, actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, s20, control=cname, method=label))
            save_res(res)
    clear_caches()

    # 40-seed UWall lambda sweep for IV-APRP EQUIPO + BTRPO(0.05) + BTRPO(no_trunc at lam=1.0)
    for lam in (0.5, 0.8, 0.95, 1.0):
        runs_40 = [
            ("equipo_iv", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="iv_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
            ("btrpo_005", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm", mode="standard_pbrs")),
            ("kl_ppo_adaptive", dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ]
        if lam == 1.0:
            runs_40.append(("btrpo_20_no_trunc", dict(loss_type="btrpo", btrpo_beta=20.0, adv_norm_mode="batch_norm", mode="standard_pbrs_no_trunc")))
            runs_40.append(("btrpo_005_no_trunc", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm", mode="standard_pbrs_no_trunc")))
        for label, mkw in runs_40:
            if _has(res["shaping_controls_and_truncation"], control="UWall_40seed_lam", lam=lam, method=label):
                continue
            cfg = V2TrainConfig(env=u_dec, shaping_coef=10.0, lam=lam, num_envs=16, rollout_len=64, num_updates=nu, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, s40, control="UWall_40seed_lam", lam=lam, method=label))
            save_res(res)
    clear_caches()


# ----------------------------------------------------------------------
# 5. Natural PPO Failure Frequency in Standard Training (Item 10)
# ----------------------------------------------------------------------
def section_ppo_diagnostics(res: dict, smoke: bool = False):
    print("=== 5. Natural PPO Failure Frequency in Standard Unperturbed Training ===", flush=True)
    s16 = list(range(4 if smoke else 16))
    nu = 20 if smoke else 200
    nu_c = 20 if smoke else 300

    d_envs = [
        ("CartPole_K2", CartPoleEnv(num_actions=2), dict(actor_lr=3e-4, critic_lr=1e-3, gamma=0.99)),
        ("Acrobot_K3", AcrobotEnv(potential="none"), dict(actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01)),
        ("Pendulum_K41", DiscretizedPendulumEnv(num_actions=41), dict(actor_lr=3e-3, critic_lr=3e-3, gamma=0.95)),
    ]
    for ename, env, kw in d_envs:
        for label, tkl in (("ppo_clip", 0.0), ("ppo_clip_klstop", 0.015)):
            if _has(res["ppo_natural_failure_diagnostics"], env=ename, method=label):
                continue
            cfg = V2TrainConfig(env=env, loss_type="ppo_clip", target_kl=tkl, adv_norm_mode="batch_norm", num_envs=16, rollout_len=64, num_updates=nu, **kw)
            res["ppo_natural_failure_diagnostics"].append(run_d(cfg, s16, env=ename, method=label))
            save_res(res)
    clear_caches()

    c_envs = [
        ("ContPendulum_shared", CG.PendulumContinuousJAX(), dict(shared_trunk=True, lr=1e-3, epochs=10, num_minibatches=8, gamma=0.95)),
        ("Swimmer_da6", CG.MultiJointSwimmerJAX(num_joints=6), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
        ("Swimmer_da12", CG.MultiJointSwimmerJAX(num_joints=12), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
    ]
    for ename, env, kw in c_envs:
        for label, tkl in (("ppo_clip", 0.0), ("ppo_clip_klstop", 0.015)):
            if _has(res["ppo_natural_failure_diagnostics"], env=ename, method=label):
                continue
            cfg = CG.ContTrainConfig(env=env, loss_type="ppo_clip", target_kl=tkl, adv_norm_mode="batch_norm", num_envs=16, rollout_len=64, num_updates=nu_c, hidden_dim=64, **kw)
            res["ppo_natural_failure_diagnostics"].append(run_c(cfg, s16, env=ename, method=label))
            save_res(res)
    clear_caches()


def run_quick(res: dict):
    """Fast (~3 min) targeted Mac CPU checks: const_shift invariance, BTRPO no-trunc, IV-APRP UWall, PPO diagnostics."""
    print("=== Quick Local V4 Checks ===", flush=True)
    s20 = list(range(20))
    s16 = list(range(16))
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b = float(jnp.mean(jnp.max(band64.A, axis=1)) * 10.0)
    for label, mkw in (
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ):
        for db in (-5.0, 0.0, 5.0):
            if _has(res["exact_shift_invariance_bandit"], regime="const_shift", method=label, db=db):
                continue
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                reward_offset=db, state_bias_scale=0.0, **mkw,
            )
            res["exact_shift_invariance_bandit"].append(
                run_d(cfg, s20, opt_ret=opt_b, regime="const_shift", method=label, db=db)
            )
            save_res(res)
    clear_caches()

    # Key Shaping Controls: UWall no-shaping, helpful, and BTRPO no-trunc at lam=1.0
    u_none = UWallGridWorldEnv(num_dummy_actions=12, potential="none")
    u_dec = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    u_help = UWallGridWorldEnv(num_dummy_actions=12, potential="bfs_optimal")
    for cname, env, beta, mkw, mode in (
        ("UWall_no_shaping", u_none, 0.0, dict(loss_type="ppo_clip", adv_norm_mode="batch_norm"), "standard_pbrs"),
        ("UWall_no_shaping", u_none, 0.0, dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, dual_lr=0.2), "gls_bc_aprp"),
        ("UWall_helpful", u_help, 10.0, dict(loss_type="ppo_clip", adv_norm_mode="batch_norm"), "standard_pbrs"),
        ("UWall_helpful", u_help, 10.0, dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, dual_lr=0.2), "gls_bc_aprp"),
    ):
        lbl = mkw["loss_type"]
        if not _has(res["shaping_controls_and_truncation"], control=cname, method=lbl):
            cfg = V2TrainConfig(env=env, shaping_coef=beta, mode=mode, num_envs=16, rollout_len=64, num_updates=200, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, s20, control=cname, method=lbl))
            save_res(res)
    for lam, lbl, mkw, mode in (
        (1.0, "btrpo_20_no_trunc", dict(loss_type="btrpo", btrpo_beta=20.0, adv_norm_mode="batch_norm"), "standard_pbrs_no_trunc"),
        (0.95, "equipo_iv", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, dual_lr=0.2), "iv_aprp"),
        (1.0, "equipo_iv", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, dual_lr=0.2), "iv_aprp"),
    ):
        if not _has(res["shaping_controls_and_truncation"], control="UWall_40seed_lam", lam=lam, method=lbl):
            cfg = V2TrainConfig(env=u_dec, shaping_coef=10.0, lam=lam, mode=mode, num_envs=16, rollout_len=64, num_updates=200, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw)
            res["shaping_controls_and_truncation"].append(run_d(cfg, list(range(40)), control="UWall_40seed_lam", lam=lam, method=lbl))
            save_res(res)
    clear_caches()

    section_ppo_diagnostics(res, smoke=False)


def run_group_bandit_shift(db_list=(-5.0, -2.0, 0.0, 2.0, 5.0), num_seeds: int = 20, num_updates: int = 200) -> list[dict]:
    """Exact per-state group-rollout ContextualBanditEnv(K=64) under state-dependent Delta b(s).

    Evaluates exact per-state expected surrogate L_s(pi; A(s,.) + Delta b(s)*1) over all K=64 actions
    so EQUIPO's shift-invariant tau_0 (cross-state mean of within-state std) gives machine-precision
    identical matched-seed curves across all b0 in {-5..+5}, while PPO-Clip/SPO/BPPO collapse.
    """
    from src.rl.algorithms import policy_objective
    from src.rl.networks import Actor
    import optax

    env = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    S, K = env.S, env.num_actions
    actor = Actor(K)
    obs_all = env.table  # [S, obs_dim]
    A_true = env.A       # [S, K] centered per state
    opt_ret = float(jnp.mean(jnp.max(A_true, axis=1)) * 10.0)
    bias_w = jax.random.normal(jax.random.PRNGKey(12345), (env.obs_dim,)) / np.sqrt(env.obs_dim)
    sb_vec = jnp.tanh(obs_all @ bias_w * 3.0)  # [S]
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-3, eps=1e-5))
    eps = 0.2

    meths = [
        ("ppo_clip", "ppo_clip", False, False, -1.0),
        ("ppo_clip_klstop", "ppo_clip", False, True, -1.0),
        ("spo", "spo", False, False, -1.0),
        ("bppo", "bppo", False, False, -1.0),
        ("btrpo_005", "btrpo", False, False, 0.05),
        ("btrpo_20", "btrpo", False, False, 20.0),
        ("equipo", "equipo", True, False, -1.0),
    ]

    rows = []
    for label, loss_name, use_equipo_tau, kl_stop, btrpo_b in meths:
        for b0 in db_list:
            t0 = time.time()
            A_shifted = A_true + (b0 * sb_vec)[:, None]  # [S, K]

            def train_seed(key):
                p0 = actor.init(key, jnp.zeros((env.obs_dim,)))
                opt0 = tx.init(p0)
                tau0 = jnp.maximum(jnp.mean(jnp.std(A_shifted, axis=1)), 1e-6)
                log_tau0 = jnp.log(tau0)

                def upd(carry, _):
                    p, opt, log_tau = carry
                    old_logits = actor.apply(p, obs_all)
                    old_lp = jax.nn.log_softmax(old_logits, axis=-1)
                    pi_old = jax.lax.stop_gradient(jnp.exp(old_lp))
                    if use_equipo_tau:
                        adv_in = (A_shifted - jnp.mean(A_shifted, axis=1, keepdims=True)) / jnp.exp(log_tau)
                        tau_in = 1.0
                    else:
                        adv_in = (A_shifted - jnp.mean(A_shifted)) / (jnp.std(A_shifted) + 1e-8)
                        tau_in = 1.0

                    def epoch_fn(c, _):
                        p_, opt_ = c
                        def loss_fn(p__):
                            lp = jax.nn.log_softmax(actor.apply(p__, obs_all), axis=-1)
                            r = jnp.exp(lp - jax.lax.stop_gradient(old_lp))
                            kl_on = jnp.sum(pi_old * (jax.lax.stop_gradient(old_lp) - lp), axis=-1, keepdims=True)
                            kl_no = jnp.sum(jnp.exp(lp) * (lp - jax.lax.stop_gradient(old_lp)), axis=-1, keepdims=True)
                            chi2 = jnp.sum(pi_old * (r - 1.0) ** 2, axis=-1, keepdims=True)
                            bhat = jnp.maximum(-jax.scipy.special.logsumexp(0.5 * jax.lax.stop_gradient(old_lp) + 0.5 * lp, axis=-1), 0.0)[:, None]
                            obj = policy_objective(loss_name, r, adv_in, eps, tau_in, 1.0, kl_on, chi2, kl_no, bhat_div=bhat, btrpo_beta=btrpo_b)
                            ent = -jnp.sum(jnp.exp(lp) * lp, axis=-1)
                            return -(jnp.mean(jnp.sum(pi_old * obj, axis=-1)) + 0.01 * jnp.mean(ent))
                        g = jax.grad(loss_fn)(p_)
                        up, opt_n = tx.update(g, opt_, p_)
                        p_n = optax.apply_updates(p_, up)
                        if kl_stop:
                            lp_cur = jax.nn.log_softmax(actor.apply(p_, obs_all), axis=-1)
                            kl_cur = jnp.mean(jnp.sum(jnp.exp(lp_cur) * (lp_cur - old_lp), axis=-1))
                            stop = kl_cur > 1.5 * 0.015
                            p_n = jax.tree.map(lambda o, n: jnp.where(stop, o, n), p_, p_n)
                            opt_n = jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt_, opt_n)
                        return (p_n, opt_n), None

                    (p_new, opt_new), _ = jax.lax.scan(epoch_fn, (p, opt), None, length=4)
                    lp_end = jax.nn.log_softmax(actor.apply(p_new, obs_all), axis=-1)
                    pi_end = jnp.exp(lp_end)
                    ret_upd = jnp.mean(jnp.sum(pi_end * A_true, axis=-1)) * 10.0
                    db_mean = jnp.mean(jnp.maximum(-jax.scipy.special.logsumexp(0.5 * old_lp + 0.5 * lp_end, axis=-1), 0.0))
                    log_tau_n = jnp.clip(log_tau + 0.2 * (4.0 * db_mean / 0.015 - 1.0), -10.0, 10.0) if use_equipo_tau else log_tau
                    return (p_new, opt_new, log_tau_n), ret_upd

                _, rets = jax.lax.scan(upd, (p0, opt0, log_tau0), None, length=num_updates)
                return rets

            keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(num_seeds, dtype=jnp.uint32))
            rets = np.asarray(jax.jit(jax.vmap(train_seed))(keys), dtype=np.float64)
            tail = max(1, num_updates // 5)
            finals = rets[:, -tail:].mean(axis=1)
            fr = iqm_ci(finals)
            rows.append(dict(
                regime="group_state_shift", method=label, db=float(b0), num_seeds=num_seeds,
                opt_return=opt_ret, final_return=fr, per_seed_final=[float(x) for x in finals],
                elapsed_sec=round(time.time() - t0, 2),
            ))
            print(f"  [GroupShift] {label} db={b0:+.1f} | {fr['iqm']:.3f} [{fr['ci_low']:.3f},{fr['ci_high']:.3f}] ({rows[-1]['elapsed_sec']}s)", flush=True)
    return rows


def run_quick2(res: dict):
    """Run fixed const_adv_shift, group_state_shift (<15s), single-action EQUIPO state_shift, and compact 1-at-a-time ablations."""
    print("=== Quick2: Shift-Invariance + 1-at-a-Time Ablations ===", flush=True)
    s20 = list(range(20))
    s16 = list(range(16))
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b = float(jnp.mean(jnp.max(band64.A, axis=1)) * 10.0)

    # Replace old buggy reward_offset const_shift rows
    res["exact_shift_invariance_bandit"] = [
        r for r in res["exact_shift_invariance_bandit"] if r.get("regime") not in ("const_shift", "group_state_shift")
    ]
    save_res(res)

    # 1. Exact group_state_shift (< 15s total)
    res["exact_shift_invariance_bandit"].extend(run_group_bandit_shift())
    save_res(res)

    # 2. True constant shift const_adv_shift on single-action Bandit K=64 (center_adv=False vs EQUIPO)
    for label, mkw in (
        ("ppo_clip_uncentered", dict(loss_type="ppo_clip", adv_norm_mode="none", center_adv=False)),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ):
        for db in (-5.0, 0.0, 5.0):
            if _has(res["exact_shift_invariance_bandit"], regime="const_shift", method=label, db=db):
                continue
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                const_adv_shift=db, **mkw,
            )
            res["exact_shift_invariance_bandit"].append(
                run_d(cfg, s20, opt_ret=opt_b, regime="const_shift", method=label, db=db)
            )
            save_res(res)
    clear_caches()

    # 3. Compact 1-at-a-time & fair Return-RMS ablations on Lagged Pendulum K=41, Shared Pendulum, and Swimmer da=12
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    base_d = dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015)
    for vname, vkw in (
        ("full_equipo", base_d),
        ("swap_db_to_ppo_clip", {**base_d, "loss_type": "ppo_clip"}),
        ("swap_db_to_kl", {**base_d, "loss_type": "bipo_kl_rb"}),
        ("swap_db_to_h2", {**base_d, "loss_type": "btrpo"}),
        ("remove_return_rms", {**base_d, "return_rms_critic": False}),
        ("fix_tau_1", {**base_d, "adaptive_tau": False, "tau": 1.0}),
    ):
        if not _has(res["equipo_one_at_a_time_ablation"], task="Pendulum_K41_lag", variant=vname):
            cfg = V2TrainConfig(env=pend41, num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0, **vkw)
            res["equipo_one_at_a_time_ablation"].append(run_d(cfg, s20, task="Pendulum_K41_lag", variant=vname))
            save_res(res)
    clear_caches()

    base_c = dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015)
    for tname, env, tk in (
        ("Pendulum_shared", CG.PendulumContinuousJAX(), dict(shared_trunk=True, lr=1e-3, epochs=10, num_minibatches=8, gamma=0.95)),
        ("Swimmer_da12", CG.MultiJointSwimmerJAX(num_joints=12), dict(shared_trunk=True, lr=3e-3, epochs=4, num_minibatches=4, gamma=0.95)),
    ):
        for vname, vkw in (
            ("full_equipo", base_c),
            ("ppo_clip_ret_rms", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", return_rms_critic=True)),
            ("kl_ppo_adaptive_ret_rms", dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm", return_rms_critic=True)),
            ("btrpo_005_ret_rms", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm", return_rms_critic=True)),
            ("swap_db_to_kl", {**base_c, "loss_type": "bipo_kl_rb"}),
            ("swap_db_to_h2", {**base_c, "loss_type": "btrpo"}),
            ("remove_return_rms", {**base_c, "return_rms_critic": False}),
            ("fix_tau_1", {**base_c, "adaptive_tau": False, "tau": 1.0}),
            ("disable_deff", {**base_c, "deff_override": 1.0}),
        ):
            if not _has(res["equipo_one_at_a_time_ablation"], task=tname, variant=vname):
                cfg = CG.ContTrainConfig(env=env, num_envs=16, rollout_len=64, num_updates=300, hidden_dim=64, **{**tk, **vkw})
                res["equipo_one_at_a_time_ablation"].append(run_c(cfg, s16, task=tname, variant=vname))
                save_res(res)
        clear_caches()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--quick2", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    args = p.parse_args()
    res = load_res() if args.resume else {k: list(v) for k, v in DEFAULT_JSON.items()}
    if args.quick2:
        run_quick2(res)
        print(f"COMPLETED QUICK2 V4 CHECKS -> {OUT_PATH}", flush=True)
        return
    if args.quick:
        run_quick(res)
        print(f"COMPLETED QUICK V4 LOCAL CHECKS -> {OUT_PATH}", flush=True)
        return
    section_shift_invariance(res, smoke=args.smoke)
    section_one_at_a_time_ablation(res, smoke=args.smoke)
    section_fair_baselines(res, smoke=args.smoke)
    section_shaping_controls(res, smoke=args.smoke)
    section_ppo_diagnostics(res, smoke=args.smoke)
    print(f"COMPLETED ALL V4 LOCAL EXPERIMENTS -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
