"""Full EQUIPO, BPPO, and BTRPO benchmark suite (Phases 1-4).

Phase 1: Discrete & Bandits -> results/v3_final/suite_equipo.json
Phase 2: Continuous Gaussian -> results/v3_final/suite_equipo.json
Phase 3: MinAtar 2D ConvNet -> results/v3_final/suite_equipo.json
Phase 4: Pixel Atari ALE/Boxing-v5 -> results/v3_final/suite_d_pixel_atari_boxing.json
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.rl import continuous_gaussian as CG
from src.rl import torch_pixel_ppo as TPP
from src.rl.envs import (
    AcrobotEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    UWallGridWorldEnv,
)
from src.rl.v2_upgrades import V2TrainConfig, train_multi_seed_v2

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "v3_final"


def clear_caches():
    jax.clear_caches()
    gc.collect()


def iqm_ci(vals, n_boot=1000, seed=0):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return dict(iqm=float("nan"), ci_low=float("nan"), ci_high=float("nan"), mean=float("nan"), n_finite=0)

    def _iqm(x):
        s = np.sort(x)
        lo, hi = int(np.floor(0.25 * len(s))), int(np.ceil(0.75 * len(s)))
        return float(np.mean(s[lo:max(lo + 1, hi)]))

    rng = np.random.default_rng(seed)
    boots = np.array([_iqm(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return dict(
        iqm=_iqm(arr),
        ci_low=float(np.percentile(boots, 2.5)),
        ci_high=float(np.percentile(boots, 97.5)),
        mean=float(np.mean(arr)),
        n_finite=n,
    )


def load_json(name: str, default: dict) -> dict:
    p = OUT_DIR / name
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return default


def save_json(name: str, data: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(p)


def _has_tag(rows: list, **tags) -> bool:
    return any(all(r.get(k) == v for k, v in tags.items()) for r in rows)


def discrete_methods():
    return [
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("btrpo", dict(loss_type="btrpo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("equipo", dict(
            loss_type="equipo", adv_norm_mode="none", center_adv=True,
            mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )),
    ]


def cont_methods():
    return [
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("btrpo", dict(loss_type="btrpo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("equipo", dict(
            loss_type="equipo", adv_norm_mode="none", center_adv=True,
            mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )),
    ]


def pixel_methods():
    return [
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo", dict(loss_type="btrpo", adv_norm_mode="batch_norm")),
        ("equipo", dict(
            loss_type="equipo", adv_norm_mode="none", center_adv=True,
            return_rms_critic=True, use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )),
    ]


def run_discrete(cfg: V2TrainConfig, seeds: list[int], opt_ret=None, **tags) -> dict:
    t0 = time.time()
    m = train_multi_seed_v2(cfg, seeds)
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    finals = r[:, -tail:].mean(axis=1)
    aucs = r.mean(axis=1)
    nan_frac = float(np.mean(~np.isfinite(finals)))
    row = {
        **tags,
        "num_seeds": len(seeds),
        "final_return": iqm_ci(finals),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": nan_frac,
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "policy_entropy_final": float(np.nanmean(np.asarray(m["policy_entropy"])[:, -tail:])),
        "mean_tau_final": float(np.nanmean(np.asarray(m["mean_tau"])[:, -1])),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if opt_ret is not None:
        row["opt_return"] = float(opt_ret)
    r_iqm = row["final_return"]
    print(f"  [D] {tags} | ret={r_iqm['iqm']:.2f} [{r_iqm['ci_low']:.2f},{r_iqm['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
    return row


def run_cont(cfg: CG.ContTrainConfig, seeds: list[int], **tags) -> dict:
    t0 = time.time()
    m = CG.train_continuous_multi_seed(cfg, seeds)
    r = np.asarray(m["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, r.shape[1] // 5)
    finals = r[:, -tail:].mean(axis=1)
    aucs = r.mean(axis=1)
    nan_frac = float(np.mean(~np.isfinite(finals)))
    row = {
        **tags,
        "num_seeds": len(seeds),
        "final_return": iqm_ci(finals),
        "auc_return": iqm_ci(aucs),
        "per_seed_final": [float(x) for x in finals],
        "nan_frac": nan_frac,
        "exact_kl_final": float(np.nanmean(np.asarray(m["exact_kl"])[:, -tail:])),
        "policy_entropy_final": float(np.nanmean(np.asarray(m["policy_entropy"])[:, -tail:])),
        "mean_std_final": float(np.nanmean(np.asarray(m["mean_std"])[:, -tail:])),
        "mean_tau_final": float(np.nanmean(np.asarray(m["mean_tau"])[:, -1])),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    r_iqm = row["final_return"]
    print(f"  [C] {tags} | ret={r_iqm['iqm']:.2f} [{r_iqm['ci_low']:.2f},{r_iqm['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
    return row


# ======================================================================
# Phase 1: Discrete & Bandits (~15 min)
# ======================================================================

def phase1(res: dict, path: str):
    print("=== Phase 1: Discrete & Bandits ===", flush=True)
    s20 = list(range(20))
    s40 = list(range(40))
    meths = discrete_methods()

    # 1. Bandit K=64 (db in {-5, -2, 0, +2, +5}, 20 seeds x 200u)
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b64 = float(jnp.mean(jnp.max(band64.A, axis=1)) * 10.0)
    for label, mkw in meths:
        for db in [-5.0, -2.0, 0.0, 2.0, 5.0]:
            if _has_tag(res["bandit_shift_200u"], method=label, db=db):
                continue
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                state_bias_scale=db, state_bias_before_norm=True, **mkw,
            )
            res["bandit_shift_200u"].append(run_discrete(cfg, s20, opt_ret=opt_b64, method=label, db=db))
            save_json(path, res)
    clear_caches()

    # 2. Bandit K in {4, 16, 64, 128} (20 seeds)
    for K in [4, 16, 64, 128]:
        band_k = ContextualBanditEnv(num_actions=K, offset_scale=0.0)
        opt_bk = float(jnp.mean(jnp.max(band_k.A, axis=1)) * 10.0)
        for label, mkw in meths:
            if _has_tag(res["bandit_k_scaling"], K=K, method=label):
                continue
            cfg = V2TrainConfig(
                env=band_k, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01, **mkw,
            )
            res["bandit_k_scaling"].append(run_discrete(cfg, s20, opt_ret=opt_bk, K=K, method=label))
            save_json(path, res)
        clear_caches()

    # 3. Reward-Scale Pendulum (c in {0.01, 1, 100}, 20 seeds)
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    for c in [0.01, 1.0, 100.0]:
        for label, mkw in meths:
            if _has_tag(res["reward_scale_pendulum"], c=c, method=label):
                continue
            cfg = V2TrainConfig(
                env=pend41, reward_scale=c, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **mkw,
            )
            res["reward_scale_pendulum"].append(run_discrete(cfg, s20, c=c, method=label))
            save_json(path, res)
    clear_caches()

    # 4. UWall K=16 (40 seeds across lam in {0, 0.5, 0.8, 0.95, 0.99, 1.0}) + 20-seed ablation
    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    for lam in [0.0, 0.5, 0.8, 0.95, 0.99, 1.0]:
        for label, mkw in meths:
            if _has_tag(res["uwall_k16_lambda_40seed"], lam=lam, method=label):
                continue
            cfg = V2TrainConfig(
                env=uenv, shaping_coef=10.0, lam=lam, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw,
            )
            res["uwall_k16_lambda_40seed"].append(run_discrete(cfg, s40, lam=lam, method=label))
            save_json(path, res)
    clear_caches()

    # 20-seed UWall ablation comparison
    uwall_abl = [
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("btrpo", dict(loss_type="btrpo", adv_norm_mode="batch_norm", mode="standard_pbrs")),
        ("equipo_no_gls", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="standard_pbrs", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
        ("equipo_bc_aprp", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, mode="gls_bc_aprp", return_rms_critic=True, adaptive_tau=True, dual_lr=0.2)),
    ]
    for label, mkw in uwall_abl:
        if _has_tag(res["uwall_k16_ablation_20seed"], method=label):
            continue
        cfg = V2TrainConfig(
            env=uenv, shaping_coef=10.0, num_envs=16, rollout_len=64, num_updates=200,
            actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05, **mkw,
        )
        res["uwall_k16_ablation_20seed"].append(run_discrete(cfg, s20, method=label))
        save_json(path, res)
    clear_caches()

    # 5. Acrobot (20 seeds)
    acro = AcrobotEnv(potential="height")
    for label, mkw in meths:
        if _has_tag(res["acrobot_20seed"], method=label):
            continue
        cfg = V2TrainConfig(
            env=acro, shaping_coef=-10.0, num_envs=16, rollout_len=64, num_updates=200,
            actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01, **mkw,
        )
        res["acrobot_20seed"].append(run_discrete(cfg, s20, method=label))
        save_json(path, res)
    clear_caches()

    # 6. Discretized Pendulum clean & lagged K in {5, 11, 21, 41, 81} (20 seeds)
    for K in [5, 11, 21, 41, 81]:
        pend = DiscretizedPendulumEnv(num_actions=K)
        for regime, rkw in [("clean", dict(critic_epochs=4, reward_offset=0.0)),
                            ("lag_bias", dict(critic_epochs=1, reward_offset=10.0))]:
            for label, mkw in meths:
                if _has_tag(res["discretized_pendulum"], K=K, regime=regime, method=label):
                    continue
                cfg = V2TrainConfig(
                    env=pend, num_envs=16, rollout_len=64, num_updates=250,
                    actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **rkw, **mkw,
                )
                res["discretized_pendulum"].append(run_discrete(cfg, s20, K=K, regime=regime, method=label))
                save_json(path, res)
        clear_caches()

    # 7. Short-Horizon Pendulum T in {4, 8, 16, 32, 64} (20 seeds)
    pend21 = DiscretizedPendulumEnv(num_actions=21)
    for T in [4, 8, 16, 32, 64]:
        for label, mkw in meths:
            if _has_tag(res["short_horizon_pendulum"], T=T, method=label):
                continue
            cfg = V2TrainConfig(
                env=pend21, num_envs=16, rollout_len=T, num_updates=200,
                actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0, **mkw,
            )
            res["short_horizon_pendulum"].append(run_discrete(cfg, s20, T=T, method=label))
            save_json(path, res)
        clear_caches()


# ======================================================================
# Phase 2: Continuous Gaussian (16 seeds x 300u)
# ======================================================================

def phase2(res: dict, path: str):
    print("=== Phase 2: Continuous Gaussian ===", flush=True)
    s16 = list(range(16))
    common = dict(
        num_envs=16, rollout_len=64, num_updates=300, lr=3e-3, actor_lr=3e-3, critic_lr=3e-3,
        gamma=0.95, hidden_dim=64, state_bias_scale=0.0, shaping_coef=0.0,
    )
    meths = cont_methods()

    def add(env_name, env, trunks, mlist, state_dep_std=False, **kw):
        for shared in trunks:
            for label, lkw in mlist:
                if _has_tag(res["continuous_gaussian"], env=env_name, shared=shared, state_dependent_std=state_dep_std, method=label):
                    continue
                cfg = CG.ContTrainConfig(
                    env=env, shared_trunk=shared, state_dependent_std=state_dep_std,
                    **{**common, **kw, **lkw},
                )
                res["continuous_gaussian"].append(run_cont(
                    cfg, s16, env=env_name, shared=shared, state_dependent_std=state_dep_std, method=label,
                ))
                save_json(path, res)
        clear_caches()

    add("Pendulum", CG.PendulumContinuousJAX(), [True], meths, lr=1e-3, epochs=10, num_minibatches=8)
    add("Pendulum", CG.PendulumContinuousJAX(), [False], meths, actor_epochs=10, critic_epochs=10, num_minibatches=8)
    add("Pendulum", CG.PendulumContinuousJAX(), [True], meths, state_dep_std=True, lr=1e-3, epochs=10, num_minibatches=8)

    add("Reacher2D", CG.Reacher2DJAX(horizon=100), [True, False], meths, gamma=0.98)

    for da in [2, 6, 12]:
        add(f"Swimmer_da{da}", CG.MultiJointSwimmerJAX(num_joints=da), [True], meths)
    add("Swimmer_da6", CG.MultiJointSwimmerJAX(num_joints=6), [True], meths, state_dep_std=True)

    add("MountainCar_plain", CG.MountainCarContinuousJAX(), [True], meths)
    for pot in ["energy", "deceptive_position"]:
        beta = 10.0 if pot == "deceptive_position" else 1.0
        for label, lkw in meths:
            modes = ["gls_bc_aprp"] if label == "equipo" else ["standard_pbrs", "bc_aprp"]
            for mode in modes:
                ename = f"MountainCar_{pot}_{mode}"
                if _has_tag(res["continuous_gaussian"], env=ename, shared=True, state_dependent_std=False, method=label):
                    continue
                cfg = CG.ContTrainConfig(
                    env=CG.MountainCarContinuousJAX(potential=pot), shared_trunk=True,
                    state_dependent_std=False, **{**common, **lkw, "mode": mode, "shaping_coef": beta},
                )
                res["continuous_gaussian"].append(run_cont(
                    cfg, s16, env=ename, shared=True, state_dependent_std=False, method=label,
                ))
                save_json(path, res)
        clear_caches()


# ======================================================================
# Phase 3: MinAtar 2D ConvNet (16 seeds x 204,800 steps)
# ======================================================================

def phase3(res: dict, path: str):
    print("=== Phase 3: MinAtar 2D ConvNet ===", flush=True)
    import torch
    torch.set_num_threads(3)
    seeds = list(range(16))
    meths = pixel_methods()

    for env_name, k in [("breakout", 9), ("asterix", 15)]:
        for label, mkw in meths:
            if _has_tag(res["minatar_convnet"], env=env_name, method=label):
                continue
            t1 = time.time()
            cfg = TPP.TorchPixelConfig(
                env_name=env_name, num_actions=k, num_envs=16, rollout_len=64,
                num_updates=200, lr=5e-4, ent_coef=0.01, **mkw,
            )
            finals, aucs, kls, ents = [], [], [], []
            for sd in seeds:
                h = TPP.train_minatar_torch_single_seed(cfg, sd)
                r = np.asarray(h["mean_true_episode_return"], dtype=np.float64)
                tail = max(1, len(r) // 5)
                finals.append(float(r[-tail:].mean()))
                aucs.append(float(r.mean()))
                kls.append(float(np.mean(h["exact_kl"][-tail:])))
                ents.append(float(np.mean(h["policy_entropy"][-tail:])))
            row = dict(
                env=env_name, num_actions=k, method=label, num_seeds=len(seeds),
                steps_per_seed=16 * 64 * 200,
                final_return=iqm_ci(finals), auc_return=iqm_ci(aucs),
                per_seed_final=finals, exact_kl_final=float(np.mean(kls)),
                policy_entropy_final=float(np.mean(ents)),
                elapsed_sec=round(time.time() - t1, 1),
            )
            res["minatar_convnet"].append(row)
            r_iqm = row["final_return"]
            print(f"  [M] {env_name} {label} | ret={r_iqm['iqm']:.2f} [{r_iqm['ci_low']:.2f},{r_iqm['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
            save_json(path, res)


# ======================================================================
# Phase 4: Pixel Atari ALE/Boxing-v5 (Seed-outer, matched seeds 0..3)
# ======================================================================

def phase4():
    print("=== Phase 4: ALE/Boxing-v5 (matched seeds 0..3) ===", flush=True)
    import torch
    torch.set_num_threads(3)

    path = "suite_d_pixel_atari_boxing.json"
    res = load_json(path, dict(runs=[], seed_checkpoints={}))
    seeds = [0, 1, 2, 3]
    n_envs, r_len, n_upd = 16, 128, 125  # 256,000 agent steps = 1,024,000 frames

    meths = [
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo", dict(loss_type="btrpo", adv_norm_mode="batch_norm")),
        ("equipo", dict(
            loss_type="equipo", adv_norm_mode="none", center_adv=True,
            return_rms_critic=True, use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )),
    ]

    tasks = []
    for sd in seeds:
        for label, mkw in meths:
            ckpt = res["seed_checkpoints"].setdefault(label, {})
            if str(sd) not in ckpt:
                tasks.append((label, mkw, sd))

    print(f"  Remaining Atari tasks: {len(tasks)}", flush=True)

    if tasks:
        envs = TPP.make_atari_pixel84_env("ALE/Boxing-v5", num_envs=n_envs, seed=0, use_async=False)
        try:
            for label, mkw, sd in tasks:
                cfg = TPP.TorchPixelConfig(
                    env_name="ALE/Boxing-v5", num_actions=18, num_envs=n_envs, rollout_len=r_len,
                    num_updates=n_upd, lr=2.5e-4, ent_coef=0.01, vf_coef=0.5, **mkw,
                )
                h = TPP.train_atari_torch_single_seed(cfg, sd, envs=envs)
                r = np.asarray(h["mean_true_episode_return"], dtype=np.float64)
                tail = max(1, len(r) // 5)
                ckpt_dict = dict(
                    final_return=float(r[-tail:].mean()),
                    auc_return=float(r.mean()),
                    exact_kl_final=float(np.mean(h["exact_kl"][-tail:])),
                    policy_entropy_final=float(np.mean(h["policy_entropy"][-tail:])),
                    wall_time_s=round(h["wall_time_s"], 1),
                )
                res["seed_checkpoints"][label][str(sd)] = ckpt_dict
                print(f"    Atari {label} seed={sd} ret={ckpt_dict['final_return']:.2f} ({ckpt_dict['wall_time_s']}s)", flush=True)
                save_json(path, res)
        finally:
            envs.close()

    # Finalize runs across the 7 core methods over their completed seeds + matched_4seed_final
    core_methods = ["ppo_clip", "ppo_clip_klstop", "spo", "kl_ppo", "bppo", "btrpo", "equipo"]
    new_runs = []
    for lbl in core_methods:
        ckpt = res["seed_checkpoints"].get(lbl, {})
        done_seeds = sorted(ckpt.keys(), key=int)
        if not done_seeds:
            continue
        finals = [ckpt[sd]["final_return"] for sd in done_seeds]
        aucs = [ckpt[sd]["auc_return"] for sd in done_seeds]
        m4_seeds = [str(s) for s in seeds if str(s) in ckpt]
        m4_finals = [ckpt[sd]["final_return"] for sd in m4_seeds]
        row = dict(
            env="ALE/Boxing-v5", method=lbl, num_seeds=len(done_seeds),
            completed_seeds=[int(s) for s in done_seeds],
            agent_steps_per_seed=n_envs * r_len * n_upd,
            atari_frames_per_seed=4 * n_envs * r_len * n_upd,
            final_return=iqm_ci(finals), auc_return=iqm_ci(aucs),
            per_seed_final=finals,
            exact_kl_final=float(np.mean([ckpt[sd]["exact_kl_final"] for sd in done_seeds])),
            policy_entropy_final=float(np.mean([ckpt[sd]["policy_entropy_final"] for sd in done_seeds])),
            elapsed_sec=round(sum(ckpt[sd]["wall_time_s"] for sd in done_seeds), 1),
        )
        if len(m4_finals) == 4:
            row["matched_4seed_final"] = iqm_ci(m4_finals)
        new_runs.append(row)
    res["runs"] = new_runs
    save_json(path, res)
    print(f"  Finalized Atari runs for {len(new_runs)} core methods.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "1", "2", "3", "4"])
    args = ap.parse_args()

    path = "suite_equipo.json"
    res = load_json(path, dict(
        bandit_shift_200u=[],
        bandit_k_scaling=[],
        reward_scale_pendulum=[],
        uwall_k16_lambda_40seed=[],
        uwall_k16_ablation_20seed=[],
        acrobot_20seed=[],
        discretized_pendulum=[],
        short_horizon_pendulum=[],
        continuous_gaussian=[],
        minatar_convnet=[],
    ))

    if args.phase in ("all", "1"):
        phase1(res, path)
    if args.phase in ("all", "2"):
        phase2(res, path)
    if args.phase in ("all", "3"):
        phase3(res, path)
    if args.phase in ("all", "4"):
        phase4()


if __name__ == "__main__":
    main()
