"""V2 Methodological Upgrades & Ablations (20 seeds, rliable IQM + 95% CI).

Experiments:
  1. nndiff_and_scale_invariance.json   (Gap 2.1: Probe 3A + positive reward-scale invariance)
  2. bcaprp_and_critic_feat_comparison.json (Gaps 2.2 & 2.3: Horizon sweep + Critic-Feat/Skip vs BC-APRP)
  3. tau_sensitivity_grid.json          (Gap 3.5: tau sweep for BiPO-RB+NN-Diff & eps sweep for PPO/SPO)

Usage:
  MPLCONFIGDIR=/tmp/mplconfig python -m src.experiments.run_v2_method_ablations --exp {all,1,2,3}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import jax
import numpy as np
from rliable import library as rly
from rliable import metrics as rmetrics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.envs import (
    AcrobotEnv,
    CartPoleEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    UWallGridWorldEnv,
)
from src.rl.v2_upgrades import V2TrainConfig, _compiled_v2, train_multi_seed_v2

SEEDS = list(range(20))
OUT_DIR = ROOT / "results" / "v2_method"


def iqm_ci(arr_1d: np.ndarray, reps: int = 2000) -> dict:
    """Compute rliable IQM and 95% stratified bootstrap CI over [N] seed values."""
    vals = np.asarray(arr_1d, dtype=np.float64)[:, None]
    iqm_d, ci_d = rly.get_interval_estimates(
        {"m": vals}, lambda x: np.array([rmetrics.aggregate_iqm(x)]), reps=reps
    )
    return {
        "iqm": float(iqm_d["m"][0]),
        "ci_low": float(ci_d["m"][0, 0]),
        "ci_high": float(ci_d["m"][1, 0]),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }


def clear_caches() -> None:
    _compiled_v2.cache_clear()
    jax.clear_caches()


def bandit_optimal_ep_return(env: ContextualBanditEnv) -> float:
    idx = np.arange(env.S)
    opt_step = float(np.mean(np.asarray(env.V0) + np.asarray(env.A)[idx, np.asarray(env.best).astype(int)]))
    return opt_step * env.horizon


def run_condition(cfg: V2TrainConfig, opt_ret: float | None = None) -> dict:
    t0 = time.time()
    m = train_multi_seed_v2(cfg, SEEDS)
    jax.block_until_ready(m)
    m_np = {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}

    ret = m_np["mean_true_episode_return"]  # [20, U]
    tail_k = max(1, ret.shape[1] // 5)
    final_ret = ret[:, -tail_k:].mean(axis=1)

    out = {
        "final_return": iqm_ci(final_ret),
        "per_seed_final_returns": [float(x) for x in final_ret],
        "auc_return": iqm_ci(ret.mean(axis=1)),
        "exact_kl_final": iqm_ci(m_np["exact_kl"][:, -tail_k:].mean(axis=1)),
        "max_ratio_peak": iqm_ci(m_np["max_ratio"].max(axis=1)),
        "policy_entropy_final": iqm_ci(m_np["policy_entropy"][:, -tail_k:].mean(axis=1)),
        "critic_mse_final": iqm_ci(m_np["critic_mse"][:, -tail_k:].mean(axis=1)),
        "aprp_eta_final": iqm_ci(m_np["aprp_eta"][:, -1]),
        "finite": bool(all(np.isfinite(v).all() for v in m_np.values())),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if opt_ret is not None:
        out["optimal_return"] = float(opt_ret)
        out["optimality_gap"] = iqm_ci(opt_ret - final_ret)
    return out


def save_json(name: str, payload: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    tmp = OUT_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)
    print(f"Saved {path}", flush=True)
    return path


# ======================================================================
# Experiment 1: NN-Diff & Scale Invariance (Gap 2.1)
# ======================================================================
def run_exp1() -> dict:
    print("=== Experiment 1: nndiff_and_scale_invariance ===", flush=True)
    t0 = time.time()

    # 1A: Probe 3A on ContextualBanditEnv(K=32), critic_epochs=1
    probe_3a = []
    offset_scales = [0.0, 5.0, 25.0, 100.0]
    losses_3a = ["bipo_chi2_rb", "bipo_kl_rb", "ppo_clip", "spo"]
    norm_modes_3a = [
        ("batch_norm", "batch_norm", "batch_std"),
        ("td_scale", "td_scale", "td"),
        ("none", "none", "none"),
        ("nn_diff", "nn_diff", "none"),
    ]
    for off in offset_scales:
        env = ContextualBanditEnv(num_actions=32, offset_scale=off)
        opt_ret = bandit_optimal_ep_return(env)
        for loss in losses_3a:
            for label, norm_mode, scale_mode in norm_modes_3a:
                cfg = V2TrainConfig(
                    env=env,
                    loss_type=loss,
                    critic_epochs=1,
                    num_envs=16,
                    rollout_len=32,
                    num_updates=80,
                    actor_lr=3e-3,
                    critic_lr=1e-3,
                    adv_norm_mode=norm_mode,
                    scale_mode=scale_mode,
                    center_adv=True,
                )
                s = run_condition(cfg, opt_ret=opt_ret)
                s.update(offset_scale=off, loss_type=loss, norm_label=label)
                probe_3a.append(s)
                print(
                    f"  [1A] off={off:5.1f} {loss:12s} {label:10s} | "
                    f"gap={s['optimality_gap']['iqm']:6.2f} [{s['optimality_gap']['ci_low']:6.2f}, {s['optimality_gap']['ci_high']:6.2f}]",
                    flush=True,
                )
        clear_caches()

    # 1B: Positive Reward-Scale Invariance Test (c in {0.01, 1.0, 100.0})
    reward_scale_test = []
    c_scales = [0.01, 1.0, 100.0]
    methods_1b = [
        ("bipo_chi2_rb_none", "bipo_chi2_rb", "none"),
        ("bipo_chi2_rb_nndiff", "bipo_chi2_rb", "nn_diff"),
        ("ppo_clip_batchnorm", "ppo_clip", "batch_norm"),
    ]
    # DiscretizedPendulumEnv(K=41): clean & lag_bias (state_bias_scale=0.0, critic_epochs=1, reward_offset=10.0)
    pend_env = DiscretizedPendulumEnv(num_actions=41)
    pend_settings = [
        ("Pendulum_K41_clean", dict(critic_epochs=4, reward_offset=0.0)),
        ("Pendulum_K41_lag_bias", dict(critic_epochs=1, reward_offset=10.0)),
    ]
    for task_name, kw in pend_settings:
        for c in c_scales:
            for m_label, loss, norm_mode in methods_1b:
                cfg = V2TrainConfig(
                    env=pend_env,
                    loss_type=loss,
                    num_envs=16,
                    rollout_len=64,
                    num_updates=200,
                    actor_lr=3e-3,
                    critic_lr=3e-3,
                    gamma=0.95,
                    tau=1.0,
                    state_bias_scale=0.0,
                    adv_norm_mode=norm_mode,
                    reward_scale=c,
                    **kw,
                )
                s = run_condition(cfg)
                s.update(task=task_name, reward_scale=c, method=m_label, loss_type=loss, adv_norm_mode=norm_mode)
                reward_scale_test.append(s)
                print(
                    f"  [1B] {task_name:22s} c={c:6.2f} {m_label:20s} | "
                    f"ret={s['final_return']['iqm']:8.2f} [{s['final_return']['ci_low']:8.2f}, {s['final_return']['ci_high']:8.2f}]",
                    flush=True,
                )
        clear_caches()

    # CartPoleEnv(K=11)
    cp_env = CartPoleEnv(num_actions=11)
    for c in c_scales:
        for m_label, loss, norm_mode in methods_1b:
            cfg = V2TrainConfig(
                env=cp_env,
                loss_type=loss,
                num_envs=16,
                rollout_len=64,
                num_updates=150,
                actor_lr=1e-3,
                critic_lr=1e-3,
                gamma=0.99,
                tau=1.0,
                adv_norm_mode=norm_mode,
                reward_scale=c,
            )
            s = run_condition(cfg)
            s.update(task="CartPole_K11", reward_scale=c, method=m_label, loss_type=loss, adv_norm_mode=norm_mode)
            reward_scale_test.append(s)
            print(
                f"  [1B] CartPole_K11           c={c:6.2f} {m_label:20s} | "
                f"ret={s['final_return']['iqm']:8.2f} [{s['final_return']['ci_low']:8.2f}, {s['final_return']['ci_high']:8.2f}]",
                flush=True,
            )
    clear_caches()

    payload = {
        "experiment": "1_nndiff_and_scale_invariance",
        "num_seeds": len(SEEDS),
        "elapsed_sec": round(time.time() - t0, 2),
        "probe_3a": probe_3a,
        "reward_scale_test": reward_scale_test,
    }
    save_json("nndiff_and_scale_invariance.json", payload)
    return payload


# ======================================================================
# Experiment 2: BC-APRP & Critic-Feat/Skip-Phi Comparison (Gaps 2.2 & 2.3)
# ======================================================================
def run_exp2() -> dict:
    print("=== Experiment 2: bcaprp_and_critic_feat_comparison ===", flush=True)
    t0 = time.time()

    # 2A: Rollout Horizon Truncation Sweep (T in {4, 8, 16, 64}, critic_epochs=1, T*num_updates=5120)
    horizon_sweep = []
    horizon_tasks = [
        ("Acrobot_height", AcrobotEnv(potential="height"), 10.0, 5e-4, 0.01),
        ("UWall_K4_bfs", UWallGridWorldEnv(num_dummy_actions=0, potential="bfs_optimal"), 10.0, 1e-3, 0.05),
    ]
    for task_name, env, beta, alr, ent in horizon_tasks:
        for T in (4, 8, 16, 64):
            num_updates = 5120 // T
            for mode in ("aprp", "bc_aprp", "standard_pbrs"):
                cfg = V2TrainConfig(
                    env=env,
                    loss_type="bipo_chi2_rb",
                    mode=mode,
                    shaping_coef=beta,
                    gamma=0.99,
                    lam=0.95,
                    num_envs=16,
                    rollout_len=T,
                    num_updates=num_updates,
                    actor_lr=alr,
                    critic_lr=1e-3,
                    critic_epochs=1,
                    ent_coef=ent,
                    adv_norm_mode="batch_norm",
                )
                s = run_condition(cfg)
                s.update(task=task_name, rollout_len=T, num_updates=num_updates, beta=beta, mode=mode, loss_type="bipo_chi2_rb")
                horizon_sweep.append(s)
                print(
                    f"  [2A] {task_name:15s} T={T:2d} {mode:13s} | "
                    f"ret={s['final_return']['iqm']:8.3f} [{s['final_return']['ci_low']:8.3f}, {s['final_return']['ci_high']:8.3f}] | "
                    f"eta={s['aprp_eta_final']['iqm']:.3f}",
                    flush=True,
                )
        clear_caches()

    # 2B: Critic-Feat & Critic-Skip Baselines vs BC-APRP
    critic_comparison = []
    comp_tasks = [
        ("UWall_K16_deceptive", UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean"), [1.0, 10.0, 50.0], 120, 1e-3, 0.05),
        ("Acrobot_height", AcrobotEnv(potential="height"), [-10.0, 1.0, 50.0], 100, 5e-4, 0.01),
    ]
    mode_specs = [
        ("standard_pbrs", "standard_pbrs", "beta", 1.0),
        ("critic_feat_phi", "critic_feat_phi", "beta", 1.0),
        ("critic_feat_phi_unit", "critic_feat_phi", "unit", 1.0),
        ("critic_skip_phi_w0", "critic_skip_phi", "beta", 0.0),
        ("critic_skip_phi_w1", "critic_skip_phi", "beta", 1.0),
        ("aprp", "aprp", "beta", 1.0),
        ("bc_aprp", "bc_aprp", "beta", 1.0),
    ]
    for task_name, env, betas, num_updates, alr, ent in comp_tasks:
        for beta in betas:
            for m_label, mode, phi_scale, w0 in mode_specs:
                for loss in ("bipo_chi2_rb", "ppo_clip"):
                    cfg = V2TrainConfig(
                        env=env,
                        loss_type=loss,
                        mode=mode,
                        shaping_coef=beta,
                        gamma=0.99,
                        lam=0.95,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=num_updates,
                        actor_lr=alr,
                        critic_lr=1e-3,
                        ent_coef=ent,
                        adv_norm_mode="batch_norm",
                        critic_phi_scale=phi_scale,
                        critic_skip_w0=w0,
                    )
                    s = run_condition(cfg)
                    s.update(task=task_name, beta=beta, mode_label=m_label, mode=mode, loss_type=loss)
                    critic_comparison.append(s)
                    print(
                        f"  [2B] {task_name:20s} b={beta:5.1f} {m_label:20s} {loss:12s} | "
                        f"ret={s['final_return']['iqm']:8.3f} [{s['final_return']['ci_low']:8.3f}, {s['final_return']['ci_high']:8.3f}]",
                        flush=True,
                    )
        clear_caches()

    payload = {
        "experiment": "2_bcaprp_and_critic_feat_comparison",
        "num_seeds": len(SEEDS),
        "elapsed_sec": round(time.time() - t0, 2),
        "horizon_sweep": horizon_sweep,
        "critic_comparison": critic_comparison,
    }
    save_json("bcaprp_and_critic_feat_comparison.json", payload)
    return payload


# ======================================================================
# Experiment 3: Tau & Epsilon Sensitivity Grid (Gap 3.5)
# ======================================================================
def run_exp3() -> dict:
    print("=== Experiment 3: tau_sensitivity_grid ===", flush=True)
    t0 = time.time()

    tasks = [
        ("Pendulum_K41", DiscretizedPendulumEnv(num_actions=41), dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, ent_coef=0.0)),
        ("UWall_K16", UWallGridWorldEnv(num_dummy_actions=12, potential="none"), dict(num_envs=16, rollout_len=64, num_updates=120, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
        ("CartPole_K11", CartPoleEnv(num_actions=11), dict(num_envs=16, rollout_len=64, num_updates=150, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.0)),
    ]
    taus = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    epsilons = [0.05, 0.1, 0.2, 0.3, 0.5]

    tau_sweep = []
    eps_sweep = []

    for task_name, env, kw in tasks:
        for loss in ("bipo_chi2_rb", "bipo_kl_rb"):
            for tau in taus:
                cfg = V2TrainConfig(
                    env=env,
                    loss_type=loss,
                    tau=tau,
                    clip_eps=0.2,
                    adv_norm_mode="nn_diff",
                    **kw,
                )
                s = run_condition(cfg)
                s.update(task=task_name, loss_type=loss, tau=tau, clip_eps=0.2, adv_norm_mode="nn_diff")
                tau_sweep.append(s)
                print(
                    f"  [3-tau] {task_name:13s} {loss:12s} tau={tau:4.2f} | "
                    f"ret={s['final_return']['iqm']:8.3f} [{s['final_return']['ci_low']:8.3f}, {s['final_return']['ci_high']:8.3f}] | "
                    f"kl={s['exact_kl_final']['iqm']:.4f}",
                    flush=True,
                )

        for loss in ("ppo_clip", "spo"):
            for eps in epsilons:
                cfg = V2TrainConfig(
                    env=env,
                    loss_type=loss,
                    clip_eps=eps,
                    adv_norm_mode="batch_norm",
                    **kw,
                )
                s = run_condition(cfg)
                s.update(task=task_name, loss_type=loss, clip_eps=eps, adv_norm_mode="batch_norm")
                eps_sweep.append(s)
                print(
                    f"  [3-eps] {task_name:13s} {loss:12s} eps={eps:4.2f} | "
                    f"ret={s['final_return']['iqm']:8.3f} [{s['final_return']['ci_low']:8.3f}, {s['final_return']['ci_high']:8.3f}] | "
                    f"kl={s['exact_kl_final']['iqm']:.4f}",
                    flush=True,
                )
        clear_caches()

    payload = {
        "experiment": "3_tau_sensitivity_grid",
        "num_seeds": len(SEEDS),
        "elapsed_sec": round(time.time() - t0, 2),
        "tau_sweep": tau_sweep,
        "eps_sweep": eps_sweep,
    }
    save_json("tau_sensitivity_grid.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["all", "1", "2", "3"], default="all")
    args = parser.parse_args()
    if args.exp in ("all", "1"):
        run_exp1()
    if args.exp in ("all", "2"):
        run_exp2()
    if args.exp in ("all", "3"):
        run_exp3()


if __name__ == "__main__":
    main()
