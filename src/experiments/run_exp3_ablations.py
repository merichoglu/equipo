"""Side-branch ablations & limits (Probes 3A, 3B, 3C) with 20 seeds and rliable IQM + 95% CIs."""
from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from rliable import library as rly
from rliable import metrics as rmetrics

from src.rl.algorithms import TrainConfig, _compiled, train_multi_seed
from src.rl.envs import (
    CartPoleEnv,
    ContextualBanditEnv,
    MountainCarSparseEnv,
    UWallGridWorldEnv,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp3_ablations")
SEEDS = np.arange(20, dtype=np.uint32)


def iqm_ci(arr_1d: np.ndarray, reps: int = 1000) -> dict:
    """Compute rliable IQM + 95% bootstrap CI from a 1D array of 20 seed scores."""
    vals = np.asarray(arr_1d, dtype=np.float64)[:, None]
    iqm_d, ci_d = rly.get_interval_estimates(
        {"s": vals}, lambda x: np.array([rmetrics.aggregate_iqm(x)]), reps=reps
    )
    return {
        "iqm": float(iqm_d["s"][0]),
        "ci_low": float(ci_d["s"][0, 0]),
        "ci_high": float(ci_d["s"][1, 0]),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }


def bandit_optimal_ep_return(env: ContextualBanditEnv) -> float:
    opt_step = float(jnp.mean(env.V0 + env.A[jnp.arange(env.S), env.best.astype(jnp.int32)]))
    return opt_step * env.horizon


def run_and_summarize(cfg: TrainConfig, opt_ret: float | None = None) -> dict:
    m = train_multi_seed(cfg, SEEDS)
    jax.block_until_ready(m)
    m_np = {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}

    ret = m_np["mean_true_episode_return"]  # [20, T]
    final_ret = ret[:, -5:].mean(axis=1)
    early_end = max(1, ret.shape[1] // 4)
    mid_end = max(2, ret.shape[1] // 2)

    out = {
        "final_return": iqm_ci(final_ret),
        "early_return": iqm_ci(ret[:, :early_end].mean(axis=1)),
        "mid_return": iqm_ci(ret[:, early_end:mid_end].mean(axis=1)),
        "auc_return": iqm_ci(ret.mean(axis=1)),
        "exact_kl_final": iqm_ci(m_np["exact_kl"][:, -5:].mean(axis=1)),
        "exact_kl_peak": iqm_ci(m_np["exact_kl"].max(axis=1)),
        "policy_entropy_final": iqm_ci(m_np["policy_entropy"][:, -5:].mean(axis=1)),
        "max_ratio_peak": iqm_ci(m_np["max_ratio"].max(axis=1)),
        "max_ratio_final": iqm_ci(m_np["max_ratio"][:, -5:].mean(axis=1)),
        "critic_mse_final": iqm_ci(m_np["critic_mse"][:, -5:].mean(axis=1)),
        "aprp_eta_u0": iqm_ci(m_np["aprp_eta"][:, 0]),
        "aprp_eta_u10": iqm_ci(m_np["aprp_eta"][:, min(10, ret.shape[1] - 1)]),
        "aprp_eta_final": iqm_ci(m_np["aprp_eta"][:, -1]),
        "return_curve_iqm": [float(rmetrics.aggregate_iqm(ret[:, t : t + 1])) for t in range(0, ret.shape[1], max(1, ret.shape[1] // 20))],
        "eta_curve_mean": [float(m_np["aprp_eta"][:, t].mean()) for t in range(0, ret.shape[1], max(1, ret.shape[1] // 20))],
    }
    if opt_ret is not None:
        out["optimal_return"] = float(opt_ret)
        out["optimality_gap"] = iqm_ci(opt_ret - final_ret)
    _compiled.cache_clear()
    jax.clear_caches()
    return out


# ======================================================================
# Probe 3A: Between-State Variance Inflation in Global Batch Normalization
# ======================================================================
def run_probe_3a() -> dict:
    print("=== Running Probe 3A: norm_and_scale_ablation ===")
    t0 = time.time()
    offset_scales = [0.0, 5.0, 25.0, 100.0]
    losses = ["ppo_clip", "spo", "bipo_chi2_rb"]
    norm_modes = [
        {"label": "batch_norm", "adv_norm_mode": "batch_norm", "scale_mode": "batch_std", "center_adv": True},
        {"label": "td_scale_centered", "adv_norm_mode": "td_scale", "scale_mode": "td", "center_adv": True},
        {"label": "td_scale_uncentered", "adv_norm_mode": "td_scale", "scale_mode": "td", "center_adv": False},
        {"label": "none", "adv_norm_mode": "none", "scale_mode": "none", "center_adv": True},
    ]

    results = []
    for off in offset_scales:
        env = ContextualBanditEnv(num_actions=32, offset_scale=off)
        opt_ret = bandit_optimal_ep_return(env)
        for loss in losses:
            for nm in norm_modes:
                cfg = TrainConfig(
                    env=env,
                    loss_type=loss,
                    critic_epochs=1,
                    num_envs=16,
                    rollout_len=32,
                    num_updates=80,
                    actor_lr=3e-3,
                    critic_lr=1e-3,
                    adv_norm_mode=nm["adv_norm_mode"],
                    scale_mode=nm["scale_mode"],
                    center_adv=nm["center_adv"],
                )
                s = run_and_summarize(cfg, opt_ret=opt_ret)
                s.update(offset_scale=off, loss_type=loss, norm_label=nm["label"], lam=0.95, gamma=0.99)
                results.append(s)
                print(
                    f"  [3A] off={off:5.1f} {loss:12s} {nm['label']:19s} | "
                    f"gap={s['optimality_gap']['iqm']:6.2f} [{s['optimality_gap']['ci_low']:6.2f}, {s['optimality_gap']['ci_high']:6.2f}] | "
                    f"kl={s['exact_kl_final']['iqm']:.4f}"
                )

    # Sub-ablation: when does td_scale struggle? High gamma*lam at offset_scale=100.0
    lam_ablation = []
    env100 = ContextualBanditEnv(num_actions=32, offset_scale=100.0)
    opt100 = bandit_optimal_ep_return(env100)
    for lam in [0.0, 0.5, 0.95, 0.99]:
        for nm in norm_modes[:2]:  # batch_norm vs td_scale_centered
            cfg = TrainConfig(
                env=env100,
                loss_type="bipo_chi2_rb",
                critic_epochs=1,
                num_envs=16,
                rollout_len=32,
                num_updates=80,
                actor_lr=3e-3,
                critic_lr=1e-3,
                lam=lam,
                adv_norm_mode=nm["adv_norm_mode"],
                scale_mode=nm["scale_mode"],
                center_adv=nm["center_adv"],
            )
            s = run_and_summarize(cfg, opt_ret=opt100)
            s.update(offset_scale=100.0, loss_type="bipo_chi2_rb", norm_label=nm["label"], lam=lam, gamma=0.99)
            lam_ablation.append(s)
            print(
                f"  [3A-lam] lam={lam:.2f} {nm['label']:19s} | "
                f"gap={s['optimality_gap']['iqm']:6.2f} | kl={s['exact_kl_final']['iqm']:.4f}"
            )

    payload = {
        "probe": "3A_norm_and_scale_ablation",
        "elapsed_sec": round(time.time() - t0, 2),
        "num_seeds": len(SEEDS),
        "main_sweep": results,
        "lam_ablation_offset100": lam_ablation,
    }
    with open(os.path.join(OUT_DIR, "norm_and_scale_ablation.json"), "w") as f:
        json.dump(payload, f, indent=2)
    return payload


# ======================================================================
# Probe 3B: Multi-Epoch Sample-Noise Overfitting Boundary
# ======================================================================
def run_probe_3b() -> dict:
    print("=== Running Probe 3B: epoch_and_noise_boundary ===")
    t0 = time.time()
    epochs_list = [1, 4, 8, 16, 32]
    losses = ["ppo_clip", "spo", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]

    bandit_results = []
    b_env = ContextualBanditEnv(num_actions=32, hetero_noise=True, noise_high=3.0)
    b_opt = bandit_optimal_ep_return(b_env)
    for ep in epochs_list:
        for loss in losses:
            cfg = TrainConfig(
                env=b_env,
                loss_type=loss,
                actor_epochs=ep,
                num_envs=16,
                rollout_len=32,
                num_updates=80,
                actor_lr=3e-3,
                critic_lr=1e-3,
            )
            s = run_and_summarize(cfg, opt_ret=b_opt)
            s.update(env="ContextualBandit_K32_noise3", actor_epochs=ep, loss_type=loss)
            bandit_results.append(s)
            print(
                f"  [3B-Bandit] ep={ep:2d} {loss:12s} | "
                f"gap={s['optimality_gap']['iqm']:6.2f} | "
                f"kl_final={s['exact_kl_final']['iqm']:.4f} | kl_peak={s['exact_kl_peak']['iqm']:.4f} | "
                f"ent={s['policy_entropy_final']['iqm']:.3f}"
            )

    cartpole_results = []
    cp_env = CartPoleEnv(num_actions=11)
    for ep in epochs_list:
        for loss in losses:
            cfg = TrainConfig(
                env=cp_env,
                loss_type=loss,
                actor_epochs=ep,
                num_envs=16,
                rollout_len=64,
                num_updates=100,
                actor_lr=1e-3,
                critic_lr=1e-3,
            )
            s = run_and_summarize(cfg, opt_ret=500.0)
            s.update(env="CartPole_K11", actor_epochs=ep, loss_type=loss)
            cartpole_results.append(s)
            print(
                f"  [3B-CartPole] ep={ep:2d} {loss:12s} | "
                f"ret={s['final_return']['iqm']:6.1f} [{s['final_return']['ci_low']:6.1f}, {s['final_return']['ci_high']:6.1f}] | "
                f"kl_final={s['exact_kl_final']['iqm']:.4f} | kl_peak={s['exact_kl_peak']['iqm']:.4f}"
            )

    payload = {
        "probe": "3B_epoch_and_noise_boundary",
        "elapsed_sec": round(time.time() - t0, 2),
        "num_seeds": len(SEEDS),
        "bandit": bandit_results,
        "cartpole": cartpole_results,
    }
    with open(os.path.join(OUT_DIR, "epoch_and_noise_boundary.json"), "w") as f:
        json.dump(payload, f, indent=2)
    return payload


# ======================================================================
# Probe 3C: Cold-Start Sparse-Reward Tradeoff (aprp vs eb_aprp vs standard_pbrs)
# ======================================================================
def run_probe_3c() -> dict:
    print("=== Running Probe 3C: cold_start_aprp_tradeoff ===")
    t0 = time.time()
    modes = ["standard_pbrs", "aprp", "eb_aprp"]
    losses = ["bipo_chi2_rb", "ppo_clip"]
    betas = [1.0, 20.0]

    mc_results = []
    for pot_kind, pot_name in [("helpful", "energy"), ("deceptive", "deceptive_position")]:
        env = MountainCarSparseEnv(num_actions=3, potential=pot_name)
        for beta in betas:
            for mode in modes:
                for loss in losses:
                    cfg = TrainConfig(
                        env=env,
                        loss_type=loss,
                        mode=mode,
                        shaping_coef=beta,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=120,
                        actor_lr=1e-3,
                        critic_lr=1e-3,
                    )
                    s = run_and_summarize(cfg)
                    s.update(env="MountainCarSparse", potential_kind=pot_kind, potential=pot_name, beta=beta, mode=mode, loss_type=loss)
                    mc_results.append(s)
                    print(
                        f"  [3C-MC] {pot_kind:9s} b={beta:4.1f} {mode:13s} {loss:12s} | "
                        f"early={s['early_return']['iqm']:.3f} final={s['final_return']['iqm']:.3f} "
                        f"[{s['final_return']['ci_low']:.3f}, {s['final_return']['ci_high']:.3f}] | "
                        f"eta0={s['aprp_eta_u0']['iqm']:.3f} eta_end={s['aprp_eta_final']['iqm']:.3f}"
                    )

    uw_results = []
    for pot_kind, pot_name in [("helpful", "bfs_optimal"), ("deceptive", "deceptive_euclidean")]:
        env = UWallGridWorldEnv(potential=pot_name)
        for beta in betas:
            for mode in modes:
                for loss in losses:
                    cfg = TrainConfig(
                        env=env,
                        loss_type=loss,
                        mode=mode,
                        shaping_coef=beta,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=100,
                        actor_lr=1e-3,
                        critic_lr=1e-3,
                    )
                    s = run_and_summarize(cfg)
                    s.update(env="UWallGridWorld", potential_kind=pot_kind, potential=pot_name, beta=beta, mode=mode, loss_type=loss)
                    uw_results.append(s)
                    print(
                        f"  [3C-UW] {pot_kind:9s} b={beta:4.1f} {mode:13s} {loss:12s} | "
                        f"early={s['early_return']['iqm']:.3f} final={s['final_return']['iqm']:.3f} "
                        f"[{s['final_return']['ci_low']:.3f}, {s['final_return']['ci_high']:.3f}] | "
                        f"eta0={s['aprp_eta_u0']['iqm']:.3f} eta_end={s['aprp_eta_final']['iqm']:.3f}"
                    )

    payload = {
        "probe": "3C_cold_start_aprp_tradeoff",
        "elapsed_sec": round(time.time() - t0, 2),
        "num_seeds": len(SEEDS),
        "mountaincar": mc_results,
        "uwall": uw_results,
    }
    with open(os.path.join(OUT_DIR, "cold_start_aprp_tradeoff.json"), "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=["all", "3a", "3b", "3c"], default="all")
    args = parser.parse_args()
    if args.probe in ("all", "3a"):
        run_probe_3a()
    if args.probe in ("all", "3b"):
        run_probe_3b()
    if args.probe in ("all", "3c"):
        run_probe_3c()


if __name__ == "__main__":
    main()
