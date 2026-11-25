"""Experiment Suite 2: Potential-Based Reward Shaping Leakage, Scale Sensitivity, & Deceptive Traps."""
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
from rliable import metrics as rly_metrics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.algorithms import TrainConfig, _compiled, train_multi_seed
from src.rl.envs import (
    AcrobotEnv,
    CartPoleEnv,
    MountainCarSparseEnv,
    UWallGridWorldEnv,
)

SEEDS = list(range(20))
OUT_DIR = ROOT / "results" / "exp2_pbrs"


def _iqm_and_ci(vals: np.ndarray, reps: int = 2000) -> tuple[float, float, float]:
    """Compute rliable IQM and 95% stratified bootstrap CI over [N] seed values."""
    arr = np.asarray(vals, dtype=np.float64)[:, None]
    iqm_dict, ci_dict = rly.get_interval_estimates(
        {"method": arr},
        lambda x: np.array([rly_metrics.aggregate_iqm(x)]),
        reps=reps,
    )
    return float(iqm_dict["method"][0]), float(ci_dict["method"][0, 0]), float(ci_dict["method"][1, 0])


def _downsample_curve(arr_2d: np.ndarray, num_points: int = 50) -> dict:
    """Downsample [num_seeds, num_updates] into 50-point summary curves."""
    num_updates = arr_2d.shape[1]
    bins = np.array_split(np.arange(num_updates), num_points)
    binned = np.stack([arr_2d[:, idx].mean(axis=1) for idx in bins], axis=1)  # [num_seeds, 50]
    iqm_vals = []
    for j in range(num_points):
        col = binned[:, j : j + 1]
        iqm_vals.append(float(rly_metrics.aggregate_iqm(col)))
    return {
        "updates": [int(idx[-1] + 1) for idx in bins],
        "mean": [float(x) for x in binned.mean(axis=0)],
        "q25": [float(x) for x in np.percentile(binned, 25, axis=0)],
        "q75": [float(x) for x in np.percentile(binned, 75, axis=0)],
        "iqm": iqm_vals,
    }


def summarize_run(metrics_dict: dict, num_updates: int) -> dict:
    """Extract all required statistics and 50-point learning curves from train_multi_seed output."""
    ret = np.asarray(metrics_dict["mean_true_episode_return"], dtype=np.float64)
    tail_k = max(1, num_updates // 5)  # final 20% of updates
    per_seed_final = ret[:, -tail_k:].mean(axis=1)
    iqm, ci_low, ci_high = _iqm_and_ci(per_seed_final)

    max_ratio = np.asarray(metrics_dict["max_ratio"], dtype=np.float64)
    exact_kl = np.asarray(metrics_dict["exact_kl"], dtype=np.float64)
    entropy = np.asarray(metrics_dict["policy_entropy"], dtype=np.float64)
    aprp_eta = np.asarray(metrics_dict["aprp_eta"], dtype=np.float64)

    return {
        "iqm_final_return": iqm,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "mean_final_return": float(per_seed_final.mean()),
        "std_final_return": float(per_seed_final.std()),
        "per_seed_final_returns": [float(x) for x in per_seed_final],
        "mean_max_ratio": float(max_ratio.mean()),
        "mean_exact_kl": float(exact_kl.mean()),
        "mean_entropy": float(entropy.mean()),
        "mean_aprp_eta": float(aprp_eta.mean()),
        "learning_curve_50": _downsample_curve(ret, num_points=50),
    }


def run_condition(label: str, cfg: TrainConfig, meta: dict) -> dict:
    """Run 20-seed training for a single TrainConfig and return structured record."""
    t0 = time.time()
    m = train_multi_seed(cfg, SEEDS)
    res = summarize_run(m, cfg.num_updates)
    dt = time.time() - t0
    print(
        f"[{label}] IQM={res['iqm_final_return']:.3f} "
        f"[{res['ci95_low']:.3f}, {res['ci95_high']:.3f}] "
        f"eta={res['mean_aprp_eta']:.3f} ({dt:.2f}s)",
        flush=True,
    )
    return {**meta, **res, "elapsed_sec": float(dt)}


def clear_jax_caches() -> None:
    _compiled.cache_clear()
    jax.clear_caches()


def run_suite_2a() -> dict:
    """Suite 2A: UWallGridWorldEnv Potential x Scale x GAE Lambda Factorial."""
    print("=== Running Suite 2A: UWallGridWorldEnv ===", flush=True)
    factorial_results = []
    potentials_and_betas = [
        ("none", 0.0),
        ("bfs_optimal", 1.0),
        ("bfs_optimal", 10.0),
        ("bfs_optimal", 50.0),
        ("bfs_optimal", -10.0),
        ("deceptive_euclidean", 1.0),
        ("deceptive_euclidean", 10.0),
        ("deceptive_euclidean", 50.0),
        ("deceptive_euclidean", -10.0),
        ("oscillatory", 5.0),
        ("oscillatory", 25.0),
    ]
    surrogates = ("ppo_clip", "spo", "bipo_chi2_rb")
    modes = ("standard_pbrs", "aprp")

    for pot, beta in potentials_and_betas:
        env = UWallGridWorldEnv(num_dummy_actions=0, potential=pot)
        for loss_type in surrogates:
            for mode in modes:
                cfg = TrainConfig(
                    env=env,
                    loss_type=loss_type,
                    mode=mode,
                    shaping_coef=beta,
                    gamma=0.99,
                    lam=0.95,
                    num_envs=16,
                    rollout_len=64,
                    num_updates=80,
                    actor_lr=1e-3,
                    critic_lr=1e-3,
                    ent_coef=0.05,
                )
                meta = {
                    "env": "UWallGridWorldEnv",
                    "num_actions": env.num_actions,
                    "num_dummy_actions": 0,
                    "potential": pot,
                    "beta": beta,
                    "lam": 0.95,
                    "loss_type": loss_type,
                    "mode": mode,
                }
                label = f"2A-fact|{pot}|b={beta}|{loss_type}|{mode}"
                factorial_results.append(run_condition(label, cfg, meta))
        clear_jax_caches()

    # GAE Lambda Leakage Sweep (K=4 and K=16)
    lambda_sweep_results = []
    sweep_specs = [
        ("deceptive_euclidean", 10.0),
        ("bfs_optimal", 25.0),
    ]
    lambdas = (0.50, 0.80, 0.95, 0.99, 1.0)
    methods_2x2 = [
        ("ppo_clip", "standard_pbrs"),
        ("bipo_chi2_rb", "standard_pbrs"),
        ("ppo_clip", "aprp"),
        ("bipo_chi2_rb", "aprp"),
    ]
    for num_dummy, num_updates in [(0, 80), (12, 160)]:
        for pot, beta in sweep_specs:
            env = UWallGridWorldEnv(num_dummy_actions=num_dummy, potential=pot)
            for lam in lambdas:
                for loss_type, mode in methods_2x2:
                    cfg = TrainConfig(
                        env=env,
                        loss_type=loss_type,
                        mode=mode,
                        shaping_coef=beta,
                        gamma=0.99,
                        lam=lam,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=num_updates,
                        actor_lr=1e-3,
                        critic_lr=1e-3,
                        ent_coef=0.05,
                    )
                    meta = {
                        "env": "UWallGridWorldEnv",
                        "num_actions": env.num_actions,
                        "num_dummy_actions": num_dummy,
                        "potential": pot,
                        "beta": beta,
                        "lam": lam,
                        "loss_type": loss_type,
                        "mode": mode,
                    }
                    label = f"2A-lam|K={env.num_actions}|{pot}|b={beta}|lam={lam}|{loss_type}|{mode}"
                    lambda_sweep_results.append(run_condition(label, cfg, meta))
            clear_jax_caches()

    payload = {
        "suite": "2A_uwall_pbrs",
        "num_seeds": len(SEEDS),
        "factorial": factorial_results,
        "lambda_sweep": lambda_sweep_results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "uwall_pbrs.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}", flush=True)
    return payload


def run_suite_2b() -> dict:
    """Suite 2B: Classic Control Shaped & Deceptive Suite."""
    print("=== Running Suite 2B: Classic Control ===", flush=True)
    surrogates = ("ppo_clip", "spo", "bipo_chi2_rb")

    # 1. CartPoleEnv(num_actions=11)
    cartpole_results = []
    for pot in ("deceptive_pos", "helpful_angle"):
        env = CartPoleEnv(num_actions=11, potential=pot)
        for beta in (0.0, 5.0, 25.0, -10.0):
            for loss_type in surrogates:
                for mode in ("standard_pbrs", "aprp"):
                    cfg = TrainConfig(
                        env=env,
                        loss_type=loss_type,
                        mode=mode,
                        shaping_coef=beta,
                        gamma=0.99,
                        lam=0.95,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=80,
                        actor_lr=5e-4,
                        critic_lr=1e-3,
                        ent_coef=0.01,
                    )
                    meta = {
                        "env": "CartPoleEnv",
                        "num_actions": 11,
                        "potential": pot,
                        "beta": beta,
                        "loss_type": loss_type,
                        "mode": mode,
                    }
                    label = f"2B-cp|{pot}|b={beta}|{loss_type}|{mode}"
                    cartpole_results.append(run_condition(label, cfg, meta))
        clear_jax_caches()

    # 2. AcrobotEnv(potential="height")
    acrobot_results = []
    env_acro = AcrobotEnv(potential="height")
    for beta in (0.0, 1.0, 10.0, 50.0, -10.0):
        for loss_type in surrogates:
            for mode in ("standard_pbrs", "aprp"):
                cfg = TrainConfig(
                    env=env_acro,
                    loss_type=loss_type,
                    mode=mode,
                    shaping_coef=beta,
                    gamma=0.99,
                    lam=0.95,
                    num_envs=16,
                    rollout_len=64,
                    num_updates=100,
                    actor_lr=5e-4,
                    critic_lr=1e-3,
                    ent_coef=0.01,
                )
                meta = {
                    "env": "AcrobotEnv",
                    "num_actions": 3,
                    "potential": "height",
                    "beta": beta,
                    "loss_type": loss_type,
                    "mode": mode,
                }
                label = f"2B-acro|height|b={beta}|{loss_type}|{mode}"
                acrobot_results.append(run_condition(label, cfg, meta))
    clear_jax_caches()

    # 3. MountainCarSparseEnv(num_actions=3)
    mountaincar_results = []
    for pot in ("energy", "deceptive_position"):
        env_mc = MountainCarSparseEnv(num_actions=3, potential=pot)
        for beta in (0.0, 1.0, 10.0):
            for loss_type in surrogates:
                for mode in ("standard_pbrs", "aprp", "eb_aprp"):
                    cfg = TrainConfig(
                        env=env_mc,
                        loss_type=loss_type,
                        mode=mode,
                        shaping_coef=beta,
                        gamma=0.99,
                        lam=0.95,
                        num_envs=16,
                        rollout_len=64,
                        num_updates=150,
                        actor_lr=1e-3,
                        critic_lr=1e-3,
                        ent_coef=0.03,
                    )
                    meta = {
                        "env": "MountainCarSparseEnv",
                        "num_actions": 3,
                        "potential": pot,
                        "beta": beta,
                        "loss_type": loss_type,
                        "mode": mode,
                    }
                    label = f"2B-mc|{pot}|b={beta}|{loss_type}|{mode}"
                    mountaincar_results.append(run_condition(label, cfg, meta))
        clear_jax_caches()

    payload = {
        "suite": "2B_classic_control_pbrs",
        "num_seeds": len(SEEDS),
        "cartpole": cartpole_results,
        "acrobot": acrobot_results,
        "mountaincar": mountaincar_results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "classic_control_pbrs.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["all", "2a", "2b"], default="all")
    args = parser.parse_args()

    t_start = time.time()
    if args.suite in ("all", "2a"):
        run_suite_2a()
    if args.suite in ("all", "2b"):
        run_suite_2b()
    print(f"Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
