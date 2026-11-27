"""Experiment Suite for Continuous-Action Diagonal Gaussian Actor-Critics (Gaps 3.2 & 3.4).

Usage:
    python -m src.experiments.run_v2_continuous --suite {clean,pbrs,all} [--seeds 20] [--quick]

Outputs (resumable):
    results/v2_continuous/continuous_clean_benchmarks.json
    results/v2_continuous/continuous_pbrs_benchmarks.json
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
from rliable import metrics as rly_metrics
from scipy.stats import trim_mean

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.continuous_gaussian import (  # noqa: E402
    ContTrainConfig,
    MountainCarContinuousJAX,
    MultiJointSwimmerJAX,
    PendulumContinuousJAX,
    Reacher2DJAX,
    _compiled_continuous,
    train_continuous_multi_seed,
)

OUT_DIR = ROOT / "results" / "v2_continuous"
CLEAN_LOSSES = [
    "ppo_clip",
    "spo",
    "kl_ppo",
    "bipo_chi2_sampled",
    "bipo_chi2_rb",
    "bipo_kl_rb",
]
PBRS_LOSSES = ["ppo_clip", "spo", "bipo_kl_rb"]


def iqm_ci(vals: np.ndarray, reps: int = 2000) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    finite_arr = arr[np.isfinite(arr)]
    if finite_arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    scores = {"m": finite_arr[:, None]}
    pt, ci = rly.get_interval_estimates(
        scores,
        lambda s: np.array([rly_metrics.aggregate_iqm(s)]),
        reps=reps,
    )
    return float(pt["m"][0]), float(ci["m"][0][0]), float(ci["m"][1][0])


def downsample(arr_2d: np.ndarray, n: int = 50) -> dict:
    U = arr_2d.shape[1]
    idx = np.linspace(0, U - 1, min(n, U)).astype(int)
    sub = arr_2d[:, idx]
    finite_rows = sub[np.isfinite(sub).all(axis=1)]
    if finite_rows.shape[0] == 0:
        zeros = [0.0] * sub.shape[1]
        return dict(mean=zeros, q25=zeros, q75=zeros, iqm=zeros)
    return dict(
        mean=finite_rows.mean(0).tolist(),
        q25=np.quantile(finite_rows, 0.25, 0).tolist(),
        q75=np.quantile(finite_rows, 0.75, 0).tolist(),
        iqm=trim_mean(finite_rows, 0.25, axis=0).tolist(),
    )


def summarize_run(metrics: dict, num_updates: int) -> dict:
    m = {k: np.asarray(v, dtype=np.float64) for k, v in metrics.items()}
    ret = m["mean_true_episode_return"]  # [S, U]
    last = max(1, int(round(0.2 * num_updates)))
    per_seed_final = ret[:, -last:].mean(axis=1)
    finite_seeds = np.isfinite(per_seed_final) & np.isfinite(ret).all(axis=1)
    nan_seed_rate = float(1.0 - np.mean(finite_seeds))
    iqm, lo, hi = iqm_ci(per_seed_final)

    def _safe_mean(arr):
        f = arr[np.isfinite(arr)]
        return float(f.mean()) if f.size > 0 else float("nan")

    def _safe_max(arr):
        f = arr[np.isfinite(arr)]
        return float(f.max()) if f.size > 0 else float("nan")

    def _safe_min(arr):
        f = arr[np.isfinite(arr)]
        return float(f.min()) if f.size > 0 else float("nan")

    return dict(
        iqm_final_return=iqm,
        ci95_low=lo,
        ci95_high=hi,
        mean_final_return=_safe_mean(per_seed_final),
        std_final_return=float(np.std(per_seed_final[finite_seeds])) if finite_seeds.any() else float("nan"),
        per_seed_final_returns=[float(x) if np.isfinite(x) else None for x in per_seed_final],
        nan_seed_rate=nan_seed_rate,
        finite=bool(finite_seeds.all()),
        chi2_blowup_frac=_safe_mean(m["chi2_blowup_frac"]),
        max_chi2_blowup_frac=_safe_max(m["chi2_blowup_frac"]),
        peak_max_ratio=_safe_max(m["max_ratio"]),
        mean_max_ratio=_safe_mean(m["max_ratio"]),
        min_min_ratio=_safe_min(m["min_ratio"]),
        mean_exact_kl=_safe_mean(m["exact_kl"]),
        final_exact_kl=_safe_mean(m["exact_kl"][:, -last:]),
        mean_entropy=_safe_mean(m["policy_entropy"][:, -last:]),
        initial_entropy=_safe_mean(m["policy_entropy"][:, : min(3, num_updates)]),
        mean_std=_safe_mean(m["mean_std"][:, -last:]),
        mean_frac_ratio_gt_upper=_safe_mean(m["frac_ratio_gt_upper"]),
        mean_frac_ratio_lt_lower=_safe_mean(m["frac_ratio_lt_lower"]),
        mean_aprp_eta=_safe_mean(m["aprp_eta"]),
        curve=downsample(ret, n=50),
    )


class Store:
    def __init__(self, filename: str):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.path = OUT_DIR / filename
        if self.path.exists():
            with open(self.path) as f:
                self.data = json.load(f)
        else:
            self.data = {"conditions": {}}

    def has(self, key: str) -> bool:
        return key in self.data["conditions"]

    def put(self, key: str, val: dict):
        self.data["conditions"][key] = val
        tmp = str(self.path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)


def run_sweep(store: Store, conds: list[tuple[str, dict, ContTrainConfig]], seeds: list[int]):
    last_env = None
    last_shared = None
    for key, meta, cfg in conds:
        if store.has(key):
            continue
        if last_env is not cfg.env or last_shared != cfg.shared_trunk:
            _compiled_continuous.cache_clear()
            jax.clear_caches()
            last_env = cfg.env
            last_shared = cfg.shared_trunk
        t0 = time.time()
        metrics = train_continuous_multi_seed(cfg, seeds)
        res = summarize_run(metrics, cfg.num_updates)
        res["meta"] = meta
        res["elapsed_sec"] = float(time.time() - t0)
        store.put(key, res)
        print(
            f"{key:60s} iqm={res['iqm_final_return']:9.3f} [{res['ci95_low']:8.3f},{res['ci95_high']:8.3f}] "
            f"kl={res['mean_exact_kl']:.4f} blowup={res['chi2_blowup_frac']:.3f} nan={res['nan_seed_rate']:.2f} "
            f"({res['elapsed_sec']:.1f}s)",
            flush=True,
        )
    _compiled_continuous.cache_clear()
    jax.clear_caches()


def clean_conditions(quick: bool) -> list[tuple[str, dict, ContTrainConfig]]:
    conds = []
    # 1. PendulumContinuousJAX (d_a=1), shared & separate trunk
    pend_env = PendulumContinuousJAX()
    nu_pend = 10 if quick else 60
    for shared in (True, False):
        trunk_tag = "shared" if shared else "separate"
        for loss in CLEAN_LOSSES:
            cfg = ContTrainConfig(
                env=pend_env,
                loss_type=loss,
                mode="standard_pbrs",
                shared_trunk=shared,
                shaping_coef=0.0,
                state_bias_scale=0.0,
                gamma=0.9,
                lam=0.95,
                num_envs=8,
                rollout_len=200,
                num_updates=nu_pend,
                lr=8e-4,
                actor_lr=5e-4,
                critic_lr=1e-3,
                epochs=4,
                actor_epochs=4,
                critic_epochs=4,
                num_minibatches=4,
            )
            conds.append((
                f"pendulum|{trunk_tag}|{loss}",
                dict(env="PendulumContinuousJAX", d_a=1, trunk=trunk_tag, shared_trunk=shared, loss=loss),
                cfg,
            ))

    # 2. Reacher2DJAX (d_a=2), shared & separate trunk
    reach_env = Reacher2DJAX()
    nu_reach = 10 if quick else 60
    for shared in (True, False):
        trunk_tag = "shared" if shared else "separate"
        for loss in CLEAN_LOSSES:
            cfg = ContTrainConfig(
                env=reach_env,
                loss_type=loss,
                mode="standard_pbrs",
                shared_trunk=shared,
                shaping_coef=0.0,
                state_bias_scale=0.0,
                gamma=0.95,
                lam=0.95,
                num_envs=8,
                rollout_len=100,
                num_updates=nu_reach,
                lr=5e-4,
                actor_lr=5e-4,
                critic_lr=1e-3,
                epochs=4,
                actor_epochs=4,
                critic_epochs=4,
                num_minibatches=4,
            )
            conds.append((
                f"reacher|{trunk_tag}|{loss}",
                dict(env="Reacher2DJAX", d_a=2, trunk=trunk_tag, shared_trunk=shared, loss=loss),
                cfg,
            ))

    # 3. MultiJointSwimmerJAX (d_a in {2, 6, 12}), shared trunk, clean uninjected
    nu_swim = 10 if quick else 50
    for da in (2, 6, 12):
        swim_env = MultiJointSwimmerJAX(num_joints=da)
        for loss in CLEAN_LOSSES:
            cfg = ContTrainConfig(
                env=swim_env,
                loss_type=loss,
                mode="standard_pbrs",
                shared_trunk=True,
                shaping_coef=0.0,
                state_bias_scale=0.0,
                gamma=0.99,
                lam=0.95,
                num_envs=8,
                rollout_len=250,
                num_updates=nu_swim,
                lr=5e-4,
                epochs=3,
                num_minibatches=4,
            )
            conds.append((
                f"swimmer|da={da}|shared|{loss}",
                dict(env="MultiJointSwimmerJAX", d_a=da, trunk="shared", shared_trunk=True, loss=loss),
                cfg,
            ))

    return conds


def pbrs_conditions(quick: bool) -> list[tuple[str, dict, ContTrainConfig]]:
    conds = []
    nu_reach = 10 if quick else 60
    nu_mc = 10 if quick else 50

    reach_specs = [
        ("reacher_deceptive_joint", "deceptive_joint", 10.0),
        ("reacher_tip_dist_neg", "tip_dist", -10.0),
    ]
    for env_label, pot, beta in reach_specs:
        env = Reacher2DJAX(potential=pot)
        for mode in ("standard_pbrs", "bc_aprp"):
            for loss in PBRS_LOSSES:
                cfg = ContTrainConfig(
                    env=env,
                    loss_type=loss,
                    mode=mode,
                    shared_trunk=True,
                    shaping_coef=beta,
                    state_bias_scale=0.0,
                    gamma=0.95,
                    lam=0.95,
                    num_envs=8,
                    rollout_len=100,
                    num_updates=nu_reach,
                    lr=5e-4,
                    epochs=4,
                    num_minibatches=4,
                )
                conds.append((
                    f"{env_label}|beta={beta:+.0f}|{mode}|{loss}",
                    dict(env="Reacher2DJAX", potential=pot, beta=beta, mode=mode, loss=loss),
                    cfg,
                ))

    mc_specs = [
        ("mountaincar_energy", "energy", 10.0),
        ("mountaincar_deceptive_pos", "deceptive_position", 10.0),
    ]
    for env_label, pot, beta in mc_specs:
        env = MountainCarContinuousJAX(potential=pot)
        for mode in ("standard_pbrs", "bc_aprp"):
            for loss in PBRS_LOSSES:
                cfg = ContTrainConfig(
                    env=env,
                    loss_type=loss,
                    mode=mode,
                    shared_trunk=True,
                    shaping_coef=beta,
                    state_bias_scale=0.0,
                    gamma=0.99,
                    lam=0.95,
                    num_envs=8,
                    rollout_len=300,
                    num_updates=nu_mc,
                    lr=5e-4,
                    epochs=3,
                    num_minibatches=4,
                )
                conds.append((
                    f"{env_label}|beta={beta:+.0f}|{mode}|{loss}",
                    dict(env="MountainCarContinuousJAX", potential=pot, beta=beta, mode=mode, loss=loss),
                    cfg,
                ))

    return conds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["clean", "pbrs", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    prefix = "_quick_" if args.quick else ""

    if args.suite in ("clean", "all"):
        print("=== Running Clean Continuous Gaussian Benchmarks ===", flush=True)
        run_sweep(Store(f"{prefix}continuous_clean_benchmarks.json"), clean_conditions(args.quick), seeds)

    if args.suite in ("pbrs", "all"):
        print("=== Running Continuous PBRS vs BC-APRP Benchmarks ===", flush=True)
        run_sweep(Store(f"{prefix}continuous_pbrs_benchmarks.json"), pbrs_conditions(args.quick), seeds)
