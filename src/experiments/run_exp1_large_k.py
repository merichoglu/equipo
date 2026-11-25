"""Experiment Suite 1: action-cardinality and baseline-shift non-invariance in neural RL.

Usage:  python -m src.experiments.run_exp1_large_k --suite {bandit,pendulum,cartpole,merge} [--seeds 20] [--quick]
Each suite writes results incrementally (resumable) to results/exp1_large_k/.
"""
import argparse
import json
import os
import sys
import time

import jax
import numpy as np
from rliable import library as rly
from rliable import metrics as rlm
from scipy.stats import trim_mean

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.rl import algorithms as A  # noqa: E402
from src.rl import envs as E  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "exp1_large_k")
LOSSES = ["ppo_clip", "spo", "kl_ppo", "a2c", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]


def optimal_reward(env):
    # env.best is stored as float32 in envs.py (latent bug in optimal_expected_reward), so index with int cast.
    idx = np.arange(env.S)
    return float(np.mean(np.asarray(env.V0) + np.asarray(env.A)[idx, np.asarray(env.best).astype(int)]))


def iqm_ci(x, reps=2000):
    scores = {"m": np.asarray(x, np.float64)[:, None]}
    pt, ci = rly.get_interval_estimates(scores, lambda s: np.array([rlm.aggregate_iqm(s)]), reps=reps)
    return float(pt["m"][0]), float(ci["m"][0][0]), float(ci["m"][1][0])


def downsample(x, n=50):
    idx = np.linspace(0, x.shape[1] - 1, n).astype(int)
    return x[:, idx]


def run_condition(cfg, seeds, scale=1.0):
    m = {k: np.asarray(v) for k, v in A.train_multi_seed(cfg, seeds).items()}
    ret = m["mean_true_episode_return"] * scale  # [S, U]
    U = ret.shape[1]
    last = max(1, int(round(0.2 * U)))
    final = ret[:, -last:].mean(1)
    iqm, lo, hi = iqm_ci(final)
    curve = downsample(ret)
    res = dict(iqm_final_return=iqm, ci95_low=lo, ci95_high=hi, mean_final_return=float(final.mean()),
               std_final_return=float(final.std()), per_seed_final_returns=final.tolist(),
               peak_max_ratio=float(m["max_ratio"].max()), mean_max_ratio=float(m["max_ratio"].mean()),
               final_mean_max_ratio=float(m["max_ratio"][:, -last:].mean()),
               min_min_ratio=float(m["min_ratio"].min()),
               mean_exact_kl=float(m["exact_kl"].mean()), final_exact_kl=float(m["exact_kl"][:, -last:].mean()),
               mean_entropy=float(m["policy_entropy"][:, -last:].mean()),
               initial_entropy=float(m["policy_entropy"][:, :3].mean()),
               mean_frac_ratio_gt_upper=float(m["frac_ratio_gt_upper"].mean()),
               mean_frac_ratio_lt_lower=float(m["frac_ratio_lt_lower"].mean()),
               mean_aprp_eta=float(m["aprp_eta"].mean()),
               curve=dict(mean=curve.mean(0).tolist(), q25=np.quantile(curve, .25, 0).tolist(),
                          q75=np.quantile(curve, .75, 0).tolist(), iqm=trim_mean(curve, 0.25, axis=0).tolist()),
               finite=bool(all(np.isfinite(v).all() for v in m.values())))
    return res


class Store:
    def __init__(self, name):
        os.makedirs(OUT, exist_ok=True)
        self.path = os.path.join(OUT, name)
        self.data = json.load(open(self.path)) if os.path.exists(self.path) else {"conditions": {}}

    def has(self, k): return k in self.data["conditions"]

    def put(self, k, v):
        self.data["conditions"][k] = v
        json.dump(self.data, open(self.path + ".tmp", "w"))
        os.replace(self.path + ".tmp", self.path)


def sweep(store, conds, seeds, quick):
    """conds: list of (key, meta, cfg, scale)."""
    last_env = None
    for key, meta, cfg, scale in conds:
        if store.has(key):
            continue
        t = time.time()
        res = run_condition(cfg, seeds, scale)
        res["meta"] = meta
        store.put(key, res)
        print(f"{key:70s} iqm={res['iqm_final_return']:9.3f} [{res['ci95_low']:.3f},{res['ci95_high']:.3f}] "
              f"maxr={res['peak_max_ratio']:.2f} kl={res['mean_exact_kl']:.4f} H={res['mean_entropy']:.3f} "
              f"({time.time() - t:.1f}s)", flush=True)
        if last_env is not cfg.env:
            A._compiled.cache_clear(); jax.clear_caches(); last_env = cfg.env
    A._compiled.cache_clear(); jax.clear_caches()


# ----------------------------------------------------------------------
def bandit_conditions(quick):
    nu = 20 if quick else 150
    base = dict(num_envs=16, rollout_len=32, num_updates=nu, actor_lr=3e-3, critic_lr=1e-3)
    conds = []
    for K in (4, 16, 64, 128):
        env = E.ContextualBanditEnv(num_actions=K, offset_scale=5.0, hetero_noise=True)
        opt = 64 * optimal_reward(env)
        for bias in ([0.0, 3.0, -3.0] if K in (16, 64) else [0.0]):
            for loss in LOSSES:
                cfg = A.TrainConfig(env=env, loss_type=loss, state_bias_scale=bias, **base)
                conds.append((f"bandit|K={K}|bias={bias}|{loss}",
                              dict(K=K, state_bias_scale=bias, loss=loss, optimal_return=opt, sweep="bias" if K in (16, 64) else "K"),
                              cfg, 1.0))
    return conds


PEND = dict(num_envs=16, rollout_len=64, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, ent_coef=0.0)  # calibrated: PPO-clip K=21 reaches ~-200


def pendulum_conditions(quick):
    nu = 20 if quick else 250
    conds = []
    for K in (5, 11, 21, 41, 81):
        env = E.DiscretizedPendulumEnv(K)
        for pert, kw in (("clean", {}), ("lag_bias", dict(critic_epochs=1, state_bias_scale=2.0))):
            for loss in LOSSES:
                cfg = A.TrainConfig(env=env, loss_type=loss, num_updates=nu, **{**PEND, **kw})
                conds.append((f"pendulum|K={K}|{pert}|{loss}", dict(K=K, setting=pert, loss=loss), cfg, 1.0))
    return conds


def cartpole_conditions(quick):
    nu = 20 if quick else 200
    conds = []
    for K in (2, 11):
        env = E.CartPoleEnv(num_actions=K)
        for loss in LOSSES:
            cfg = A.TrainConfig(env=env, loss_type=loss, num_envs=16, rollout_len=64, num_updates=nu,
                                actor_lr=1e-3, critic_lr=1e-3, gamma=0.99)
            conds.append((f"cartpole|K={K}|{loss}", dict(K=K, loss=loss), cfg, 1.0))
    return conds


def merge():
    parts = {n: Store(n).data["conditions"] for n in ("_physics_pendulum.json", "_physics_cartpole.json")
             if os.path.exists(os.path.join(OUT, n))}
    merged = {"conditions": {k: v for p in parts.values() for k, v in p.items()}}
    json.dump(merged, open(os.path.join(OUT, "physics_k_scaling.json"), "w"))
    for n in parts:
        os.remove(os.path.join(OUT, n))
    print("merged", len(merged["conditions"]), "conditions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    if a.suite == "merge":
        merge()
    else:
        name, fn = {"bandit": ("bandit_k_and_bias.json", bandit_conditions),
                    "pendulum": ("_physics_pendulum.json", pendulum_conditions),
                    "cartpole": ("_physics_cartpole.json", cartpole_conditions)}[a.suite]
        if a.quick:
            name = "_quick_" + name
        sweep(Store(name), fn(a.quick), seeds, a.quick)
