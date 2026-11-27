"""Unified sequential V2 experiment pipeline (16 seeds, rliable IQM + 95% CI).

Outputs (results/v2_all/, saved incrementally):
  diagnostics_and_controls.json, scale_and_tau.json,
  aprp_baselines_and_horizon.json, continuous_gaussian.json,
  deep_pixel_and_atari.json

Usage:
  MPLCONFIGDIR=/tmp/mplconfig python -m src.experiments.run_v2_all --suite {all,0,1,2,3,4} [--smoke]
Runs ONE python process; every condition is a single jit(vmap(seeds)) call.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from rliable import library as rly
from rliable import metrics as rmetrics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl import continuous_gaussian as CG  # noqa: E402
from src.rl import deep_benchmarks as DB  # noqa: E402
from src.rl.algorithms import _kl, policy_objective  # noqa: E402
from src.rl.aprp import gae  # noqa: E402
from src.rl.envs import (  # noqa: E402
    AcrobotEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    Env,
    EnvParams,
    UWallGridWorldEnv,
    auto_step,
)
from src.rl.networks import Actor, Critic  # noqa: E402
from src.rl.v2_upgrades import V2TrainConfig, _compiled_v2, train_multi_seed_v2  # noqa: E402

SEEDS = list(range(16))
OUT_DIR = ROOT / "results" / "v2_all"
EXTRA_KEYS = ["exact_kl", "max_ratio", "policy_entropy", "critic_mse", "aprp_eta", "mean_tau",
              "mean_cov_w_trace", "mean_cross_trace", "raw_adv_var", "chi2_blowup_frac", "mean_std", "tau_nn"]
SMOKE = False


class ClonedActionBanditEnv(Env):
    """Contextual bandit with 4 base archetypes cloned equally into K actions (K % 4 == 0)."""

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


def iqm_ci(vals, reps: int = 2000) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return dict(iqm=float("nan"), ci_low=float("nan"), ci_high=float("nan"), mean=float("nan"), n_finite=0)
    iqm_d, ci_d = rly.get_interval_estimates(
        {"m": fin[:, None]}, lambda x: np.array([rmetrics.aggregate_iqm(x)]), reps=reps)
    return dict(iqm=float(iqm_d["m"][0]), ci_low=float(ci_d["m"][0, 0]), ci_high=float(ci_d["m"][1, 0]),
                mean=float(fin.mean()), n_finite=int(fin.size))


def clear_caches():
    _compiled_v2.cache_clear()
    CG._compiled_continuous.cache_clear()
    DB._compiled_conv.cache_clear()
    jax.clear_caches()


def save_json(name, payload):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(OUT_DIR / name)


def summarize(m: dict, opt_ret=None) -> dict:
    m = {k: np.asarray(v, dtype=np.float64) for k, v in m.items() if np.ndim(v) == 2}
    ret = m["mean_true_episode_return"]
    tail = max(1, ret.shape[1] // 5)
    final = ret[:, -tail:].mean(1)
    out = dict(
        final_return=iqm_ci(final),
        auc_return=iqm_ci(ret.mean(1)),
        per_seed_final=[float(x) for x in final],
        nan_rate=float(np.mean(~np.isfinite(ret).all(1))),
    )
    for k in EXTRA_KEYS:
        if k in m:
            col = m[k][:, -tail:]
            col = np.where(np.isfinite(col), col, np.nan)
            out[k + "_final"] = float(np.nanmean(col)) if np.isfinite(col).any() else float("nan")
    if "max_ratio" in m:
        out["max_ratio_peak"] = float(np.nanmax(np.where(np.isfinite(m["max_ratio"]), m["max_ratio"], np.nan)))
    if opt_ret is not None:
        out["optimal_return"] = float(opt_ret)
        out["optimality_gap"] = iqm_ci(opt_ret - final)
    return out


def _upd(cfg, n):
    return dataclasses.replace(cfg, num_updates=max(5, n // 10)) if SMOKE and hasattr(cfg, "num_updates") else cfg


def run_discrete(cfg, opt_ret=None, seeds=None, **tags):
    t0 = time.time()
    s_list = SEEDS if seeds is None else seeds
    m = train_multi_seed_v2(_upd(cfg, cfg.num_updates), s_list)
    jax.block_until_ready(m)
    s = summarize(m, opt_ret)
    s.update(tags, elapsed_sec=round(time.time() - t0, 2))
    key = "optimality_gap" if opt_ret is not None else "final_return"
    r = s[key]
    print(f"  {tags} | {key}={r['iqm']:.3f} [{r['ci_low']:.3f},{r['ci_high']:.3f}] nan={s['nan_rate']:.2f} ({s['elapsed_sec']}s)", flush=True)
    return s


def run_cont(cfg, **tags):
    t0 = time.time()
    m = CG.train_continuous_multi_seed(_upd(cfg, cfg.num_updates), SEEDS)
    jax.block_until_ready(m)
    s = summarize(m)
    s.update(tags, elapsed_sec=round(time.time() - t0, 2))
    r = s["final_return"]
    print(f"  {tags} | ret={r['iqm']:.2f} [{r['ci_low']:.2f},{r['ci_high']:.2f}] nan={s['nan_rate']:.2f} blow={s.get('chi2_blowup_frac_final', 0):.3f} ({s['elapsed_sec']}s)", flush=True)
    return s


def run_conv(cfg, seeds=None, **tags):
    t0 = time.time()
    s_list = SEEDS if seeds is None else seeds
    m = DB.train_convnet_multi_seed(_upd(cfg, cfg.num_updates), s_list)
    jax.block_until_ready(m)
    s = summarize(m)
    s.update(tags, elapsed_sec=round(time.time() - t0, 2))
    r = s["final_return"]
    print(f"  {tags} | ret={r['iqm']:.2f} [{r['ci_low']:.2f},{r['ci_high']:.2f}] ({s['elapsed_sec']}s)", flush=True)
    return s


def bandit_opt(env):
    idx = np.arange(env.S)
    return float(np.mean(np.asarray(env.V0) + np.asarray(env.A)[idx, np.asarray(env.best).astype(int)])) * env.horizon


# ======================================================================
# Suite 0: Diagnostics & Controls
# ======================================================================
def _matched_rollout_diag(env, env_name: str, gamma: float = 0.95):
    N, T, K = 16, 64, env.num_actions
    B = N * T
    actor, critic = Actor(K), Critic()
    params = EnvParams(0.0, gamma)
    key = jax.random.PRNGKey(0)
    key, ka, kc, kr, kroll, kperm = jax.random.split(key, 6)
    obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
    dummy = jnp.zeros((env.obs_dim,))
    ap0, cp0 = actor.init(ka, dummy), critic.init(kc, dummy)

    def rstep(c, k):
        obs, st = c
        logits = actor.apply(ap0, obs)
        ks = jax.random.split(k, N + 1)
        act = jax.random.categorical(ks[0], logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
        nobs, nst, r, done, info = jax.vmap(lambda k_, s_, a_: auto_step(env, k_, s_, a_, params))(ks[1:], st, act)
        return (nobs, nst), dict(obs=obs, act=act, logp=logp, logits=logits, r=r, done=done)

    (obsL, _), ro = jax.lax.scan(rstep, (obs0, st0), jax.random.split(kroll, T))
    v = critic.apply(cp0, ro["obs"])
    v_last = critic.apply(cp0, obsL)
    adv_raw, _ = gae(ro["r"], v, v_last, ro["done"], gamma, 0.95)
    flat = lambda x: x.reshape((B,) + x.shape[2:])
    base_data = dict(obs=flat(ro["obs"]), act=flat(ro["act"]), logp=flat(ro["logp"]),
                     logits=flat(ro["logits"]), adv=flat(adv_raw))

    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-3, eps=1e-5))
    methods = [("ppo_clip", "ppo_clip", 0.0), ("ppo_clip_klstop", "ppo_clip", 0.015),
               ("spo", "spo", 0.0), ("bipo_chi2_sampled", "bipo_chi2", 0.0),
               ("bipo_chi2_rb", "bipo_chi2_rb", 0.0), ("bipo_kl_rb", "bipo_kl_rb", 0.0)]
    rows = []
    for label, loss, tkl in methods:
        def eval_shift(db):
            data = {**base_data, "adv": base_data["adv"] + db}
            def loss_fn(p, b):
                lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
                lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
                ratio = jnp.exp(lp - b["logp"])
                old_lp = jax.nn.log_softmax(b["logits"])
                pi_old = jnp.exp(old_lp)
                chi2_div = jnp.sum(pi_old * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                obj = policy_objective(loss, ratio, b["adv"], 0.2, 1.0, 1.0, _kl(old_lp, lp_all), chi2_div, _kl(lp_all, old_lp))
                ent = -jnp.sum(jnp.exp(lp_all) * lp_all, -1)
                return -(obj.mean() + 0.01 * ent.mean())

            def epoch(c, k):
                p, opt = c
                perm = jax.random.permutation(k, B).reshape(4, B // 4)
                def mbstep(c2, idx):
                    p2, opt2 = c2
                    b = jax.tree.map(lambda x: x[idx], data)
                    g = jax.grad(loss_fn)(p2, b)
                    up, opt_n = tx.update(g, opt2, p2)
                    p_n = optax.apply_updates(p2, up)
                    if tkl > 0.0:
                        kl_mb = jnp.mean(_kl(jax.nn.log_softmax(actor.apply(p2, b["obs"])), jax.nn.log_softmax(b["logits"])))
                        stop = kl_mb > 1.5 * tkl
                        return (jax.tree.map(lambda o, n: jnp.where(stop, o, n), p2, p_n),
                                jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt2, opt_n)), None
                    return (p_n, opt_n), None
                return jax.lax.scan(mbstep, (p, opt), perm)[0], None

            (ap_n, _), _ = jax.lax.scan(epoch, (ap0, tx.init(ap0)), jax.random.split(kperm, 4))
            dtheta = jnp.concatenate([(n - o).reshape(-1) for o, n in zip(jax.tree.leaves(ap0), jax.tree.leaves(ap_n))])
            lp_all = jax.nn.log_softmax(actor.apply(ap_n, data["obs"]))
            ratio = jnp.exp(jnp.take_along_axis(lp_all, data["act"][:, None], 1)[:, 0] - data["logp"])
            old_lp = jax.nn.log_softmax(data["logits"])
            return dtheta, float(ratio.max()), float(jnp.mean(_kl(lp_all, old_lp))), float(jnp.mean(-jnp.sum(jnp.exp(lp_all) * lp_all, -1)))

        d0, _, _, _ = eval_shift(0.0)
        n0 = float(jnp.linalg.norm(d0)) + 1e-12
        for db in [-5.0, -2.0, 0.0, 2.0, 5.0]:
            ddb, mr, kl, ent = eval_shift(db)
            cos = float(jnp.dot(ddb, d0) / ((float(jnp.linalg.norm(ddb)) + 1e-12) * n0))
            rows.append(dict(env=env_name, method=label, db=db, cos_sim=cos, max_ratio=mr, exact_kl=kl, policy_entropy=ent))
    return rows


def _grad_snr(env, loss: str):
    N, T, K = 16, 64, env.num_actions
    B = N * T
    actor = Actor(K)
    params = EnvParams(0.0, 0.95)
    key = jax.random.PRNGKey(7)
    key, ka, kr, kroll, kperm = jax.random.split(key, 5)
    obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
    ap0 = actor.init(ka, jnp.zeros((env.obs_dim,)))

    def rstep(c, k):
        obs, st = c
        logits = actor.apply(ap0, obs)
        ks = jax.random.split(k, N + 1)
        act = jax.random.categorical(ks[0], logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
        nobs, nst, r, done, _ = jax.vmap(lambda k_, s_, a_: auto_step(env, k_, s_, a_, params))(ks[1:], st, act)
        return (nobs, nst), dict(obs=obs, act=act, logp=logp, logits=logits, r=r)

    _, ro = jax.lax.scan(rstep, (obs0, st0), jax.random.split(kroll, T))
    ap1 = jax.tree.map(lambda x: x + 0.05 * jnp.ones_like(x), ap0)
    flat = lambda x: x.reshape((B,) + x.shape[2:])
    data = dict(obs=flat(ro["obs"]), act=flat(ro["act"]), logp=flat(ro["logp"]),
                logits=flat(ro["logits"]), adv=flat(ro["r"] - ro["r"].mean()))

    def mb_loss(p, b):
        lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
        lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
        ratio = jnp.exp(lp - b["logp"])
        old_lp = jax.nn.log_softmax(b["logits"])
        chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
        return -policy_objective(loss, ratio, b["adv"], 0.2, 1.0, 1.0, _kl(old_lp, lp_all), chi2, _kl(lp_all, old_lp)).mean()

    perm = jax.random.permutation(kperm, B).reshape(8, B // 8)
    gs = jax.vmap(lambda idx: jnp.concatenate([x.reshape(-1) for x in jax.tree.leaves(
        jax.grad(mb_loss)(ap1, jax.tree.map(lambda x: x[idx], data)))]))(perm)
    gbar = jnp.mean(gs, 0)
    tr_cov = jnp.sum(jnp.var(gs, 0))
    return float(jnp.sum(gbar ** 2) / (tr_cov + 1e-12))


def suite0():
    print("=== Suite 0: diagnostics_and_controls ===", flush=True)
    t0 = time.time()
    res = dict(matched_rollout=[], matched_train=[], cloned_bandit=[], cloned_snr=[],
               uwall_40seed=[], modular_ablation=[])
    path = "diagnostics_and_controls.json"

    pend = DiscretizedPendulumEnv(num_actions=41)
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    res["matched_rollout"] = _matched_rollout_diag(pend, "Pendulum_K41", 0.95) + _matched_rollout_diag(band64, "Bandit_K64", 0.99)
    for ename, env, kw in [("Pendulum_K41", pend, dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95)),
                           ("Bandit_K64", band64, dict(num_envs=16, rollout_len=64, num_updates=80, actor_lr=3e-3, critic_lr=1e-3, gamma=0.99))]:
        opt = bandit_opt(env) if ename == "Bandit_K64" else None
        for label, loss, tkl in [("ppo_clip", "ppo_clip", 0.0), ("ppo_clip_klstop", "ppo_clip", 0.015),
                                 ("spo", "spo", 0.0), ("bipo_chi2_sampled", "bipo_chi2", 0.0),
                                 ("bipo_chi2_rb", "bipo_chi2_rb", 0.0), ("bipo_kl_rb", "bipo_kl_rb", 0.0)]:
            for db in [-5.0, -2.0, 0.0, 2.0, 5.0]:
                cfg = V2TrainConfig(env=env, loss_type=loss, target_kl=tkl, state_bias_scale=db, ent_coef=0.01, **kw)
                res["matched_train"].append(run_discrete(cfg, opt, env=ename, method=label, db=db))
        clear_caches()
    save_json(path, res)

    for K in [4, 16, 64, 128]:
        cenv = ClonedActionBanditEnv(num_actions=K)
        opt = bandit_opt(cenv)
        for loss in ["bipo_chi2", "bipo_chi2_rb"]:
            res["cloned_snr"].append(dict(K=K, loss=loss, grad_snr=_grad_snr(cenv, loss)))
        for label, loss, tkl in [("ppo_clip", "ppo_clip", 0.0), ("ppo_clip_klstop", "ppo_clip", 0.015),
                                 ("spo", "spo", 0.0), ("kl_ppo", "kl_ppo", 0.0),
                                 ("bipo_chi2", "bipo_chi2", 0.0), ("bipo_chi2_rb", "bipo_chi2_rb", 0.0),
                                 ("bipo_kl_rb", "bipo_kl_rb", 0.0)]:
            for db in [0.0, -3.0, 3.0]:
                cfg = V2TrainConfig(env=cenv, loss_type=loss, target_kl=tkl, state_bias_scale=db,
                                    num_envs=16, rollout_len=64, num_updates=80, actor_lr=3e-3, critic_lr=1e-3)
                res["cloned_bandit"].append(run_discrete(cfg, opt, K=K, method=label, db=db))
        clear_caches()
    save_json(path, res)

    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    seeds40 = list(range(8)) if SMOKE else list(range(40))
    for lam in [0.50, 0.80, 0.95, 1.00]:
        for label, loss, tkl in [("ppo_clip", "ppo_clip", 0.0), ("ppo_clip_klstop", "ppo_clip", 0.015), ("bipo_chi2_rb", "bipo_chi2_rb", 0.0)]:
            for mode in ["standard_pbrs", "aprp", "bc_aprp"]:
                cfg = V2TrainConfig(env=uenv, loss_type=loss, target_kl=tkl, mode=mode, shaping_coef=10.0,
                                    gamma=0.99, lam=lam, num_envs=16, rollout_len=64, num_updates=120,
                                    actor_lr=1e-3, critic_lr=1e-3, ent_coef=0.05)
                res["uwall_40seed"].append(run_discrete(cfg, seeds=seeds40, lam=lam, method=label, mode=mode))
        clear_caches()
    save_json(path, res)

    mod_tasks = [("Pendulum_K41_lag", pend, 0.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0)),
                 ("UWall_K16_deceptive_b10", uenv, 10.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=120, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
                 ("Acrobot_height_bm10", AcrobotEnv(potential="height"), -10.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=100, actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01))]
    steps = [("1_ppo_clip_bn", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
             ("2_ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
             ("3_bipo_chi2_sampled_bn", dict(loss_type="bipo_chi2", adv_norm_mode="batch_norm")),
             ("4_bipo_chi2_rb_bn", dict(loss_type="bipo_chi2_rb", adv_norm_mode="batch_norm")),
             ("5a_bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
             ("5b_bipo_chi2_rb_nndiff", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff")),
             ("6_bipo_chi2_rb_nndiff_aprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff", mode="aprp")),
             ("7a_bipo_chi2_rb_nndiff_bcaprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff", mode="bc_aprp")),
             ("7b_bipo_chi2_rb_adaptive_bcaprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True, mode="bc_aprp"))]
    for tname, env, beta, def_mode, kw in mod_tasks:
        for sname, skw in steps:
            cfg = V2TrainConfig(env=env, shaping_coef=beta, **{**dict(mode=def_mode), **kw, **skw})
            res["modular_ablation"].append(run_discrete(cfg, task=tname, step=sname))
        clear_caches()
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite 1: Scale & Tau
# ======================================================================
def suite1():
    print("=== Suite 1: scale_and_tau ===", flush=True)
    t0 = time.time()
    res = dict(num_seeds=len(SEEDS), probe_3a=[], reward_scale=[], tau_eps=[])
    path = "scale_and_tau.json"

    norm_modes = [("batch_norm", dict(adv_norm_mode="batch_norm")),
                  ("td_scale", dict(adv_norm_mode="td_scale", scale_mode="td")),
                  ("none", dict(adv_norm_mode="none")),
                  ("nn_diff", dict(adv_norm_mode="nn_diff")),
                  ("adaptive_tau", dict(adv_norm_mode="none", adaptive_tau=True))]
    for off in [0.0, 5.0, 25.0, 100.0]:
        env = ContextualBanditEnv(num_actions=32, offset_scale=off)
        opt = bandit_opt(env)
        for loss in ["bipo_chi2_rb", "bipo_kl_rb", "ppo_clip", "spo"]:
            for label, kw in norm_modes:
                if label == "adaptive_tau" and not loss.startswith("bipo"):
                    continue
                cfg = V2TrainConfig(env=env, loss_type=loss, critic_epochs=1, num_envs=16, rollout_len=32,
                                    num_updates=80, actor_lr=3e-3, critic_lr=1e-3, **kw)
                res["probe_3a"].append(run_discrete(cfg, opt, offset_scale=off, loss=loss, norm=label))
        clear_caches()
        save_json(path, res)

    pend = DiscretizedPendulumEnv(num_actions=41)
    base = dict(env=pend, num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95)
    methods = [("ppo_clip_batchnorm", "ppo_clip", dict(adv_norm_mode="batch_norm")),
               ("ppo_clip_klstop", "ppo_clip", dict(adv_norm_mode="batch_norm", target_kl=0.015)),
               ("bipo_chi2_rb_none_tau1", "bipo_chi2_rb", dict(adv_norm_mode="none")),
               ("bipo_chi2_rb_nndiff_tau1", "bipo_chi2_rb", dict(adv_norm_mode="nn_diff")),
               ("bipo_chi2_rb_none_adaptive", "bipo_chi2_rb", dict(adv_norm_mode="none", adaptive_tau=True))]
    for c in [0.01, 1.0, 100.0]:
        for label, loss, kw in methods:
            res["reward_scale"].append(run_discrete(V2TrainConfig(loss_type=loss, reward_scale=c, **base, **kw),
                                                     c=c, method=label))
    clear_caches()
    save_json(path, res)

    taus = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    epss = [0.05, 0.1, 0.2, 0.3, 0.5]
    tasks = [("Pendulum_K41_lag", dict(env=pend, num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3,
                                       critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0,
                                       state_bias_scale=0.0)),
             ("UWall_K16_deceptive_b10", dict(env=UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean"),
                                              mode="bc_aprp", shaping_coef=10.0, num_envs=16, rollout_len=64,
                                              num_updates=120, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99,
                                              ent_coef=0.05))]
    for name, kw in tasks:
        for loss in ["bipo_chi2_rb", "bipo_kl_rb"]:
            for tau in taus:
                res["tau_eps"].append(run_discrete(
                    V2TrainConfig(loss_type=loss, tau=tau, clip_eps=0.2, adv_norm_mode="nn_diff", **kw),
                    task=name, loss=loss, tau=tau, eps=0.2, adaptive=False))
            res["tau_eps"].append(run_discrete(
                V2TrainConfig(loss_type=loss, tau=1.0, clip_eps=0.2, adv_norm_mode="none", adaptive_tau=True, **kw),
                task=name, loss=loss, tau=None, eps=0.2, adaptive=True))
        for loss in ["ppo_clip", "spo"]:
            for eps in epss:
                res["tau_eps"].append(run_discrete(
                    V2TrainConfig(loss_type=loss, clip_eps=eps, adv_norm_mode="batch_norm", **kw),
                    task=name, loss=loss, tau=None, eps=eps, target_kl=0.0))
        res["tau_eps"].append(run_discrete(
            V2TrainConfig(loss_type="ppo_clip", clip_eps=0.2, target_kl=0.015, adv_norm_mode="batch_norm", **kw),
            task=name, loss="ppo_clip_klstop", tau=None, eps=0.2, target_kl=0.015))
        clear_caches()
        save_json(path, res)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite 2: APRP Baselines & Horizon
# ======================================================================
def suite2():
    print("=== Suite 2: aprp_baselines_and_horizon ===", flush=True)
    t0 = time.time()
    res = dict(num_seeds=len(SEEDS), baselines=[], horizon=[])
    path = "aprp_baselines_and_horizon.json"
    specs = [("std_pbrs", "standard_pbrs", "beta", 1.0), ("critic_feat_phi", "critic_feat_phi", "beta", 1.0),
             ("critic_skip_phi", "critic_skip_phi", "beta", 1.0), ("naive_aprp", "aprp", "beta", 1.0),
             ("bc_aprp", "bc_aprp", "beta", 1.0)]
    tasks = [("UWall_K16_deceptive", UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean"),
              [1.0, 10.0, 50.0], 120, 1e-3, 0.05),
             ("Acrobot_height", AcrobotEnv(potential="height"), [-10.0, 1.0, 50.0], 100, 5e-4, 0.01)]
    for name, env, betas, nu, alr, ent in tasks:
        for beta in betas:
            for label, mode, ps, w0 in specs:
                for loss in ["bipo_chi2_rb", "ppo_clip"]:
                    cfg = V2TrainConfig(env=env, loss_type=loss, mode=mode, shaping_coef=beta, gamma=0.99,
                                        num_envs=16, rollout_len=64, num_updates=nu, actor_lr=alr,
                                        critic_lr=1e-3, ent_coef=ent, critic_phi_scale=ps, critic_skip_w0=w0)
                    res["baselines"].append(run_discrete(cfg, task=name, beta=beta, method=label, loss=loss))
        clear_caches()
        save_json(path, res)

    env = AcrobotEnv(potential="height")
    for T in [4, 8, 16, 64]:
        for label, mode in [("naive_aprp", "aprp"), ("bc_aprp", "bc_aprp"), ("std_pbrs", "standard_pbrs")]:
            cfg = V2TrainConfig(env=env, loss_type="bipo_chi2_rb", mode=mode, shaping_coef=10.0, gamma=0.99,
                                num_envs=16, rollout_len=T, num_updates=4096 // T, actor_lr=5e-4,
                                critic_lr=1e-3, critic_epochs=1, ent_coef=0.01)
            res["horizon"].append(run_discrete(cfg, task="Acrobot_height_b10", T=T, method=label))
    clear_caches()
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite 3: Continuous Gaussian
# ======================================================================
def suite3():
    print("=== Suite 3: continuous_gaussian ===", flush=True)
    t0 = time.time()
    res = dict(num_seeds=len(SEEDS), runs=[])
    path = "continuous_gaussian.json"
    common = dict(num_envs=16, rollout_len=64, num_updates=200, lr=3e-3, actor_lr=3e-3, critic_lr=3e-3,
                  gamma=0.95, hidden_dim=64, state_bias_scale=0.0, shaping_coef=0.0)
    losses = [("ppo_clip", dict()), ("ppo_clip_klstop", dict(target_kl=0.015)),
              ("spo", dict()), ("kl_ppo", dict()),
              ("bipo_chi2_rb", dict()), ("bipo_kl_rb_nndiff", dict(adv_norm_mode="nn_diff")),
              ("bipo_kl_rb_adaptive", dict(adv_norm_mode="none", adaptive_tau=True))]

    def add(env_name, env, trunks, loss_list, **kw):
        for shared in trunks:
            for label, lkw in loss_list:
                loss = label.replace("_nndiff", "").replace("_adaptive", "").replace("_klstop", "")
                cfg = CG.ContTrainConfig(env=env, loss_type=loss, shared_trunk=shared, **{**common, **kw, **lkw})
                res["runs"].append(run_cont(cfg, env=env_name, shared=shared, method=label))
        clear_caches()
        save_json(path, res)

    add("Pendulum", CG.PendulumContinuousJAX(), [True], losses, lr=1e-3, epochs=10, num_minibatches=8)
    add("Pendulum", CG.PendulumContinuousJAX(), [False], losses, actor_epochs=10, critic_epochs=10, num_minibatches=8)
    add("MountainCar_energy_plain", CG.MountainCarContinuousJAX(), [True, False], losses[:2] + losses[4:])
    for pot in ["energy", "deceptive_position"]:
        for mode in ["standard_pbrs", "bc_aprp"]:
            kw = dict(mode=mode, shaping_coef=10.0 if pot == "deceptive_position" else 1.0)
            add(f"MountainCar_{pot}_{mode}", CG.MountainCarContinuousJAX(potential=pot), [True],
                [("ppo_clip", dict(**kw)), ("ppo_clip_klstop", dict(target_kl=0.015, **kw)),
                 ("bipo_kl_rb_nndiff", dict(adv_norm_mode="nn_diff", **kw))])
    add("Reacher2D", CG.Reacher2DJAX(horizon=100), [True, False], losses, gamma=0.98)
    for da in [2, 6, 12]:
        add(f"Swimmer_da{da}", CG.MultiJointSwimmerJAX(num_joints=da), [True], losses)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite 4: Deep Pixel & Atari
# ======================================================================
def suite4(atari_seeds=8, atari_updates=150):
    print("=== Suite 4: deep_pixel_and_atari ===", flush=True)
    t0 = time.time()
    res = dict(num_seeds=len(SEEDS), pixel=[], overfit=[], atari=[])
    path = "deep_pixel_and_atari.json"
    cbase = dict(num_envs=8, rollout_len=16, num_updates=60, lr=1e-3, ent_coef=0.01)
    pix_seeds = list(range(8))
    meths = [("ppo_clip", "ppo_clip", "batch_norm"), ("spo", "spo", "batch_norm"), ("kl_ppo", "kl_ppo", "batch_norm"),
             ("bipo_chi2_rb_nndiff", "bipo_chi2_rb", "nn_diff"), ("bipo_kl_rb_nndiff", "bipo_kl_rb", "nn_diff")]
    envs = [("Breakout_K9", DB.BreakoutPixelJAX(num_actions=9)), ("Asterix_K15", DB.AsterixPixelJAX(num_actions=15))]
    for name, env in envs:
        for label, loss, norm in meths:
            res["pixel"].append(run_conv(DB.ConvTrainConfig(env=env, loss_type=loss, adv_norm_mode=norm, **cbase),
                                         seeds=pix_seeds, env=name, method=label))
        clear_caches()
        save_json(path, res)

    ovf = [("ppo_clip", "ppo_clip", "batch_norm"), ("spo", "spo", "batch_norm"),
           ("bipo_chi2_rb_nndiff", "bipo_chi2_rb", "nn_diff")]
    ovf_cbase = dict(num_envs=8, rollout_len=16, num_updates=40, lr=1e-3, ent_coef=0.01)
    for ep in [1, 4, 8, 16]:
        for label, loss, norm in ovf:
            res["overfit"].append(run_conv(DB.ConvTrainConfig(env=envs[1][1], loss_type=loss, adv_norm_mode=norm,
                                                              actor_epochs=ep, **ovf_cbase),
                                           seeds=list(range(4)), env="Asterix_K15", method=label, actor_epochs=ep))
        clear_caches()
        save_json(path, res)
    pend = DiscretizedPendulumEnv(num_actions=41)
    for ep in [1, 4, 8, 16, 32]:
        for label, loss, norm in ovf:
            res["overfit"].append(run_discrete(
                V2TrainConfig(env=pend, loss_type=loss, adv_norm_mode=norm, actor_epochs=ep, num_envs=16,
                              rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95),
                env="Pendulum_K41", method=label, actor_epochs=ep))
    clear_caches()
    save_json(path, res)

    atari_meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("bipo_chi2_rb_nndiff", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_nndiff", dict(loss_type="bipo_kl_rb", adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_adaptive", dict(loss_type="bipo_kl_rb", adv_norm_mode="none", adaptive_tau=True)),
    ]
    for label, kw in atari_meths:
        t1 = time.time()
        cfg = DB.AtariConfig(env_id="ALE/Boxing-v5", obs_mode="ram", num_envs=16, rollout_len=64,
                             total_steps=atari_updates * 16 * 64, **kw)
        finals = []
        for sd in range(atari_seeds):
            h = DB.train_atari_single_seed(cfg, sd)
            r = np.asarray(h["mean_true_episode_return"])
            finals.append(float(r[-max(1, len(r) // 5):].mean()))
        s = dict(env="ALE/Boxing-v5", method=label, num_seeds=atari_seeds, steps=atari_updates * 1024,
                 final_return=iqm_ci(finals), per_seed_final=finals, elapsed_sec=round(time.time() - t1, 1))
        res["atari"].append(s)
        r = s["final_return"]
        print(f"  Atari {label} | ret={r['iqm']:.2f} [{r['ci_low']:.2f},{r['ci_high']:.2f}] ({s['elapsed_sec']}s)", flush=True)
        save_json(path, res)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


def main():
    global SMOKE, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    SMOKE = a.smoke
    if SMOKE:
        OUT_DIR = ROOT / "results" / "v2_all_smoke"
    for k, f in [("0", suite0), ("1", suite1), ("2", suite2), ("3", suite3),
                 ("4", (lambda: suite4(2, 3)) if SMOKE else suite4)]:
        if a.suite in ("all", k):
            f()


if __name__ == "__main__":
    main()
