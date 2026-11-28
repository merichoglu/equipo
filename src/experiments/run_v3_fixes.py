"""Sequential checkpointed V3 benchmark runner (Suites A, B, C, D) -> results/v3_final/.

Usage:
  MPLCONFIGDIR=/tmp/mplconfig python -m src.experiments.run_v3_fixes --suite {all,a,b,c,d} [--smoke] [--resume]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import multiprocessing
import subprocess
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

from src.experiments.run_v2_all import ClonedActionBanditEnv, bandit_opt  # noqa: E402
from src.rl import continuous_gaussian as CG  # noqa: E402
from src.rl import torch_pixel_ppo as TPP  # noqa: E402
from src.rl.algorithms import _kl, policy_objective  # noqa: E402
from src.rl.envs import (  # noqa: E402
    AcrobotEnv,
    CartPoleEnv,
    ContextualBanditEnv,
    DiscretizedPendulumEnv,
    EnvParams,
    UWallGridWorldEnv,
    auto_step,
)
from src.rl.networks import Actor  # noqa: E402
from src.rl.v2_upgrades import V2TrainConfig, _compiled_v2, train_multi_seed_v2  # noqa: E402

OUT_DIR = ROOT / "results" / "v3_final"
SMOKE = False
RESUME = True

EXTRA_KEYS = [
    "exact_kl", "max_ratio", "policy_entropy", "critic_mse", "aprp_eta", "mean_tau",
    "mean_cov_w_trace", "mean_cross_trace", "raw_adv_var", "chi2_blowup_frac", "mean_std",
]


def iqm_ci(vals, reps: int = 2000) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return dict(iqm=float("nan"), ci_low=float("nan"), ci_high=float("nan"), mean=float("nan"), n_finite=0)
    iqm_d, ci_d = rly.get_interval_estimates(
        {"m": fin[:, None]}, lambda x: np.array([rmetrics.aggregate_iqm(x)]), reps=reps
    )
    return dict(
        iqm=float(iqm_d["m"][0]),
        ci_low=float(ci_d["m"][0, 0]),
        ci_high=float(ci_d["m"][1, 0]),
        mean=float(fin.mean()),
        n_finite=int(fin.size),
    )


def clear_caches():
    _compiled_v2.cache_clear()
    CG._compiled_continuous.cache_clear()
    jax.clear_caches()


def load_json(name: str, default: dict) -> dict:
    p = OUT_DIR / name
    if RESUME and p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return default


def save_json(name: str, payload: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(OUT_DIR / name)


def _has_tag(rows: list, **tags) -> bool:
    for r in rows:
        if all(r.get(k) == v for k, v in tags.items()):
            return True
    return False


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
    return dataclasses.replace(cfg, num_updates=max(4, n // 20)) if SMOKE and hasattr(cfg, "num_updates") else cfg


def run_discrete(cfg, opt_ret=None, seeds=None, **tags):
    t0 = time.time()
    s_list = (list(range(4)) if SMOKE else list(range(20))) if seeds is None else seeds
    m = train_multi_seed_v2(_upd(cfg, cfg.num_updates), s_list)
    jax.block_until_ready(m)
    s = summarize(m, opt_ret)
    s.update(tags, elapsed_sec=round(time.time() - t0, 2))
    key = "optimality_gap" if opt_ret is not None else "final_return"
    r = s[key]
    print(f"  {tags} | {key}={r['iqm']:.3f} [{r['ci_low']:.3f},{r['ci_high']:.3f}] nan={s['nan_rate']:.2f} ({s['elapsed_sec']}s)", flush=True)
    return s


def run_cont(cfg, seeds=None, **tags):
    t0 = time.time()
    s_list = (list(range(4)) if SMOKE else list(range(16))) if seeds is None else seeds
    m = CG.train_continuous_multi_seed(_upd(cfg, cfg.num_updates), s_list)
    jax.block_until_ready(m)
    s = summarize(m)
    s.update(tags, elapsed_sec=round(time.time() - t0, 2))
    r = s["final_return"]
    print(f"  {tags} | ret={r['iqm']:.2f} [{r['ci_low']:.2f},{r['ci_high']:.2f}] nan={s['nan_rate']:.2f} blow={s.get('chi2_blowup_frac_final', 0):.3f} ({s['elapsed_sec']}s)", flush=True)
    return s


# ======================================================================
# Suite A: Diagnostics & Discrete Controls
# ======================================================================

def _matched_rollout_vs_B():
    env = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    K, S = env.num_actions, env.S
    actor = Actor(K)
    key = jax.random.PRNGKey(0)
    key, ka, ksample, kperm = jax.random.split(key, 4)
    ap0 = actor.init(ka, jnp.zeros((env.obs_dim,)))
    tx = optax.sgd(0.8)

    A_centered = env.A - jnp.mean(env.A, axis=1, keepdims=True)
    all_logits = actor.apply(ap0, env.table)  # [S, K]
    all_logp = jax.nn.log_softmax(all_logits, axis=-1)
    all_pi = jnp.exp(all_logp)

    methods = [
        ("ppo_clip", "ppo_clip", 0.0),
        ("ppo_clip_klstop", "ppo_clip", 0.015),
        ("spo", "spo", 0.0),
        ("bipo_chi2_rb", "bipo_chi2_rb", 0.0),
        ("bipo_kl_rb", "bipo_kl_rb", 0.0),
    ]
    rows = []

    # Finite B
    for B in [256, 1024, 4096, 16384, 65536]:
        k1, k2 = jax.random.split(jax.random.fold_in(ksample, B))
        s_idx = jax.random.randint(k1, (B,), 0, S)
        obs_b = env.table[s_idx]
        logits_b = actor.apply(ap0, obs_b)
        act_b = jax.random.categorical(k2, logits_b)
        logp_b = jnp.take_along_axis(jax.nn.log_softmax(logits_b), act_b[:, None], 1)[:, 0]
        adv_clean = A_centered[s_idx, act_b]
        base = dict(obs=obs_b, act=act_b, logp=logp_b, logits=logits_b, adv=adv_clean)

        for label, loss, tkl in methods:
            def eval_finite(db):
                data = {**base, "adv": base["adv"] + db}
                def loss_fn(p, b):
                    lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
                    lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
                    ratio = jnp.exp(lp - b["logp"])
                    old_lp = jax.nn.log_softmax(b["logits"])
                    chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                    obj = policy_objective(loss, ratio, b["adv"], 0.2, 1.0, 1.0, _kl(old_lp, lp_all), chi2, _kl(lp_all, old_lp))
                    ent = -jnp.sum(jnp.exp(lp_all) * lp_all, -1)
                    return -(obj.mean() + 0.01 * ent.mean())

                def epoch_step(p, opt, d_batch):
                    g = jax.grad(loss_fn)(p, d_batch)
                    up, opt_n = tx.update(g, opt, p)
                    p_n = optax.apply_updates(p, up)
                    return p_n, opt_n

                jit_step = jax.jit(epoch_step)
                p, opt = ap0, tx.init(ap0)
                old_lp_data = jax.nn.log_softmax(data["logits"], axis=-1)
                for _ in range(16):
                    if tkl > 0.0:
                        kl_cur = float(jnp.mean(_kl(jax.nn.log_softmax(actor.apply(p, data["obs"]), axis=-1), old_lp_data)))
                        if kl_cur > 1.5 * tkl:
                            break
                    p, opt = jit_step(p, opt, data)
                ap_n = p
                dtheta = jnp.concatenate([(n - o).reshape(-1) for o, n in zip(jax.tree.leaves(ap0), jax.tree.leaves(ap_n))])
                lp_all = jax.nn.log_softmax(actor.apply(ap_n, data["obs"]))
                ratio = jnp.exp(jnp.take_along_axis(lp_all, data["act"][:, None], 1)[:, 0] - data["logp"])
                old_lp = jax.nn.log_softmax(data["logits"])
                return dtheta, float(ratio.max()), float(jnp.mean(_kl(lp_all, old_lp))), float(jnp.mean(-jnp.sum(jnp.exp(lp_all) * lp_all, -1)))

            d0, _, _, _ = eval_finite(0.0)
            n0 = float(jnp.linalg.norm(d0)) + 1e-12
            for db in [-5.0, 5.0]:
                ddb, mr, kl, ent = eval_finite(db)
                cos = float(jnp.dot(ddb, d0) / ((float(jnp.linalg.norm(ddb)) + 1e-12) * n0))
                rows.append(dict(B=B, method=label, db=db, cos_sim=cos, max_ratio=mr, exact_kl=kl, policy_entropy=ent))

    # Population B = inf
    for label, loss, tkl in methods:
        def eval_pop(db):
            adv_sk = A_centered + db
            def loss_fn(p):
                lp_all = jax.nn.log_softmax(actor.apply(p, env.table), axis=-1)  # [S, K]
                ratio_sk = jnp.exp(lp_all - all_logp)
                kl_on = _kl(all_logp, lp_all)[:, None]
                kl_no = _kl(lp_all, all_logp)[:, None]
                chi2 = jnp.sum(all_pi * (ratio_sk - 1.0) ** 2, axis=-1, keepdims=True)
                obj_sk = policy_objective(loss, ratio_sk, adv_sk, 0.2, 1.0, 1.0, kl_on, chi2, kl_no)
                ent = -jnp.sum(jnp.exp(lp_all) * lp_all, axis=-1)
                return -(jnp.mean(jnp.sum(all_pi * obj_sk, axis=-1)) + 0.01 * jnp.mean(ent))

            p, opt = ap0, tx.init(ap0)
            for _ in range(16):
                if tkl > 0.0:
                    kl_cur = float(jnp.mean(_kl(jax.nn.log_softmax(actor.apply(p, env.table), axis=-1), all_logp)))
                    if kl_cur > 1.5 * tkl:
                        break
                g = jax.grad(loss_fn)(p)
                up, opt = tx.update(g, opt, p)
                p = optax.apply_updates(p, up)
            dtheta = jnp.concatenate([(n - o).reshape(-1) for o, n in zip(jax.tree.leaves(ap0), jax.tree.leaves(p))])
            lp_all = jax.nn.log_softmax(actor.apply(p, env.table), axis=-1)
            ratio_sk = jnp.exp(lp_all - all_logp)
            return dtheta, float(ratio_sk.max()), float(jnp.mean(_kl(lp_all, all_logp))), float(jnp.mean(-jnp.sum(jnp.exp(lp_all) * lp_all, -1)))

        d0, _, _, _ = eval_pop(0.0)
        n0 = float(jnp.linalg.norm(d0)) + 1e-12
        for db in [-5.0, 5.0]:
            ddb, mr, kl, ent = eval_pop(db)
            cos = float(jnp.dot(ddb, d0) / ((float(jnp.linalg.norm(ddb)) + 1e-12) * n0))
            rows.append(dict(B="inf", method=label, db=db, cos_sim=cos, max_ratio=mr, exact_kl=kl, policy_entropy=ent))
    return rows


def _thm4_same_iterate():
    rows = []
    for K in [4, 16, 64, 128]:
        env = ClonedActionBanditEnv(num_actions=K)
        N, T = 16, 64
        B = N * T
        actor = Actor(K)
        params = EnvParams(0.0, 0.95)
        key = jax.random.PRNGKey(7)
        key, ka, kr, kroll_prev, kroll, kperm_step, kperm = jax.random.split(key, 7)
        obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
        ap0 = actor.init(ka, jnp.zeros((env.obs_dim,)))
        tx_step = optax.adam(1e-2, eps=1e-5)

        for regime, db, sigma_val in [("regime1_lag_noisy", 3.0, 1.0), ("regime2_aligned_lownoise", 0.0, 0.05)]:
            env_r = ClonedActionBanditEnv(num_actions=K)
            if sigma_val != 1.0:
                env_r.sigma = jnp.full_like(env_r.sigma, sigma_val)

            def collect_rollout(k_roll, db_val):
                def rstep(c, k):
                    obs, st = c
                    logits = actor.apply(ap0, obs)
                    ks = jax.random.split(k, N + 1)
                    act = jax.random.categorical(ks[0], logits)
                    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
                    nobs, nst, r, done, _ = jax.vmap(lambda k_, s_, a_: auto_step(env_r, k_, s_, a_, params))(ks[1:], st, act)
                    return (nobs, nst), dict(obs=obs, act=act, logp=logp, logits=logits, r=r)

                _, ro = jax.lax.scan(rstep, (obs0, st0), jax.random.split(k_roll, T))
                flat = lambda x: x.reshape((B,) + x.shape[2:])
                adv_raw = flat(ro["r"] - ro["r"].mean()) + db_val
                return dict(obs=flat(ro["obs"]), act=flat(ro["act"]), logp=flat(ro["logp"]),
                            logits=flat(ro["logits"]), adv=adv_raw)

            def step_1epoch(p_init, step_data, k_perm, lr_step=1e-2):
                tx_r = optax.adam(lr_step, eps=1e-5)
                def mb_loss_rb(p, b):
                    lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
                    lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
                    ratio = jnp.exp(lp - b["logp"])
                    old_lp = jax.nn.log_softmax(b["logits"])
                    chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                    return -policy_objective("bipo_chi2_rb", ratio, b["adv"], 0.2, 1.0, 1.0, _kl(old_lp, lp_all), chi2, _kl(lp_all, old_lp)).mean()

                p_cur, opt_cur = p_init, tx_r.init(p_init)
                for ek in jax.random.split(k_perm, 4):
                    perm_step = jax.random.permutation(ek, B).reshape(4, B // 4)
                    for idx in perm_step:
                        b = jax.tree.map(lambda x: x[idx], step_data)
                        g = jax.grad(mb_loss_rb)(p_cur, b)
                        up, opt_cur = tx_r.update(g, opt_cur, p_cur)
                        p_cur = optax.apply_updates(p_cur, up)
                return p_cur

            data = collect_rollout(kroll, db)
            if regime == "regime1_lag_noisy":
                prior_data = collect_rollout(kroll_prev, 0.0)
                # Independent random target advantage vector (stale policy drift / critic error uncorrelated with env.A)
                prior_data = {**prior_data, "adv": jax.random.normal(jax.random.fold_in(kroll_prev, 999), (B,)) * 5.0}
                ap1 = step_1epoch(ap0, prior_data, kperm_step, lr_step=5e-2)
            else:
                ap1 = step_1epoch(ap0, data, kperm_step, lr_step=1e-2)

            def mb_grad(loss_name):
                def mb_loss(p, b):
                    lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
                    lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
                    ratio = jnp.exp(lp - b["logp"])
                    old_lp = jax.nn.log_softmax(b["logits"])
                    chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                    return -policy_objective(loss_name, ratio, b["adv"], 0.2, 1.0, 1.0, _kl(old_lp, lp_all), chi2, _kl(lp_all, old_lp)).mean()
                perm = jax.random.permutation(kperm, B).reshape(16, B // 16)
                gs = jax.vmap(lambda idx: jnp.concatenate([x.reshape(-1) for x in jax.tree.leaves(
                    jax.grad(mb_loss)(ap1, jax.tree.map(lambda x: x[idx], data)))]))(perm)
                gbar = jnp.mean(gs, 0)
                tr_cov = float(jnp.sum(jnp.var(gs, 0)))
                snr = float(jnp.sum(gbar ** 2) / (tr_cov + 1e-12))
                return tr_cov, snr

            tr_s, snr_s = mb_grad("bipo_chi2")
            tr_rb, snr_rb = mb_grad("bipo_chi2_rb")

            # Theorem 4 logit-level decomposition
            lp_all_1 = jax.nn.log_softmax(actor.apply(ap1, data["obs"]))
            p_old = jax.nn.softmax(data["logits"])
            pi_new = jnp.exp(lp_all_1)
            r = pi_new / (p_old + 1e-12)
            eye = jnp.eye(K)
            Z = r[:, :, None] * (eye[None] - pi_new[:, None, :])
            W = (1.0 / 0.2) * (r - 1.0)[:, :, None] * Z
            Wbar = jnp.sum(p_old[:, :, None] * W, axis=1)
            tr_cov_w = float(jnp.mean(jnp.sum(p_old * jnp.sum(W ** 2, -1), -1) - jnp.sum(Wbar ** 2, -1)))
            idx = jnp.arange(B)
            Za, Wa = Z[idx, data["act"]], W[idx, data["act"]]
            cross = float(jnp.mean(-2.0 * data["adv"] * jnp.sum(Za * (Wa - Wbar), -1)))

            rows.append(dict(
                K=K, regime=regime, db=db, sigma=sigma_val,
                tr_cov_g_sample=tr_s, tr_cov_g_rb=tr_rb,
                tr_cov_w=tr_cov_w, minus2_tr_cov_az_w=cross,
                snr_sample=snr_s, snr_rb=snr_rb,
            ))
    return rows


def suite_a():
    print("=== Suite A: suite_a_diagnostics_and_discrete ===", flush=True)
    t0 = time.time()
    path = "suite_a_diagnostics_and_discrete.json"
    res = load_json(path, dict(
        matched_rollout_vs_B=[],
        bandit_shift_train_200u=[],
        thm4_same_iterate_regimes=[],
        discretized_control_missing_baselines=[],
        reward_scale_full_pipeline=[],
        modular_ablation_20seed=[],
    ))

    if not res["matched_rollout_vs_B"]:
        print("  Running matched_rollout_vs_B...", flush=True)
        res["matched_rollout_vs_B"] = _matched_rollout_vs_B()
        save_json(path, res)

    if not res["thm4_same_iterate_regimes"]:
        print("  Running thm4_same_iterate_regimes...", flush=True)
        res["thm4_same_iterate_regimes"] = _thm4_same_iterate()
        save_json(path, res)

    # 2. bandit_shift_train_200u
    band64 = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    opt_b = bandit_opt(band64)
    bandit_meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bipo_chi2_sampled", dict(loss_type="bipo_chi2", adv_norm_mode="batch_norm")),
        ("bipo_chi2_rb_nndiff", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff")),
        ("bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
        ("bipo_kl_rb_nndiff", dict(loss_type="bipo_kl_rb", adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_adaptive", dict(loss_type="bipo_kl_rb", adv_norm_mode="none", adaptive_tau=True)),
    ]
    for label, mkw in bandit_meths:
        for db in [-5.0, -2.0, 0.0, 2.0, 5.0]:
            if _has_tag(res["bandit_shift_train_200u"], method=label, db=db):
                continue
            cfg = V2TrainConfig(
                env=band64, num_envs=16, rollout_len=64, num_updates=200,
                actor_lr=3e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.01,
                state_bias_scale=db, state_bias_before_norm=True, **mkw,
            )
            res["bandit_shift_train_200u"].append(run_discrete(cfg, opt_b, method=label, db=db))
            save_json(path, res)
    clear_caches()

    # 4. discretized_control_missing_baselines
    missing_meths = [
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
    ]
    for K in [5, 11, 21, 41, 81]:
        pend = DiscretizedPendulumEnv(num_actions=K)
        for regime, rkw in [("clean", dict(critic_epochs=4, reward_offset=0.0)),
                            ("lag_bias", dict(critic_epochs=1, reward_offset=10.0))]:
            for label, mkw in missing_meths:
                if _has_tag(res["discretized_control_missing_baselines"], env="Pendulum", K=K, regime=regime, method=label):
                    continue
                cfg = V2TrainConfig(env=pend, num_envs=16, rollout_len=64, num_updates=250,
                                    actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **rkw, **mkw)
                res["discretized_control_missing_baselines"].append(
                    run_discrete(cfg, env="Pendulum", K=K, regime=regime, method=label)
                )
                save_json(path, res)
        clear_caches()

    for K in [2, 11]:
        cp = CartPoleEnv(num_actions=K)
        for label, mkw in missing_meths:
            if _has_tag(res["discretized_control_missing_baselines"], env="CartPole", K=K, regime="clean", method=label):
                continue
            cfg = V2TrainConfig(env=cp, num_envs=16, rollout_len=64, num_updates=200,
                                actor_lr=3e-4, critic_lr=1e-3, gamma=0.99, **mkw)
            res["discretized_control_missing_baselines"].append(
                run_discrete(cfg, env="CartPole", K=K, regime="clean", method=label)
            )
            save_json(path, res)
    clear_caches()

    # 5. reward_scale_full_pipeline
    pend41 = DiscretizedPendulumEnv(num_actions=41)
    scale_meths = [
        ("ppo_clip_klstop_unscaled", dict(loss_type="ppo_clip", target_kl=0.015, adv_norm_mode="batch_norm", return_rms_critic=False)),
        ("ppo_clip_klstop_ret_rms", dict(loss_type="ppo_clip", target_kl=0.015, adv_norm_mode="batch_norm", return_rms_critic=True)),
        ("bipo_chi2_rb_none_tau1", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=False, return_rms_critic=False)),
        ("bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True, return_rms_critic=False)),
        ("bipo_chi2_rb_adaptive_ret_rms", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True, return_rms_critic=True)),
        ("bipo_chi2_rb_nndiff_ret_rms", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff", adaptive_tau=False, return_rms_critic=True)),
    ]
    for c in [0.01, 1.0, 100.0]:
        for label, mkw in scale_meths:
            if _has_tag(res["reward_scale_full_pipeline"], c=c, method=label):
                continue
            cfg = V2TrainConfig(env=pend41, reward_scale=c, num_envs=16, rollout_len=64, num_updates=200,
                                actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, **mkw)
            res["reward_scale_full_pipeline"].append(run_discrete(cfg, c=c, method=label))
            save_json(path, res)
    clear_caches()

    # 6. modular_ablation_20seed
    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    mod_tasks = [
        ("Pendulum_K41_lag", pend41, 0.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=3e-3, critic_lr=3e-3, gamma=0.95, critic_epochs=1, reward_offset=10.0)),
        ("Acrobot_height_bm10", AcrobotEnv(potential="height"), -10.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, ent_coef=0.01)),
        ("UWall_K16_deceptive_b10", uenv, 10.0, "standard_pbrs", dict(num_envs=16, rollout_len=64, num_updates=200, actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, ent_coef=0.05)),
    ]
    steps = [
        ("1_ppo_clip_bn", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("2_ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("3_bipo_chi2_sampled_bn", dict(loss_type="bipo_chi2", adv_norm_mode="batch_norm")),
        ("4_bipo_chi2_rb_bn", dict(loss_type="bipo_chi2_rb", adv_norm_mode="batch_norm")),
        ("5a_bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
        ("5b_bipo_chi2_rb_nndiff", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff")),
        ("6_bipo_chi2_rb_nndiff_aprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff", mode="aprp")),
        ("7a_bipo_chi2_rb_nndiff_bcaprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff", mode="bc_aprp")),
        ("7b_bipo_chi2_rb_adaptive_bcaprp", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True, mode="bc_aprp")),
    ]
    for tname, env, beta, def_mode, kw in mod_tasks:
        for sname, skw in steps:
            if _has_tag(res["modular_ablation_20seed"], task=tname, step=sname):
                continue
            cfg = V2TrainConfig(env=env, shaping_coef=beta, **{**dict(mode=def_mode), **kw, **skw})
            res["modular_ablation_20seed"].append(run_discrete(cfg, task=tname, step=sname))
            save_json(path, res)
        clear_caches()

    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite B: Continuous Gaussian (16 seeds x 300 updates)
# ======================================================================

def suite_b():
    print("=== Suite B: suite_b_continuous_gaussian ===", flush=True)
    t0 = time.time()
    path = "suite_b_continuous_gaussian.json"
    res = load_json(path, dict(runs=[]))
    common = dict(num_envs=16, rollout_len=64, num_updates=300, lr=3e-3, actor_lr=3e-3, critic_lr=3e-3,
                  gamma=0.95, hidden_dim=64, state_bias_scale=0.0, shaping_coef=0.0)
    losses = [
        ("ppo_clip", dict()),
        ("ppo_clip_klstop", dict(target_kl=0.015)),
        ("spo", dict()),
        ("kl_ppo", dict()),
        ("bipo_chi2_rb", dict()),
        ("bipo_kl_rb_nndiff", dict(adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_adaptive", dict(adv_norm_mode="none", adaptive_tau=True, dual_lr=0.2)),
    ]

    def add(env_name, env, trunks, loss_list, state_dep_std=False, **kw):
        for shared in trunks:
            for label, lkw in loss_list:
                if _has_tag(res["runs"], env=env_name, shared=shared, state_dependent_std=state_dep_std, method=label):
                    continue
                loss = label.replace("_nndiff", "").replace("_adaptive", "").replace("_klstop", "")
                cfg = CG.ContTrainConfig(env=env, loss_type=loss, shared_trunk=shared,
                                         state_dependent_std=state_dep_std, **{**common, **kw, **lkw})
                res["runs"].append(run_cont(cfg, env=env_name, shared=shared,
                                            state_dependent_std=state_dep_std, method=label))
                save_json(path, res)
        clear_caches()

    add("Pendulum", CG.PendulumContinuousJAX(), [True], losses, lr=1e-3, epochs=10, num_minibatches=8)
    add("Pendulum", CG.PendulumContinuousJAX(), [False], losses, actor_epochs=10, critic_epochs=10, num_minibatches=8)
    add("Reacher2D", CG.Reacher2DJAX(horizon=100), [True, False], losses, gamma=0.98)
    for da in [2, 6, 12]:
        add(f"Swimmer_da{da}", CG.MultiJointSwimmerJAX(num_joints=da), [True], losses)

    add("MountainCar_plain", CG.MountainCarContinuousJAX(), [True], losses)
    for pot in ["energy", "deceptive_position"]:
        for mode in ["standard_pbrs", "bc_aprp"]:
            beta = 10.0 if pot == "deceptive_position" else 1.0
            add(f"MountainCar_{pot}_{mode}", CG.MountainCarContinuousJAX(potential=pot), [True],
                [(lbl, {**lkw, "mode": mode, "shaping_coef": beta}) for lbl, lkw in losses])

    # state_dependent_std=True on Pendulum & Swimmer_da6
    add("Pendulum", CG.PendulumContinuousJAX(), [True], losses, state_dep_std=True, lr=1e-3, epochs=10, num_minibatches=8)
    add("Swimmer_da6", CG.MultiJointSwimmerJAX(num_joints=6), [True], losses, state_dep_std=True)

    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite C: MinAtar ConvNet (PyTorch Apple-AMX, 16 seeds x 204,800 steps)
# ======================================================================

def suite_c():
    print("=== Suite C: suite_c_minatar_convnet ===", flush=True)
    t0 = time.time()
    path = "suite_c_minatar_convnet.json"
    res = load_json(path, dict(runs=[]))
    seeds = list(range(2)) if SMOKE else list(range(16))
    n_upd = 4 if SMOKE else 200

    meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bipo_chi2_rb_nndiff", dict(loss_type="bipo_chi2_rb", adv_norm_mode="nn_diff")),
        ("bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
        ("bipo_kl_rb_nndiff", dict(loss_type="bipo_kl_rb", adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_adaptive", dict(loss_type="bipo_kl_rb", adv_norm_mode="none", adaptive_tau=True)),
    ]
    for env_name, k in [("breakout", 9), ("asterix", 15)]:
        for label, mkw in meths:
            if _has_tag(res["runs"], env=env_name, method=label):
                continue
            t1 = time.time()
            cfg = TPP.TorchPixelConfig(
                env_name=env_name, num_actions=k, num_envs=16, rollout_len=64,
                num_updates=n_upd, lr=5e-4, ent_coef=0.01, **mkw,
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
                steps_per_seed=16 * 64 * n_upd,
                final_return=iqm_ci(finals), auc_return=iqm_ci(aucs),
                per_seed_final=finals, exact_kl_final=float(np.mean(kls)),
                policy_entropy_final=float(np.mean(ents)),
                elapsed_sec=round(time.time() - t1, 1),
            )
            res["runs"].append(row)
            r_iqm = row["final_return"]
            print(f"  MinAtar {env_name} {label} | ret={r_iqm['iqm']:.2f} [{r_iqm['ci_low']:.2f},{r_iqm['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)
            save_json(path, res)

    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


# ======================================================================
# Suite D: Pixel Atari ALE/Boxing-v5 84x84x4 Nature-CNN (8 seeds x 256k agent steps)
# ======================================================================

def _run_one_atari_seed(task):
    import torch
    label, mkw, sd, n_envs, r_len, n_upd = task
    torch.set_num_threads(2)
    cfg = TPP.TorchPixelConfig(
        env_name="ALE/Boxing-v5", num_actions=18, num_envs=n_envs, rollout_len=r_len,
        num_updates=n_upd, lr=2.5e-4, ent_coef=0.01, vf_coef=0.5, **mkw,
    )
    envs = TPP.make_atari_pixel84_env("ALE/Boxing-v5", num_envs=n_envs, seed=0, use_async=False)
    try:
        h = TPP.train_atari_torch_single_seed(cfg, sd, envs=envs)
    finally:
        envs.close()
    r = np.asarray(h["mean_true_episode_return"], dtype=np.float64)
    tail = max(1, len(r) // 5)
    ckpt_dict = dict(
        final_return=float(r[-tail:].mean()),
        auc_return=float(r.mean()),
        exact_kl_final=float(np.mean(h["exact_kl"][-tail:])),
        policy_entropy_final=float(np.mean(h["policy_entropy"][-tail:])),
        wall_time_s=round(h["wall_time_s"], 1),
    )
    return label, sd, ckpt_dict


def _finalize_atari_method(res, label, seeds, n_envs, r_len, n_upd):
    if _has_tag(res["runs"], env="ALE/Boxing-v5", method=label):
        return
    ckpt = res["seed_checkpoints"].get(label, {})
    if not all(str(sd) in ckpt for sd in seeds):
        return
    finals = [ckpt[str(sd)]["final_return"] for sd in seeds]
    aucs = [ckpt[str(sd)]["auc_return"] for sd in seeds]
    row = dict(
        env="ALE/Boxing-v5", method=label, num_seeds=len(seeds),
        agent_steps_per_seed=n_envs * r_len * n_upd,
        atari_frames_per_seed=4 * n_envs * r_len * n_upd,
        final_return=iqm_ci(finals), auc_return=iqm_ci(aucs),
        per_seed_final=finals,
        exact_kl_final=float(np.mean([ckpt[str(sd)]["exact_kl_final"] for sd in seeds])),
        policy_entropy_final=float(np.mean([ckpt[str(sd)]["policy_entropy_final"] for sd in seeds])),
        elapsed_sec=round(sum(ckpt[str(sd)]["wall_time_s"] for sd in seeds), 1),
    )
    res["runs"].append(row)
    r_iqm = row["final_return"]
    print(f"  Atari {label} | ret={r_iqm['iqm']:.2f} [{r_iqm['ci_low']:.2f},{r_iqm['ci_high']:.2f}] ({row['elapsed_sec']}s)", flush=True)


def suite_d(methods_filter=None):
    print("=== Suite D: suite_d_pixel_atari_boxing ===", flush=True)
    t0 = time.time()
    path = "suite_d_pixel_atari_boxing.json"
    res = load_json(path, dict(runs=[], seed_checkpoints={}))
    seeds = list(range(2)) if SMOKE else list(range(8))
    n_envs = 4 if SMOKE else 16
    r_len = 32 if SMOKE else 128
    n_upd = 3 if SMOKE else 125  # 16 * 128 * 125 = 256,000 agent steps = 1,024,000 frames

    meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bipo_chi2_rb_adaptive", dict(loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True)),
        ("bipo_kl_rb_nndiff", dict(loss_type="bipo_kl_rb", adv_norm_mode="nn_diff")),
        ("bipo_kl_rb_adaptive", dict(loss_type="bipo_kl_rb", adv_norm_mode="none", adaptive_tau=True)),
    ]
    if methods_filter:
        allowed = set(methods_filter.split(","))
        meths = [m for m in meths if m[0] in allowed]

    # Collect missing (label, sd) pairs (seed-outer, method-inner so all methods advance evenly)
    tasks = []
    for sd in seeds:
        for label, mkw in meths:
            ckpt = res["seed_checkpoints"].setdefault(label, {})
            if str(sd) not in ckpt:
                tasks.append((label, mkw, sd))

    print(f"  Remaining Atari tasks: {len(tasks)} (already cached: {sum(len(res['seed_checkpoints'].get(m[0], {})) for m in meths)})", flush=True)
    if tasks:
        import torch
        torch.set_num_threads(2)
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
                _finalize_atari_method(res, label, seeds, n_envs, r_len, n_upd)
                save_json(path, res)
        finally:
            envs.close()

    for label, _ in meths:
        _finalize_atari_method(res, label, seeds, n_envs, r_len, n_upd)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(path, res)


def patch_a_diag():
    print("=== Patching Suite A diagnostics (matched_rollout_vs_B, thm4_same_iterate_regimes) ===", flush=True)
    path = "suite_a_diagnostics_and_discrete.json"
    res = load_json(path, {})
    assert res, f"{OUT_DIR / path} not found or empty!"
    res["matched_rollout_vs_B"] = _matched_rollout_vs_B()
    res["thm4_same_iterate_regimes"] = _thm4_same_iterate()
    save_json(path, res)
    print("  Patched suite_a_diagnostics_and_discrete.json cleanly.", flush=True)


def main():
    global SMOKE, OUT_DIR, RESUME
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "a", "b", "c", "d"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--patch-a-diag", action="store_true")
    ap.add_argument("--methods", default=None)
    a = ap.parse_args()
    SMOKE = a.smoke
    RESUME = a.resume
    if SMOKE:
        OUT_DIR = ROOT / "results" / "v3_final_smoke"
    if a.patch_a_diag:
        patch_a_diag()
        return
    for k, f in [("a", suite_a), ("b", suite_b), ("c", suite_c),
                 ("d", lambda: suite_d(methods_filter=a.methods))]:
        if a.suite in ("all", k):
            f()


if __name__ == "__main__":
    main()
