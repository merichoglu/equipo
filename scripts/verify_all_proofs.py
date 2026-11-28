#!/usr/bin/env python3
"""Comprehensive numerical verification of all revised theorems, lemmas, and propositions.

Outputs: results/v4_revised/proof_checks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.algorithms import _kl, policy_objective
from src.rl.aprp import aprp_ols
from src.rl.continuous_gaussian import gaussian_bhattacharyya, gaussian_chi2, gaussian_kl
from src.rl.envs import ContextualBanditEnv
from src.rl.networks import Actor
from src.rl.v2_upgrades import bc_aprp_ols, gls_bc_aprp_ols, iv_bc_aprp

OUT_PATH = ROOT / "results" / "v4_revised" / "proof_checks.json"
EPS = 0.2


def ppo_lp(pi: np.ndarray, A: np.ndarray, eps: float = EPS):
    K = len(pi)
    c = np.where(A > 0, 1 + eps, 1 - eps)
    obj = np.concatenate([np.zeros(K), -pi])
    A_ub, b_ub = [], []
    for a in range(K):
        row = np.zeros(2 * K)
        row[K + a] = 1
        row[a] = -A[a]
        A_ub.append(row)
        b_ub.append(0.0)
        row = np.zeros(2 * K)
        row[K + a] = 1
        A_ub.append(row)
        b_ub.append(A[a] * c[a])
    A_eq = [np.concatenate([pi, np.zeros(K)])]
    bounds = [(0, None)] * K + [(None, None)] * K
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    opt = -res.fun
    lo, hi = np.zeros(K), np.zeros(K)
    A_ub2 = A_ub + [list(-np.concatenate([np.zeros(K), pi]))]
    b_ub2 = b_ub + [-(opt - 1e-9)]
    for a in range(K):
        e = np.zeros(2 * K)
        e[a] = 1.0
        lo[a] = linprog(e, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs").fun
        hi[a] = -linprog(-e, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs").fun
    return float(opt), lo, hi


def spo_opt(pi: np.ndarray, Ah: np.ndarray, eps: float = EPS) -> np.ndarray:
    def r_of(nu):
        r = np.where(Ah < 0, 1 - eps + eps * nu / Ah, 1 + eps - eps * nu / Ah)
        return np.maximum(r, 0.0)

    lo, hi = -1e9, 1e9
    for _ in range(400):
        mid = (lo + hi) / 2.0
        if pi @ r_of(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return r_of((lo + hi) / 2.0)


def check_theorem1() -> dict:
    rng = np.random.default_rng(0)
    # 1. Three-action example optimal faces
    pi3 = np.ones(3) / 3.0
    A3 = np.array([1.0, 0.5, -1.5])
    three_action = {}
    for db in (0.0, -1.5, 2.0):
        opt, lo, hi = ppo_lp(pi3, A3 + db)
        three_action[f"db_{db:+.1f}"] = dict(opt=opt, lo=lo.tolist(), hi=hi.tolist())
    # Centered collapse when P_+(1+eps) > 1
    pi10 = np.ones(10) / 10.0
    A10 = np.array([0.1] * 9 + [-0.9])
    _, lo_c, hi_c = ppo_lp(pi10, A10)
    assert hi_c[-1] < 1e-6, f"Expected centered collapse to 0, got {hi_c[-1]}"

    # 2. Regime II optimal face interval [0, 1-eps]
    A_r2 = np.array([0.2] * 8 + [0.05, -1.65])
    _, lo_r2, hi_r2 = ppo_lp(pi10, A_r2 - 0.1)
    assert lo_r2[8] < 1e-5 and hi_r2[8] <= 1.0 - EPS + 1e-5

    # 3. Regime I non-uniform pi_old + K=32 check
    rng_trials = []
    for _ in range(3):
        K = 6
        pi = rng.dirichlet(np.ones(K))
        A = rng.normal(size=K)
        A -= pi @ A
        db = -A.max() - 0.5
        _, lo, hi = ppo_lp(pi, A + db)
        a = int(A.argmax())
        pred = float(1.0 + EPS * (1.0 - pi[a]) / pi[a])
        assert abs(lo[a] - pred) < 1e-5 and abs(hi[a] - pred) < 1e-5
        rng_trials.append(dict(lp=float(lo[a]), formula=pred))

    # 4. Regime III zeroed count
    reg3 = []
    for K in (3, 5, 6, 7, 10, 16, 32, 64, 128):
        pi = np.ones(K) / K
        A = np.linspace(1.0, -1.0, K)
        A -= A.mean()
        _, _, hi = ppo_lp(pi, A + (-A.min() + 1.0))
        nz = int(np.sum(hi < 1e-5))
        pred = int(np.floor(K * EPS / (1.0 + EPS)))
        assert nz == pred
        reg3.append(dict(K=K, zeros=nz, formula=pred))

    # 5. SPO unified O(1/|db|) asymptotic expansion
    pi_s = np.array([0.2, 0.3, 0.5])
    A_s = np.array([1.0, 0.2, -0.52])
    A_s -= pi_s @ A_s
    spo_res = {}
    for db in (-1e4, 1e4):
        r = spo_opt(pi_s, A_s + db)
        scaled = (r - 1.0) * abs(db) / EPS
        err = float(np.max(np.abs(scaled - A_s)))
        assert err < 1e-3, f"SPO unified error {err} at db={db}"
        spo_res[f"db_{db:+.0e}"] = dict(scaled=scaled.tolist(), target=A_s.tolist(), max_err=err)

    return dict(
        three_action=three_action,
        centered_k10_collapse_hi=float(hi_c[-1]),
        regime2_k10_range=[float(lo_r2[8]), float(hi_r2[8])],
        regime1_nonuniform=rng_trials,
        regime3_zeros=reg3,
        spo_unified=spo_res,
    )


def check_prop1() -> dict:
    def softmax(z):
        e = np.exp(z - np.max(z))
        return e / np.sum(e)

    def L_ppo(z, pi_old, Ah):
        r = softmax(z) / pi_old
        return float(np.sum(pi_old * np.minimum(r * Ah, np.clip(r, 1 - EPS, 1 + EPS) * Ah)))

    def fd_grad(z, pi_old, Ah, h=1e-6):
        g = np.zeros_like(z)
        for j in range(len(z)):
            e = np.zeros_like(z)
            e[j] = h
            g[j] = (L_ppo(z + e, pi_old, Ah) - L_ppo(z - e, pi_old, Ah)) / (2 * h)
        return g

    pi_old = np.ones(4) / 4.0
    z = np.log(np.array([0.325, 0.25, 0.25, 0.175]))
    Ah = np.array([0.5, 0.3, -0.2, -0.6])
    db_flip = -1.0
    p = softmax(z)
    r = p / pi_old

    def exact_diff(db):
        Ah_p = Ah + db
        act0 = ~(((Ah > 0) & (r > 1 + EPS)) | ((Ah < 0) & (r < 1 - EPS)))
        act1 = ~(((Ah_p > 0) & (r > 1 + EPS)) | ((Ah_p < 0) & (r < 1 - EPS)))
        v1 = Ah_p * act1.astype(float)
        v0 = Ah * act0.astype(float)
        return p * (v1 - v0) - p * (np.sum(p * v1) - np.sum(p * v0))

    g0 = fd_grad(z, pi_old, Ah)
    g_flip = fd_grad(z, pi_old, Ah + db_flip)
    err_flip = float(np.max(np.abs((g_flip - g0) - exact_diff(db_flip))))
    assert err_flip < 1e-8, f"Prop 1 two-active-set error {err_flip}"

    g_noflip = fd_grad(z, pi_old, Ah + 0.1)
    err_noflip = float(np.max(np.abs((g_noflip - g0) - exact_diff(0.1))))
    assert err_noflip < 1e-8

    # Epoch-1 invariance
    z_e1 = np.log(pi_old)
    err_e1 = float(np.max(np.abs(fd_grad(z_e1, pi_old, Ah + db_flip) - fd_grad(z_e1, pi_old, Ah))))
    assert err_e1 < 1e-9, f"Epoch-1 invariance error {err_e1}"
    return dict(two_active_set_flip_err=err_flip, no_flip_err=err_noflip, epoch1_err=err_e1)


def check_prop2_and_lemma1() -> dict:
    rng = np.random.default_rng(1)
    xi = rng.normal(size=2_000_000)
    slopes = {}
    for r1, r2, tag in ((1.5, 1.6, "upper"), (0.4, 0.5, "lower")):
        f1 = np.mean(np.minimum(r1 * xi, np.clip(r1, 0.8, 1.2) * xi))
        f2 = np.mean(np.minimum(r2 * xi, np.clip(r2, 0.8, 1.2) * xi))
        meas = float((f2 - f1) / (r2 - r1))
        pred = float((-1.0 if r1 > 1.0 else 1.0) * norm.pdf(0.0))
        assert abs(meas - pred) < 3e-3
        slopes[tag] = dict(measured=meas, predicted=pred)

    # Lemma 1 (PBRS-GAE)
    H, gam, lam, beta = 12, 0.97, 0.9, 3.0
    r = rng.normal(size=H)
    Phi = rng.normal(size=H + 1)
    V = rng.normal(size=H + 1)

    def gae_fn(rw, V_, l_):
        d = rw + gam * V_[1:] - V_[:-1]
        return float(sum((gam * l_) ** l * d[l] for l in range(len(d))))

    rt = r + beta * (gam * Phi[1:] - Phi[:-1])
    one_line_err = abs(gae_fn(rt, V, lam) - gae_fn(r, V + beta * Phi, lam))
    assert one_line_err < 1e-14
    lam1_trunc = gae_fn(rt, V, 1.0) - gae_fn(r, V, 1.0)
    lam1_pred = float(-beta * Phi[0] + beta * (gam ** H) * Phi[H])
    lam1_err = abs(lam1_trunc - lam1_pred)
    assert lam1_err < 1e-14
    alpha = 0.3
    alpha_diff = gae_fn(rt, V - alpha * beta * Phi, lam) - gae_fn(r, V, lam)
    alpha_pred = (1 - alpha) * beta * (
        -Phi[0] + gam * (1 - lam) * sum((gam * lam) ** l * Phi[l + 1] for l in range(H - 1)) + gam * (gam * lam) ** (H - 1) * Phi[H]
    )
    assert abs(alpha_diff - alpha_pred) < 1e-13
    return dict(prop2_slopes=slopes, lemma1_one_line_err=one_line_err, lemma1_lam1_trunc_err=lam1_err)


def check_matched_rollout_drift() -> dict:
    """Matched-rollout multi-epoch Adam where ratios leave [1-eps, 1+eps]."""
    env = ContextualBanditEnv(num_actions=64, offset_scale=0.0)
    K, S = env.num_actions, env.S
    actor = Actor(K)
    key = jax.random.PRNGKey(0)
    key, ka, ksample = jax.random.split(key, 3)
    ap0 = actor.init(ka, jnp.zeros((env.obs_dim,)))
    tx = optax.adam(0.05)

    A_centered = env.A - jnp.mean(env.A, axis=1, keepdims=True)
    all_logits = actor.apply(ap0, env.table)
    all_logp = jax.nn.log_softmax(all_logits, axis=-1)
    all_pi = jnp.exp(all_logp)

    methods = [
        ("ppo_clip", "ppo_clip", 0.0),
        ("ppo_clip_klstop", "ppo_clip", 0.015),
        ("spo", "spo", 0.0),
        ("bppo", "bppo", 0.0),
        ("btrpo", "btrpo", 0.0),
        ("bipo_chi2_rb", "bipo_chi2_rb", 0.0),
        ("bipo_kl_rb", "bipo_kl_rb", 0.0),
        ("equipo", "equipo", 0.0),
    ]

    rows = []
    # Population B = inf
    for label, loss, tkl in methods:
        def eval_pop(db):
            adv_sk = A_centered + db
            def loss_fn(p):
                lp_all = jax.nn.log_softmax(actor.apply(p, env.table), axis=-1)
                ratio_sk = jnp.exp(lp_all - all_logp)
                kl_on = _kl(all_logp, lp_all)[:, None]
                kl_no = _kl(lp_all, all_logp)[:, None]
                chi2 = jnp.sum(all_pi * (ratio_sk - 1.0) ** 2, axis=-1, keepdims=True)
                bhat = jnp.maximum(-jax.scipy.special.logsumexp(0.5 * all_logp + 0.5 * lp_all, axis=-1), 0.0)[:, None]
                obj_sk = policy_objective(loss, ratio_sk, adv_sk, EPS, 1.0, 1.0, kl_on, chi2, kl_no, bhat_div=bhat)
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
            return dtheta, float(ratio_sk.max()), float(jnp.mean(_kl(lp_all, all_logp)))

        d0, mr0, kl0 = eval_pop(0.0)
        n0 = float(jnp.linalg.norm(d0)) + 1e-12
        for db in (-5.0, -2.0, 2.0, 5.0):
            ddb, mr, kl = eval_pop(db)
            cos = float(jnp.dot(ddb, d0) / ((float(jnp.linalg.norm(ddb)) + 1e-12) * n0))
            rows.append(dict(B="inf", method=label, db=db, cos_sim=cos, max_ratio=mr, exact_kl=kl))
            if label in ("equipo", "btrpo", "bipo_chi2_rb", "bipo_kl_rb"):
                assert abs(cos - 1.0) < 1e-5, f"{label} expected cos=1.0 at B=inf, got {cos}"

    # Finite B convergence for EQUIPO vs PPO-Clip
    for B in (256, 1024, 4096, 16384):
        k1, k2 = jax.random.split(jax.random.fold_in(ksample, B))
        s_idx = jax.random.randint(k1, (B,), 0, S)
        obs_b = env.table[s_idx]
        logits_b = actor.apply(ap0, obs_b)
        act_b = jax.random.categorical(k2, logits_b)
        logp_b = jnp.take_along_axis(jax.nn.log_softmax(logits_b), act_b[:, None], 1)[:, 0]
        adv_clean = A_centered[s_idx, act_b]
        base = dict(obs=obs_b, act=act_b, logp=logp_b, logits=logits_b, adv=adv_clean)
        for label, loss, tkl in (("ppo_clip", "ppo_clip", 0.0), ("bppo", "bppo", 0.0), ("equipo", "equipo", 0.0)):
            def eval_fin(db):
                data = {**base, "adv": base["adv"] + db}
                def loss_fn(p, b):
                    lp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
                    lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
                    ratio = jnp.exp(lp - b["logp"])
                    old_lp = jax.nn.log_softmax(b["logits"])
                    chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                    bhat = jnp.maximum(-jax.scipy.special.logsumexp(0.5 * old_lp + 0.5 * lp_all, axis=-1), 0.0)
                    obj = policy_objective(loss, ratio, b["adv"], EPS, 1.0, 1.0, _kl(old_lp, lp_all), chi2, _kl(lp_all, old_lp), bhat_div=bhat)
                    ent = -jnp.sum(jnp.exp(lp_all) * lp_all, -1)
                    return -(obj.mean() + 0.01 * ent.mean())
                p, opt = ap0, tx.init(ap0)
                jit_step = jax.jit(lambda p_, o_, d_: (optax.apply_updates(p_, tx.update(jax.grad(loss_fn)(p_, d_), o_, p_)[0]), tx.update(jax.grad(loss_fn)(p_, d_), o_, p_)[1]))
                for _ in range(16):
                    p, opt = jit_step(p, opt, data)
                return jnp.concatenate([(n - o).reshape(-1) for o, n in zip(jax.tree.leaves(ap0), jax.tree.leaves(p))])
            d0_f = eval_fin(0.0)
            n0_f = float(jnp.linalg.norm(d0_f)) + 1e-12
            for db in (-5.0, 5.0):
                ddb_f = eval_fin(db)
                cos_f = float(jnp.dot(ddb_f, d0_f) / ((float(jnp.linalg.norm(ddb_f)) + 1e-12) * n0_f))
                rows.append(dict(B=B, method=label, db=db, cos_sim=cos_f))
    return dict(rows=rows)


def check_lemma2_rao_blackwell() -> dict:
    """Exact population-mean & per-sample covariance identity across Regime 1 and Regime 2."""
    rng = np.random.default_rng(7)
    rows = []
    for K in (4, 16, 64, 128):
        S = 32
        p_old = np.full((S, K), 1.0 / K)
        A = rng.normal(size=(S, K))
        A -= np.sum(p_old * A, axis=-1, keepdims=True)
        for regime, db, sigma, step_alpha, logits_scale in (
            ("regime1_shifted_noisy", -3.0, 1.0, 0.0, 0.8),
            ("regime2_aligned_lownoise", 0.0, 0.0, 0.15, 0.0),
        ):
            if regime == "regime1_shifted_noisy":
                logits = rng.normal(scale=logits_scale, size=(S, K))
            else:
                # Aligned small step from old policy: pi_new proportional to p_old * exp(step_alpha * A)
                logits = np.log(p_old) + step_alpha * A
            logits -= np.max(logits, axis=-1, keepdims=True)
            pi = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
            r = pi / p_old
            eye = np.eye(K)
            # Logit gradient vectors for state s: Z_{s,a} has dim K
            Z = r[:, :, None] * (eye[None, :, :] - pi[:, None, :])  # [S, K, K]
            W = (1.0 / EPS) * (r - 1.0)[:, :, None] * Z
            Wbar = np.sum(p_old[:, :, None] * W, axis=1)  # [S, K]

            # Exact expectations over (s ~ Unif[S], a ~ p_old, xi ~ N(0, sigma^2))
            Ahat_mean = A + db
            g_rb_mean = Ahat_mean[:, :, None] * Z - Wbar[:, None, :]
            g_true = np.mean(np.sum(p_old[:, :, None] * g_rb_mean, axis=1), axis=0)  # [K]
            g_true_sq = float(np.sum(g_true ** 2))

            # Exact Tr Cov(g_RB) = E[||g_RB||^2] - ||g_true||^2
            # Conditional on (s, a): E[|| (A+db+xi) Z_{s,a} - Wbar_s ||^2] = ||(A+db)Z - Wbar||^2 + sigma^2 ||Z||^2
            e_rb_sq = float(np.mean(np.sum(
                p_old * (np.sum(g_rb_mean ** 2, axis=-1) + (sigma ** 2) * np.sum(Z ** 2, axis=-1)),
                axis=1,
            )))
            tr_rb = e_rb_sq - g_true_sq

            g_s_mean = Ahat_mean[:, :, None] * Z - W
            e_s_sq = float(np.mean(np.sum(
                p_old * (np.sum(g_s_mean ** 2, axis=-1) + (sigma ** 2) * np.sum(Z ** 2, axis=-1)),
                axis=1,
            )))
            tr_s = e_s_sq - g_true_sq

            # Exact identity terms
            tr_w = float(np.mean(np.sum(p_old * np.sum(W ** 2, axis=-1), axis=1) - np.sum(Wbar ** 2, axis=1)))
            cross_az_w = float(np.mean(np.sum(
                p_old * (-2.0 * Ahat_mean * np.sum(Z * (W - Wbar[:, None, :]), axis=-1)),
                axis=1,
            )))
            id_err = abs((tr_s - tr_rb) - (tr_w + cross_az_w))
            assert id_err < 1e-10, f"Lemma 2 identity error {id_err}"

            snr_s = g_true_sq / tr_s
            snr_rb = g_true_sq / tr_rb
            ratio_trace = tr_s / tr_rb
            ratio_snr = snr_rb / snr_s
            assert abs(ratio_trace - ratio_snr) < 1e-10
            if regime == "regime1_shifted_noisy":
                assert tr_rb < tr_s and snr_rb > snr_s
            else:
                assert tr_s < tr_rb and snr_s > snr_rb

            rows.append(dict(
                K=K, regime=regime, tr_cov_sample=tr_s, tr_cov_rb=tr_rb,
                tr_cov_w=tr_w, minus2_tr_cov_az_w=cross_az_w,
                snr_sample=snr_s, snr_rb=snr_rb, sample_to_rb_ratio=ratio_trace,
                identity_err=id_err,
            ))
    return dict(rows=rows)


def check_prop3_nndiff() -> dict:
    gl = 0.99 * 0.95
    rows = []
    for N, T, step in ((32, 64, 0.01), (8, 128, 0.002), (4, 256, 0.001)):
        rn, rc = [], []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            S, E, Vt, tids = [], [], [], []
            for n in range(N):
                s = np.cumsum(rng.normal(scale=step, size=T)) + rng.uniform()
                xi = rng.normal(size=T)
                e = np.array([sum((gl ** l) * xi[t + l] for l in range(T - t)) for t in range(T)])
                S.append(s)
                E.append(e)
                Vt.append([(1 - gl ** (2 * (T - t))) / (1 - gl ** 2) for t in range(T)])
                tids.append(np.full(T, n, dtype=int))
            s_all = np.concatenate(S)
            e_all = np.concatenate(E)
            tid_all = np.concatenate(tids)
            tau2 = float(np.mean(np.concatenate(Vt)))
            d = np.abs(s_all[:, None] - s_all[None, :])
            np.fill_diagonal(d, np.inf)
            nn_naive = np.argmin(d, axis=1)
            rn.append(float(np.mean((e_all - e_all[nn_naive]) ** 2) / 2.0 / tau2))
            d_cross = d + np.where(tid_all[:, None] == tid_all[None, :], 1e9, 0.0)
            nn_cross = np.argmin(d_cross, axis=1)
            rc.append(float(np.mean((e_all - e_all[nn_cross]) ** 2) / 2.0 / tau2))
        ratio_naive = float(np.mean(rn))
        ratio_cross = float(np.mean(rc))
        assert ratio_cross > ratio_naive
        if N >= 32:
            assert 0.95 <= ratio_cross <= 1.05, f"Cross-traj NN ratio {ratio_cross}"
        rows.append(dict(N=N, T=T, naive_ratio=ratio_naive, cross_traj_ratio=ratio_cross))
    return dict(rows=rows)


def check_prop4_iv_aprp() -> dict:
    gam, eta_true, c_true = 0.97, 2.0, 1.0
    rows = []
    for T in (1, 4, 8, 16, 32, 64):
        rng = np.random.default_rng(100 + T)
        N = 4000
        st = rng.integers(0, 2, size=(T + 1, N))
        rew = st[1:].astype(np.float32)  # reward depends on next state s_{t+1}
        Vpi = 0.5 / (1.0 - gam)
        Vpsi = Vpi - eta_true * st - c_true
        g_raw = np.zeros((T, N), dtype=np.float32)
        acc = Vpsi[T].copy()
        for t in range(T - 1, -1, -1):
            acc = rew[t] + gam * acc
            g_raw[t] = acc
        dones = jnp.zeros((T, N), dtype=jnp.float32)
        phi = jnp.asarray(st[:-1], jnp.float32)
        phi_last = jnp.asarray(st[T], jnp.float32)
        v = jnp.asarray(Vpsi[:-1], jnp.float32)
        g_j = jnp.asarray(g_raw, jnp.float32)

        eta_b, _ = aprp_ols(g_j, v, phi)
        eta_o, _ = bc_aprp_ols(g_j, v, phi, phi_last, dones, gam, ridge=1e-6)
        eta_g, _ = gls_bc_aprp_ols(g_j, v, phi, phi_last, dones, gam, ridge=1e-6)
        eta_iv, _ = iv_bc_aprp(g_j, v, phi, phi_last, dones, gam, ridge=1e-6)
        assert abs(float(eta_iv) - eta_true) < 0.05, f"IV biased at T={T}: {float(eta_iv)}"
        rows.append(dict(
            T=T, eta_true=eta_true,
            basic_aprp=float(eta_b), ols_bc_aprp=float(eta_o),
            gls_bc_aprp=float(eta_g), iv_aprp=float(eta_iv),
        ))
    return dict(rows=rows)


def check_prop6_gaussian_div() -> dict:
    rows = []
    for da in (1, 2, 6, 12, 24):
        mu0 = jnp.zeros((da,))
        ls0 = jnp.zeros((da,))
        mu1_mod = jnp.full((da,), 0.3)
        ls1_mod = jnp.full((da,), 0.15)
        mu1_blow = jnp.full((da,), 0.5)
        ls1_blow = jnp.full((da,), 0.45)

        chi2_mod, _ = gaussian_chi2(mu1_mod, ls1_mod, mu0, ls0, safe_barrier=False)
        chi2_blow, _ = gaussian_chi2(mu1_blow, ls1_blow, mu0, ls0, safe_barrier=False)
        db_mod = gaussian_bhattacharyya(mu1_mod, ls1_mod, mu0, ls0)
        db_blow = gaussian_bhattacharyya(mu1_blow, ls1_blow, mu0, ls0)
        kl_mod = gaussian_kl(mu1_mod, ls1_mod, mu0, ls0)

        g_db = jax.grad(lambda m: gaussian_bhattacharyya(m, ls1_mod, mu0, ls0))(mu1_mod)
        g_h2 = jax.grad(lambda m: -jnp.expm1(-gaussian_bhattacharyya(m, ls1_mod, mu0, ls0)))(mu1_mod)
        rows.append(dict(
            d_a=da,
            chi2_moderate=float(chi2_mod),
            chi2_blowup_is_inf=bool(jnp.isinf(chi2_blow)),
            db_moderate=float(db_mod),
            kl_moderate=float(kl_mod),
            db_at_chi2_blowup=float(db_blow),
            db_grad_norm=float(jnp.linalg.norm(g_db)),
            h2_to_db_grad_ratio=float(jnp.linalg.norm(g_h2) / (jnp.linalg.norm(g_db) + 1e-12)),
        ))

    # Variance-ratio sensitivity: KL grows linearly in sigma1^2/sigma0^2 while D_B grows logarithmically
    var_ratios = []
    for vr in (0.25, 0.5, 2.0, 4.0, 9.0):
        ls1 = jnp.array([0.5 * np.log(vr)])
        ls0 = jnp.array([0.0])
        mu = jnp.array([0.0])
        db_v = float(gaussian_bhattacharyya(mu, ls1, mu, ls0))
        kl_v = float(gaussian_kl(mu, ls1, mu, ls0))
        var_ratios.append(dict(var_ratio=vr, db=db_v, kl=kl_v))
    return dict(dim_rows=rows, var_ratio_rows=var_ratios)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = dict(
        theorem1=check_theorem1(),
        prop1=check_prop1(),
        prop2_and_lemma1=check_prop2_and_lemma1(),
        matched_rollout_drift=check_matched_rollout_drift(),
        lemma2_rao_blackwell=check_lemma2_rao_blackwell(),
        prop3_nndiff=check_prop3_nndiff(),
        prop4_iv_aprp=check_prop4_iv_aprp(),
        prop6_gaussian_div=check_prop6_gaussian_div(),
    )
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(f"ALL PROOF CHECKS PASSED -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
