"""V2 methodological upgrades: NN-Diff scaling, BC-APRP, and Critic-Feat/Skip-Phi baselines.

Imports and extends src/rl/{envs,networks,algorithms,aprp}.py without modifying them.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .algorithms import _kl, policy_objective, process_advantages as _v1_process_advantages
from .aprp import RIDGE, aprp_ols, gae, mc_returns
from .envs import EnvParams, auto_step
from .networks import Actor, Critic


@dataclass(frozen=True)
class V2TrainConfig:
    env: Any = None
    loss_type: str = "ppo_clip"
    # "standard_pbrs" | "aprp" | "eb_aprp" | "bc_aprp" | "critic_feat_phi" | "critic_skip_phi"
    mode: str = "standard_pbrs"
    shaping_coef: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    num_envs: int = 16
    rollout_len: int = 32
    num_updates: int = 100
    actor_lr: float = 3e-4
    actor_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    tau: float = 1.0
    kl_beta: float = 1.0
    eb_prior_var: float = 1e-2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    critic_lr: float = 1e-3
    critic_epochs: int = 4
    critic_l2_reg: float = 0.0
    # "batch_norm" | "td_scale" | "none" | "nn_diff"
    adv_norm_mode: str = "batch_norm"
    center_adv: bool = True
    scale_mode: str = "td"
    state_bias_scale: float = 0.0
    state_bias_before_norm: bool = True
    # V2-specific options
    reward_scale: float = 1.0
    reward_offset: float = 0.0
    return_rms_critic: bool = False
    critic_phi_scale: str = "beta"   # "beta" (shaping_coef * phi) | "unit" (phi) for critic_feat_phi
    critic_skip_w0: float = 1.0      # initial w for critic_skip_phi (0.0 or 1.0)
    # Adaptive-tau dual (Lagrange multiplier) targeting a fixed divergence
    adaptive_tau: bool = False
    adaptive_tau_warmstart: bool = True
    target_div: float = 0.015
    dual_lr: float = 0.5
    target_kl: float = 0.0
    btrpo_beta: float = -1.0
    const_adv_shift: float = 0.0
    scale_decoupled: bool = False
    hinge_coef: float = 0.0
    adapt_beta: bool = True
    use_batch_std_scale: bool = False


def nn_diff_scale(obs_flat: jnp.ndarray, adv_flat: jnp.ndarray, traj_ids: jnp.ndarray | None = None):
    """Cross-trajectory state-paired nearest-neighbor difference scale (NN-Diff).

    Args:
        obs_flat: [B, obs_dim] flattened observations.
        adv_flat: [B] flattened advantages.
        traj_ids: Optional [B] integer trajectory indices to prevent same-trajectory pairing.

    Returns:
        (adv_scaled [B], tau_nn scalar)
    """
    b = obs_flat.shape[0]
    mean = jnp.mean(obs_flat, axis=0, keepdims=True)
    std = jnp.std(obs_flat, axis=0, keepdims=True)
    z = (obs_flat - mean) / (std + 1e-6)
    z_sq = jnp.sum(z ** 2, axis=-1)
    dist_sq = z_sq[:, None] + z_sq[None, :] - 2.0 * (z @ z.T)
    dist_sq = jnp.where(dist_sq < 1e-8, dist_sq + 1e6, dist_sq)
    if traj_ids is not None:
        same_traj = traj_ids[:, None] == traj_ids[None, :]
        has_other = jnp.any(~same_traj, axis=1, keepdims=True)
        dist_sq = dist_sq + jnp.where(has_other & same_traj, 1e12, 0.0)
    dist_sq = dist_sq + jnp.eye(b, dtype=obs_flat.dtype) * 1e12
    nn_idx = jnp.argmin(dist_sq, axis=1)
    tau_nn = jnp.sqrt(0.5 * jnp.mean((adv_flat - adv_flat[nn_idx]) ** 2) + 1e-8)
    adv_scaled = (adv_flat - jnp.mean(adv_flat)) / tau_nn
    return adv_scaled, tau_nn


def compute_tau_boot(dones: jnp.ndarray, gamma: float) -> jnp.ndarray:
    """Exact rollout-boundary survival discount tau_boot [T, N] via reverse scan.

    Carry starts at 1.0; at step t: s_t = gamma * (1.0 - d_t) * s_{t+1}.
    At t = T-1 with d_{T-1} = 0, tau_boot[T-1] = gamma.
    If any done occurred at k >= t, tau_boot[t] = 0.0.
    """
    d = dones.astype(jnp.float32)

    def _step(s_next, d_t):
        s_t = gamma * (1.0 - d_t) * s_next
        return s_t, s_t

    init = jnp.ones((d.shape[1],), dtype=jnp.float32)
    _, tau_boot = jax.lax.scan(_step, init, d, reverse=True)
    return tau_boot


def bc_aprp_ols(
    g_raw: jnp.ndarray,
    v: jnp.ndarray,
    phi: jnp.ndarray,
    phi_last: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    ridge: float = RIDGE,
):
    """Boundary-corrected APRP 2x2 ridge regression.

    Minimizes mean((y - c * x0 - eta * x1)**2) + ridge * eta**2,
    where y = G_raw - v, x0 = 1 - tau_boot, x1 = phi - tau_boot * phi_last.
    Penalizes only eta, with 1e-8 jitter on x0 diagonal.
    """
    tau_boot = compute_tau_boot(dones, gamma)
    y = (g_raw - v).reshape(-1)
    x0 = (1.0 - tau_boot).reshape(-1)
    x1 = (phi - tau_boot * phi_last[None, :]).reshape(-1)

    a00 = jnp.mean(x0 * x0) + 1e-8
    a01 = jnp.mean(x0 * x1)
    a11 = jnp.mean(x1 * x1) + ridge
    b0 = jnp.mean(x0 * y)
    b1 = jnp.mean(x1 * y)

    det = a00 * a11 - a01 * a01
    c = (a11 * b0 - a01 * b1) / det
    eta = (-a01 * b0 + a00 * b1) / det
    return eta, c


def iv_bc_aprp(
    g_raw: jnp.ndarray,
    v: jnp.ndarray,
    phi: jnp.ndarray,
    phi_last: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    ridge: float = RIDGE,
):
    """Weighted Instrumental-Variable Boundary-Corrected APRP (IV-APRP).

    Uses F_t-measurable instruments Z_t = [1 - kappa_det_t, Phi(s_t)] and
    deterministic weights w_t = 1 / max(1 - kappa_det_t, 1 - gamma), solving
    (Z^T W X) [c, eta]^T = Z^T W u cleanly without endogeneity bias from s_T.
    """
    t_len = g_raw.shape[0]
    t_idx = jnp.arange(t_len, dtype=jnp.float32)[:, None]
    kappa_det = jnp.broadcast_to(gamma ** (t_len - t_idx), g_raw.shape).reshape(-1)
    kappa_boot = compute_tau_boot(dones, gamma)

    u = (g_raw - v).reshape(-1)
    x0 = (1.0 - kappa_boot).reshape(-1)
    x1 = (phi - kappa_boot * phi_last[None, :]).reshape(-1)
    z0 = 1.0 - kappa_det
    z1 = phi.reshape(-1)

    w_raw = 1.0 / jnp.maximum(z0, 1.0 - gamma)
    w = w_raw / jnp.sum(w_raw)

    a00 = jnp.sum(w * z0 * x0) + 1e-8
    a01 = jnp.sum(w * z0 * x1)
    a10 = jnp.sum(w * z1 * x0)
    a11 = jnp.sum(w * z1 * x1) + ridge
    b0 = jnp.sum(w * z0 * u)
    b1 = jnp.sum(w * z1 * u)

    det = a00 * a11 - a01 * a10
    valid = jnp.abs(det) >= 1e-8
    safe_det = jnp.where(valid, det, 1.0)
    c_iv = (a11 * b0 - a01 * b1) / safe_det
    eta_iv = jnp.clip((-a10 * b0 + a00 * b1) / safe_det, -1e4, 1e4)
    c = jnp.where(valid, c_iv, b0 / a00)
    eta = jnp.where(valid, eta_iv, jnp.float32(0.0))
    return eta, c


def discrete_bhattacharyya(old_logp_all: jnp.ndarray, logp_all: jnp.ndarray) -> jnp.ndarray:
    """Exact discrete Bhattacharyya divergence D_B = -logsumexp(0.5*log pi_old + 0.5*log pi_new)."""
    return jnp.maximum(-jax.scipy.special.logsumexp(0.5 * old_logp_all + 0.5 * logp_all, axis=-1), 0.0)


def gls_bc_aprp_ols(
    g_raw: jnp.ndarray,
    v: jnp.ndarray,
    phi: jnp.ndarray,
    phi_last: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    ridge: float = RIDGE,
):
    """GLS Boundary-Corrected APRP 2x2 weighted ridge regression.

    Uses GLS weights w_t = 1 / max(1 - tau_t, 1 - gamma) (normalized to sum to 1),
    with ridge penalty only on eta.
    """
    tau_boot = compute_tau_boot(dones, gamma)
    y = (g_raw - v).reshape(-1)
    x0 = (1.0 - tau_boot).reshape(-1)
    x1 = (phi - tau_boot * phi_last[None, :]).reshape(-1)
    w_raw = 1.0 / jnp.maximum(x0, 1.0 - gamma)
    w = w_raw / jnp.sum(w_raw)

    a00 = jnp.sum(w * x0 * x0) + 1e-8
    a01 = jnp.sum(w * x0 * x1)
    a11 = jnp.sum(w * x1 * x1) + ridge
    b0 = jnp.sum(w * x0 * y)
    b1 = jnp.sum(w * x1 * y)

    det = a00 * a11 - a01 * a01
    c = (a11 * b0 - a01 * b1) / det
    eta = (-a01 * b0 + a00 * b1) / det
    return eta, c


def iv_bc_aprp(
    g_raw: jnp.ndarray,
    v: jnp.ndarray,
    phi: jnp.ndarray,
    phi_last: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    ridge: float = RIDGE,
):
    """Weighted Instrumental-Variable Boundary-Corrected APRP (IV-APRP).

    Uses F_t-measurable instruments Z_t = [1 - kappa_det_t, Phi(s_t)] and
    deterministic weights w_t = 1 / max(1 - kappa_det_t, 1 - gamma), solving
    (Z^T W X) [c, eta]^T = Z^T W u cleanly without endogeneity bias from s_T.
    """
    t_len = g_raw.shape[0]
    t_idx = jnp.arange(t_len, dtype=jnp.float32)[:, None]
    kappa_det = jnp.broadcast_to(gamma ** (t_len - t_idx), g_raw.shape).reshape(-1)
    kappa_boot = compute_tau_boot(dones, gamma)

    u = (g_raw - v).reshape(-1)
    x0 = (1.0 - kappa_boot).reshape(-1)
    x1 = (phi - kappa_boot * phi_last[None, :]).reshape(-1)
    z0 = 1.0 - kappa_det
    z1 = phi.reshape(-1)

    w_raw = 1.0 / jnp.maximum(z0, 1.0 - gamma)
    w = w_raw / jnp.sum(w_raw)

    a00 = jnp.sum(w * z0 * x0) + 1e-8
    a01 = jnp.sum(w * z0 * x1)
    a10 = jnp.sum(w * z1 * x0)
    a11 = jnp.sum(w * z1 * x1) + ridge
    b0 = jnp.sum(w * z0 * u)
    b1 = jnp.sum(w * z1 * u)

    det = a00 * a11 - a01 * a10
    valid = jnp.abs(det) >= 1e-8
    safe_det = jnp.where(valid, det, 1.0)
    c_iv = (a11 * b0 - a01 * b1) / safe_det
    eta_iv = jnp.clip((-a10 * b0 + a00 * b1) / safe_det, -1e4, 1e4)
    c = jnp.where(valid, c_iv, b0 / a00)
    eta = jnp.where(valid, eta_iv, jnp.float32(0.0))
    return eta, c


def compute_advantages_v2(
    mode: str,
    true_r: jnp.ndarray,
    shaped_r: jnp.ndarray,
    v: jnp.ndarray,
    v_last: jnp.ndarray,
    phi: jnp.ndarray,
    phi_last: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    lam: float,
    shaping_coef: float = 0.0,
    eb_prior_var: float = 1e-2,
):
    """Compute advantages and critic targets for V1 and V2 modes."""
    if mode == "standard_pbrs":
        target = mc_returns(shaped_r, dones, v_last, gamma)
        adv, delta = gae(shaped_r, v, v_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=jnp.float32(0.0))

    if mode == "standard_pbrs_no_trunc":
        v_last_notrunc = v_last - shaping_coef * phi_last
        target = mc_returns(shaped_r, dones, v_last_notrunc, gamma)
        adv, delta = gae(shaped_r, v, v_last_notrunc, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=jnp.float32(0.0))

    if mode in ("aprp", "eb_aprp"):
        target = mc_returns(true_r, dones, v_last, gamma)
        eta, c = aprp_ols(target, v, phi)
        if mode == "eb_aprp":
            res_var = jnp.var(target - v)
            w = res_var / (res_var + eb_prior_var)
            eta_prior = jnp.sign(shaping_coef) * 0.5 / (jnp.std(phi) + 1e-6)
            eta = (1.0 - w) * eta_prior + w * eta
            c = jnp.mean(target - v) - eta * jnp.mean(phi)
        veff = v + eta * phi + c
        veff_last = v_last + eta * phi_last + c
        adv, delta = gae(true_r, veff, veff_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=eta)

    if mode in ("bc_aprp", "gls_bc_aprp", "iv_aprp", "shrunk_iv_25", "shrunk_iv_50", "shrunk_iv_75"):
        target = mc_returns(true_r, dones, v_last, gamma)
        if mode == "iv_aprp":
            eta, c = iv_bc_aprp(target, v, phi, phi_last, dones, gamma)
        elif mode == "gls_bc_aprp":
            eta, c = gls_bc_aprp_ols(target, v, phi, phi_last, dones, gamma)
        elif mode.startswith("shrunk_iv_"):
            alpha = float(mode.split("_")[-1]) / 100.0
            eta_g, c_g = gls_bc_aprp_ols(target, v, phi, phi_last, dones, gamma)
            eta_i, c_i = iv_bc_aprp(target, v, phi, phi_last, dones, gamma)
            eta = (1.0 - alpha) * eta_g + alpha * eta_i
            c = (1.0 - alpha) * c_g + alpha * c_i
        else:
            eta, c = bc_aprp_ols(target, v, phi, phi_last, dones, gamma)
        veff = v + eta * phi + c
        veff_last = v_last + eta * phi_last + c
        adv, delta = gae(true_r, veff, veff_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=eta)

    if mode in ("critic_feat_phi", "critic_skip_phi"):
        target = mc_returns(true_r, dones, v_last, gamma)
        adv, delta = gae(true_r, v, v_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=jnp.float32(0.0))

    raise ValueError(f"Unknown mode: {mode}")


def process_advantages_v2(cfg: V2TrainConfig, obs_tn: jnp.ndarray, adv_tn: jnp.ndarray, delta_tn: jnp.ndarray):
    """Process advantages [T, N] -> [T, N], supporting V1 modes and cross-trajectory NN-Diff."""
    if cfg.adv_norm_mode == "nn_diff":
        t_len, n_env = adv_tn.shape
        obs_flat = obs_tn.reshape((t_len * n_env, -1))
        adv_flat = adv_tn.reshape((t_len * n_env,))
        traj_ids = jnp.broadcast_to(jnp.arange(n_env)[None, :], (t_len, n_env)).reshape(-1)
        scaled_flat, _ = nn_diff_scale(obs_flat, adv_flat, traj_ids=traj_ids)
        return scaled_flat.reshape((t_len, n_env))
    return _v1_process_advantages(cfg, adv_tn, delta_tn)


def _thm4_traces(old_logits, new_logp_all, act, adv, tau_over_eps, use_kl):
    """Exact per-state Theorem-4 variance components at logit level.

    Z[s,a,b] = r_a (delta_ab - pi_b); W = D'(r_a) Z. Returns
      mean_s Tr Cov_{a~p}(W_a)   and   mean_i -2 * Ahat_i <Z_{a_i}, W_{a_i} - Wbar>.
    """
    p = jax.nn.softmax(old_logits)
    pi = jnp.exp(new_logp_all)
    r = pi / (p + 1e-12)
    K = p.shape[-1]
    eye = jnp.eye(K)
    Z = r[:, :, None] * (eye[None] - pi[:, None, :])
    dprime = tau_over_eps * (jnp.log(r + 1e-8) if use_kl else (r - 1.0))
    W = dprime[:, :, None] * Z
    Wbar = jnp.sum(p[:, :, None] * W, axis=1)
    cov = jnp.sum(p * jnp.sum(W ** 2, -1), -1) - jnp.sum(Wbar ** 2, -1)
    idx = jnp.arange(p.shape[0])
    Za, Wa = Z[idx, act], W[idx, act]
    cross = -2.0 * adv * jnp.sum(Za * (Wa - Wbar), -1)
    return jnp.mean(cov), jnp.mean(cross)


def make_train_fn_v2(cfg: V2TrainConfig):
    env = cfg.env
    K, T, N = env.num_actions, cfg.rollout_len, cfg.num_envs
    B = T * N
    assert B % cfg.num_minibatches == 0
    mb = B // cfg.num_minibatches
    eps = cfg.clip_eps
    params = EnvParams(cfg.shaping_coef, cfg.gamma)
    actor, critic = Actor(K), Critic()
    a_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.actor_lr, eps=1e-5))
    c_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.critic_lr, eps=1e-5))
    bias_w = jax.random.normal(jax.random.PRNGKey(12345), (env.obs_dim,)) / np.sqrt(env.obs_dim)

    def state_bias(obs):
        return cfg.state_bias_scale * jnp.tanh(obs @ bias_w * 3.0)

    def _critic_obs_feat(obs, phi):
        col = (cfg.shaping_coef * phi) if cfg.critic_phi_scale == "beta" else phi
        return jnp.concatenate([obs, col[..., None]], axis=-1)

    def _eval_critic_raw(cp, obs, phi):
        if cfg.mode == "critic_feat_phi":
            return critic.apply(cp, _critic_obs_feat(obs, phi))
        if cfg.mode == "critic_skip_phi":
            return critic.apply(cp["net"], obs) + cp["w"] * (cfg.shaping_coef * phi)
        return critic.apply(cp, obs)

    def _eval_critic(cp, obs, phi, sigma_ret=1.0):
        return _eval_critic_raw(cp, obs, phi) * sigma_ret

    def actor_loss(p, b):
        logp_all = jax.nn.log_softmax(actor.apply(p, b["obs"]))
        logp = jnp.take_along_axis(logp_all, b["act"][:, None], 1)[:, 0]
        ratio = jnp.exp(logp - b["logp"])
        old_logp_all = jax.nn.log_softmax(b["logits"])
        pi_old = jnp.exp(old_logp_all)
        all_ratios = jnp.exp(logp_all - old_logp_all)
        kl_on = _kl(old_logp_all, logp_all)
        chi2_div = jnp.sum(pi_old * (all_ratios - 1.0) ** 2, axis=-1)
        kl_no = _kl(logp_all, old_logp_all)
        bhat_div = discrete_bhattacharyya(old_logp_all, logp_all)
        adv_in = b["adv"] if cfg.scale_decoupled else (b["adv"] / b["tau"] if cfg.adaptive_tau else b["adv"])
        tau_in = jnp.ones_like(b["tau"]) if (cfg.adaptive_tau or cfg.scale_decoupled) else b["tau"]
        obj = policy_objective(
            cfg.loss_type, ratio, adv_in, eps, tau_in, b["kl_beta"], kl_on, chi2_div, kl_no,
            bhat_div=bhat_div, btrpo_beta=cfg.btrpo_beta, beta_tr=b["beta_tr"], hinge_coef=cfg.hinge_coef,
        )
        ent = -jnp.sum(jnp.exp(logp_all) * logp_all, -1)
        return -(obj.mean() + cfg.ent_coef * ent.mean())

    def critic_loss(cp, b):
        l2 = sum(jnp.sum(x ** 2) for x in jax.tree.leaves(cp))
        pred = _eval_critic_raw(cp, b["obs"], b["phi"])
        return jnp.mean((pred - b["tgt"]) ** 2) + cfg.critic_l2_reg * l2

    def run_epochs(key, p, opt, tx, loss_fn, data, epochs, check_kl: bool = False):
        def epoch(c, k):
            p, opt = c
            perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)

            def mbstep(c, idx):
                p, opt = c
                batch = jax.tree.map(lambda x: x[idx], data)
                g = jax.grad(loss_fn)(p, batch)
                up, opt_new = tx.update(g, opt, p)
                p_new = optax.apply_updates(p, up)
                if check_kl and cfg.target_kl > 0.0:
                    lp_new = jax.nn.log_softmax(actor.apply(p, batch["obs"]))
                    old_lp = jax.nn.log_softmax(batch["logits"])
                    kl_mb = jnp.mean(_kl(lp_new, old_lp))
                    stop = kl_mb > 1.5 * cfg.target_kl
                    p_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), p, p_new)
                    opt_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt, opt_new)
                    return (p_out, opt_out), None
                return (p_new, opt_new), None

            return jax.lax.scan(mbstep, (p, opt), perm)[0], None

        (p, opt), _ = jax.lax.scan(epoch, (p, opt), jax.random.split(key, epochs))
        return p, opt

    def train_single(key):
        key, ka, kc, kr = jax.random.split(key, 4)
        obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
        dummy_a = jnp.zeros((env.obs_dim,))
        ap = actor.init(ka, dummy_a)
        if cfg.mode == "critic_feat_phi":
            dummy_c = jnp.zeros((env.obs_dim + 1,))
            cp = critic.init(kc, dummy_c)
        elif cfg.mode == "critic_skip_phi":
            cp = {"net": critic.init(kc, dummy_a), "w": jnp.float32(cfg.critic_skip_w0)}
        else:
            cp = critic.init(kc, dummy_a)
        carry0 = (
            ap, cp, a_tx.init(ap), c_tx.init(cp), obs0, st0, key,
            jnp.float32(0.0), jnp.log(jnp.float32(cfg.tau)), jnp.int32(0),
            jnp.float32(1.0), jnp.float32(cfg.kl_beta),
            jnp.float32(0.0), jnp.bool_(False), jnp.float32(0.0),
        )

        def update(carry, _):
            ap, cp, aopt, copt, obs, st, key, last_ret, log_tau, u_idx, ret_var, kl_beta_curr, adv_ema, adv_inited, log_beta = carry
            key, kroll, ka_, kc_ = jax.random.split(key, 4)

            def rstep(c, k):
                obs, st = c
                logits = actor.apply(ap, obs)
                ks = jax.random.split(k, N + 1)
                act = jax.random.categorical(ks[0], logits)
                logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
                nobs, nst, r, done, info = jax.vmap(
                    lambda k_, s_, a_: auto_step(env, k_, s_, a_, params)
                )(ks[1:], st, act)
                out = dict(
                    obs=obs,
                    act=act,
                    logp=logp,
                    logits=logits,
                    shaped=r,
                    true=info["true_reward"],
                    done=done,
                    phi=info["potential_s"],
                    ep_ret=info["episode_return"],
                    ep_done=info["episode_done"],
                )
                return (nobs, nst), out

            (obs, st), ro = jax.lax.scan(rstep, (obs, st), jax.random.split(kroll, T))

            phi_last = jax.vmap(env.potential)(st)
            sigma_ret = jnp.where(
                cfg.return_rms_critic,
                jnp.where(u_idx == 0, jnp.float32(0.0), jnp.sqrt(ret_var + 1e-8)),
                jnp.float32(1.0),
            )
            v = _eval_critic(cp, ro["obs"], ro["phi"], sigma_ret)
            v_last = _eval_critic(cp, obs, phi_last, sigma_ret)

            true_r = ro["true"] * cfg.reward_scale + cfg.reward_offset
            shaped_r = ro["shaped"] * cfg.reward_scale + cfg.reward_offset

            res = compute_advantages_v2(
                cfg.mode,
                true_r,
                shaped_r,
                v,
                v_last,
                ro["phi"],
                phi_last,
                ro["done"],
                cfg.gamma,
                cfg.lam,
                shaping_coef=cfg.shaping_coef * cfg.reward_scale,
                eb_prior_var=cfg.eb_prior_var,
            )
            raw_adv = res["adv"] + state_bias(ro["obs"]) if cfg.state_bias_before_norm else res["adv"]
            raw_adv = raw_adv + cfg.const_adv_shift
            adv = process_advantages_v2(cfg, ro["obs"], raw_adv, res["delta"])
            if not cfg.state_bias_before_norm:
                adv = adv + state_bias(ro["obs"])

            flat = lambda x: x.reshape((B,) + x.shape[2:])
            obs_flat = flat(ro["obs"])
            raw_adv_flat = flat(raw_adv)
            traj_ids = jnp.broadcast_to(jnp.arange(N)[None, :], (T, N)).reshape(-1)
            _, tau_nn_raw = nn_diff_scale(obs_flat, raw_adv_flat, traj_ids=traj_ids)
            raw_adv_var_v = jnp.var(raw_adv_flat)
            state_offset_ratio_v = jnp.sqrt(jnp.maximum(raw_adv_var_v - tau_nn_raw ** 2, 0.0)) / (tau_nn_raw + 1e-8)

            tgt = flat(res["critic_target"])
            batch_ret_sq = jnp.mean(tgt ** 2)
            ret_var_new = jnp.where(u_idx == 0, batch_ret_sq, 0.99 * ret_var + 0.01 * batch_ret_sq)
            sigma_ret_train = jnp.where(cfg.return_rms_critic, jnp.sqrt(ret_var_new + 1e-8), jnp.float32(1.0))

            if cfg.scale_decoupled:
                if cfg.use_batch_std_scale:
                    adv_ema_n = adv_ema
                    adv_inited_n = adv_inited
                    sigma_scale = jnp.std(raw_adv_flat) + 1e-8
                else:
                    trigger = (~adv_inited) & (tau_nn_raw > 1e-4 * sigma_ret_train)
                    adv_ema_n = jnp.where(trigger, tau_nn_raw, jnp.where(adv_inited, 0.95 * adv_ema + 0.05 * tau_nn_raw, adv_ema))
                    adv_inited_n = adv_inited | trigger
                    sigma_scale = jnp.maximum(jnp.maximum(adv_ema_n, 0.05 * sigma_ret_train), 1e-8)
                adv_actor = flat(adv) / sigma_scale
                beta_tr_curr = jnp.exp(log_beta) if cfg.adapt_beta else jnp.float32(1.0)
                log_tau_curr = log_beta if cfg.adapt_beta else jnp.float32(0.0)
            else:
                adv_ema_n = adv_ema
                adv_inited_n = adv_inited
                adv_actor = flat(adv)
                beta_tr_curr = jnp.float32(1.0)
                if cfg.adaptive_tau and cfg.adaptive_tau_warmstart:
                    tau0_val = jnp.maximum(tau_nn_raw, 1e-6)
                    log_tau_curr = jnp.where(u_idx == 0, jnp.log(cfg.tau * tau0_val), log_tau)
                else:
                    log_tau_curr = log_tau

            data = dict(
                obs=obs_flat,
                act=flat(ro["act"]),
                logp=flat(ro["logp"]),
                logits=flat(ro["logits"]),
                adv=adv_actor,
                tau=jnp.full((B,), jnp.exp(log_tau_curr)),
                kl_beta=jnp.full((B,), kl_beta_curr),
                beta_tr=jnp.full((B,), beta_tr_curr),
            )
            ap, aopt = run_epochs(ka_, ap, aopt, a_tx, actor_loss, data, cfg.actor_epochs, check_kl=True)
            cdata = dict(obs=data["obs"], phi=flat(ro["phi"]), tgt=tgt / sigma_ret_train)
            cp, copt = run_epochs(kc_, cp, copt, c_tx, critic_loss, cdata, cfg.critic_epochs, check_kl=False)

            logp_all = jax.nn.log_softmax(actor.apply(ap, data["obs"]))
            logp = jnp.take_along_axis(logp_all, data["act"][:, None], 1)[:, 0]
            ratio = jnp.exp(logp - data["logp"])
            old_lp = jax.nn.log_softmax(data["logits"])
            ep_sum = jnp.sum(jnp.where(ro["ep_done"], ro["ep_ret"], 0.0))
            ep_cnt = jnp.sum(ro["ep_done"])
            mret = jnp.where(ep_cnt > 0, ep_sum / jnp.maximum(ep_cnt, 1), last_ret)
            eta_val = cp["w"] * cfg.shaping_coef if cfg.mode == "critic_skip_phi" else res["eta"]
            exact_kl_v = jnp.mean(_kl(logp_all, old_lp))
            chi2_v = jnp.mean(jnp.sum(jnp.exp(old_lp) * (jnp.exp(logp_all - old_lp) - 1.0) ** 2, -1))
            db_v = jnp.mean(discrete_bhattacharyya(old_lp, logp_all))
            if cfg.scale_decoupled:
                if cfg.adapt_beta:
                    div_val = 4.0 * db_v
                    step = jnp.clip(cfg.dual_lr * jnp.log(jnp.maximum(1e-3, div_val / cfg.target_div)), -0.5, 0.5)
                    log_beta_n = jnp.where(
                        div_val > 1e-6,
                        jnp.clip(log_beta + step, jnp.log(0.05), jnp.log(50.0)),
                        log_beta,
                    )
                else:
                    log_beta_n = log_beta
                log_tau_n = log_beta_n
            elif cfg.adaptive_tau:
                if cfg.loss_type == "bipo_chi2_rb":
                    div_val = 0.5 * chi2_v
                elif cfg.loss_type == "equipo":
                    div_val = 4.0 * db_v
                else:
                    div_val = exact_kl_v
                log_tau_n = jnp.clip(log_tau_curr + cfg.dual_lr * (div_val / cfg.target_div - 1.0), -10.0, 10.0)
                log_beta_n = log_beta
            else:
                log_tau_n = log_tau_curr
                log_beta_n = log_beta
            if cfg.loss_type == "kl_ppo_adaptive":
                kl_beta_n = jnp.where(
                    exact_kl_v > 1.5 * cfg.target_div,
                    kl_beta_curr * 2.0,
                    jnp.where(exact_kl_v < cfg.target_div / 1.5, kl_beta_curr * 0.5, kl_beta_curr),
                )
                kl_beta_n = jnp.clip(kl_beta_n, 1e-4, 1e4)
            else:
                kl_beta_n = kl_beta_curr

            sl = (jnp.arange(64) * (B // 64)) if B >= 64 else jnp.arange(B)
            cov_tr, cross_tr = _thm4_traces(data["logits"][sl], logp_all[sl], data["act"][sl],
                                            (data["adv"][sl] / jnp.exp(log_tau_curr)) if cfg.adaptive_tau else data["adv"][sl],
                                            (1.0 / eps) if cfg.adaptive_tau else (jnp.exp(log_tau_curr) / eps),
                                            cfg.loss_type == "bipo_kl_rb")
            m = dict(
                mean_tau=jnp.exp(log_tau_curr),
                mean_cov_w_trace=cov_tr,
                mean_cross_trace=cross_tr,
                raw_adv_var=jnp.var(res["adv"]),
                state_offset_ratio=state_offset_ratio_v,
                mean_true_episode_return=mret,
                exact_kl=jnp.mean(_kl(logp_all, old_lp)),
                frac_ratio_gt_upper=jnp.mean(ratio > 1 + eps),
                frac_ratio_lt_lower=jnp.mean(ratio < 1 - eps),
                frac_ratio_clipped=jnp.mean((ratio > 1 + eps) | (ratio < 1 - eps)),
                max_ratio=ratio.max(),
                min_ratio=ratio.min(),
                policy_entropy=jnp.mean(-jnp.sum(jnp.exp(logp_all) * logp_all, -1)),
                critic_mse=jnp.mean((_eval_critic(cp, data["obs"], cdata["phi"], sigma_ret_train) - tgt) ** 2),
                aprp_eta=eta_val,
            )
            return (ap, cp, aopt, copt, obs, st, key, mret, log_tau_n, u_idx + 1, ret_var_new, kl_beta_n, adv_ema_n, adv_inited_n, log_beta_n), m

        _, metrics = jax.lax.scan(update, carry0, None, length=cfg.num_updates)
        return metrics

    return train_single


@functools.lru_cache(maxsize=64)
def _compiled_v2(config: V2TrainConfig):
    return jax.jit(jax.vmap(make_train_fn_v2(config)))


def train_multi_seed_v2(config: V2TrainConfig, seeds):
    """Returns dict of metric arrays with shape [num_seeds, num_updates]."""
    fn = _compiled_v2(config)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32))
    return fn(keys)
