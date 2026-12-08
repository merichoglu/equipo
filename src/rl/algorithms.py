"""Unified vectorized on-policy trainer: jit + vmap(seeds) + scan(updates)."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .aprp import compute_advantages
from .envs import EnvParams, auto_step
from .networks import Actor, Critic

LOSSES = (
    "ppo_clip",
    "spo",
    "bipo_chi2",
    "bipo_kl",
    "bipo_chi2_rb",
    "bipo_kl_rb",
    "kl_ppo",
    "kl_ppo_adaptive",
    "a2c",
    "bppo",
    "btrpo",
    "equipo",
)


@dataclass(frozen=True)
class TrainConfig:
    env: Any = None
    loss_type: str = "ppo_clip"
    mode: str = "standard_pbrs"          # "standard_pbrs" | "aprp" | "eb_aprp"
    shaping_coef: float = 0.0            # beta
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
    adv_norm_mode: str = "batch_norm"    # "batch_norm" | "td_scale" | "none"
    center_adv: bool = True              # used by td_scale
    scale_mode: str = "td"               # "td" | "batch_std" | "none" (used by td_scale)
    state_bias_scale: float = 0.0        # synthetic state-only offset injected into A_hat


def policy_objective(loss_type, ratio, adv, eps, tau=1.0, kl_beta=1.0, kl_old_new=None,
                     chi2_div=None, kl_new_old=None, bhat_div=None, btrpo_beta=-1.0,
                     beta_tr=1.0, hinge_coef=0.0):
    """Per-sample objective to MAXIMISE (loss = -mean)."""
    if loss_type == "ppo_clip":
        return jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv)
    if loss_type == "spo":
        return ratio * adv - jnp.abs(adv) / (2 * eps) * (ratio - 1) ** 2
    if loss_type == "bipo_chi2":
        return ratio * adv - tau / (2 * eps) * (ratio - 1) ** 2
    if loss_type == "bipo_kl":
        return ratio * adv - tau / eps * (ratio * jnp.log(ratio + 1e-8) - ratio + 1)
    if loss_type == "bipo_chi2_rb":  # Rao-Blackwellized: exact chi2(pi_theta || pi_old) at the state
        return ratio * adv - tau / (2 * eps) * chi2_div
    if loss_type == "bipo_kl_rb":    # Rao-Blackwellized: exact KL(pi_theta || pi_old) at the state
        return ratio * adv - tau / eps * kl_new_old
    if loss_type in ("kl_ppo", "kl_ppo_adaptive"):
        return ratio * adv - kl_beta * kl_old_new
    if loss_type == "a2c":
        return ratio * adv
    if loss_type == "bppo":
        sr = jnp.sqrt(jnp.maximum(ratio, 0.0))
        return jnp.minimum(ratio * adv, (jnp.clip(sr, 1.0 - eps / 2.0, 1.0 + eps / 2.0) ** 2) * adv)
    if loss_type == "btrpo":
        h2 = -jnp.expm1(-bhat_div)
        coef = (4.0 / eps) if btrpo_beta <= 0.0 else btrpo_beta
        return ratio * adv - coef * h2
    if loss_type == "equipo":
        return ratio * adv - (4.0 * tau / eps) * bhat_div
    if loss_type == "equipo_v2":
        hinge = jnp.maximum(jnp.abs(ratio - 1.0) - eps, 0.0) ** 2
        return ratio * adv - beta_tr * (4.0 / eps) * bhat_div - (hinge_coef / eps) * hinge
    raise ValueError(loss_type)


def process_advantages(cfg, adv, delta):
    if cfg.adv_norm_mode == "batch_norm":
        return (adv - adv.mean()) / (adv.std() + 1e-8)
    if cfg.adv_norm_mode == "none":
        return (adv - adv.mean()) if cfg.center_adv else adv
    if cfg.adv_norm_mode == "td_scale":
        a = adv - adv.mean() if cfg.center_adv else adv
        if cfg.scale_mode == "td":
            gl = cfg.gamma * cfg.lam
            s = jnp.sqrt(delta.var() / (1 - gl ** 2) + 1e-8)
        elif cfg.scale_mode == "batch_std":
            s = adv.std() + 1e-8
        else:
            s = 1.0
        return a / s
    raise ValueError(cfg.adv_norm_mode)


def _kl(logp_p, logp_q):  # KL(p||q) from log-probs, last axis
    return jnp.sum(jnp.exp(logp_p) * (logp_p - logp_q), -1)


def make_train_fn(cfg: TrainConfig):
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
        bhat_div = jnp.maximum(-jax.scipy.special.logsumexp(0.5 * old_logp_all + 0.5 * logp_all, axis=-1), 0.0)
        obj = policy_objective(cfg.loss_type, ratio, b["adv"], eps, cfg.tau, cfg.kl_beta, kl_on, chi2_div, kl_no, bhat_div=bhat_div)
        ent = -jnp.sum(jnp.exp(logp_all) * logp_all, -1)
        return -(obj.mean() + cfg.ent_coef * ent.mean())

    def critic_loss(p, obs, tgt):
        l2 = sum(jnp.sum(x ** 2) for x in jax.tree.leaves(p))
        return jnp.mean((critic.apply(p, obs) - tgt) ** 2) + cfg.critic_l2_reg * l2

    def run_epochs(key, p, opt, tx, loss_fn, data, epochs):
        def epoch(c, k):
            p, opt = c
            perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)
            def mbstep(c, idx):
                p, opt = c
                batch = jax.tree.map(lambda x: x[idx], data)
                g = jax.grad(loss_fn)(p, batch)
                up, opt = tx.update(g, opt, p)
                return (optax.apply_updates(p, up), opt), None
            return jax.lax.scan(mbstep, (p, opt), perm)[0], None
        (p, opt), _ = jax.lax.scan(epoch, (p, opt), jax.random.split(key, epochs))
        return p, opt

    def train_single(key):
        key, ka, kc, kr = jax.random.split(key, 4)
        obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
        dummy = jnp.zeros((env.obs_dim,))
        ap, cp = actor.init(ka, dummy), critic.init(kc, dummy)
        carry0 = (ap, cp, a_tx.init(ap), c_tx.init(cp), obs0, st0, key, jnp.float32(0.0))

        def update(carry, _):
            ap, cp, aopt, copt, obs, st, key, last_ret = carry
            key, kroll, ka_, kc_ = jax.random.split(key, 4)

            def rstep(c, k):
                obs, st = c
                logits = actor.apply(ap, obs)
                ks = jax.random.split(k, N + 1)
                act = jax.random.categorical(ks[0], logits)
                logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
                nobs, nst, r, done, info = jax.vmap(lambda k_, s_, a_: auto_step(env, k_, s_, a_, params))(ks[1:], st, act)
                out = dict(obs=obs, act=act, logp=logp, logits=logits, shaped=r, true=info["true_reward"],
                           done=done, phi=info["potential_s"], ep_ret=info["episode_return"],
                           ep_done=info["episode_done"])
                return (nobs, nst), out
            (obs, st), ro = jax.lax.scan(rstep, (obs, st), jax.random.split(kroll, T))

            v = critic.apply(cp, ro["obs"])
            v_last = critic.apply(cp, obs)
            phi_last = jax.vmap(env.potential)(st)
            res = compute_advantages(cfg.mode, ro["true"], ro["shaped"], v, v_last, ro["phi"], phi_last,
                                     ro["done"], cfg.gamma, cfg.lam,
                                     shaping_coef=cfg.shaping_coef, eb_prior_var=cfg.eb_prior_var)
            adv = process_advantages(cfg, res["adv"], res["delta"])
            adv = adv + state_bias(ro["obs"])

            flat = lambda x: x.reshape((B,) + x.shape[2:])
            data = dict(obs=flat(ro["obs"]), act=flat(ro["act"]), logp=flat(ro["logp"]),
                        logits=flat(ro["logits"]), adv=flat(adv))
            ap, aopt = run_epochs(ka_, ap, aopt, a_tx, actor_loss, data, cfg.actor_epochs)
            tgt = flat(res["critic_target"])
            cdata = dict(obs=data["obs"], tgt=tgt)
            cp, copt = run_epochs(kc_, cp, copt, c_tx, lambda p, b: critic_loss(p, b["obs"], b["tgt"]),
                                  cdata, cfg.critic_epochs)

            # metrics
            logp_all = jax.nn.log_softmax(actor.apply(ap, data["obs"]))
            logp = jnp.take_along_axis(logp_all, data["act"][:, None], 1)[:, 0]
            ratio = jnp.exp(logp - data["logp"])
            old_lp = jax.nn.log_softmax(data["logits"])
            ep_sum = jnp.sum(jnp.where(ro["ep_done"], ro["ep_ret"], 0.0))
            ep_cnt = jnp.sum(ro["ep_done"])
            mret = jnp.where(ep_cnt > 0, ep_sum / jnp.maximum(ep_cnt, 1), last_ret)
            m = dict(mean_true_episode_return=mret,
                     exact_kl=jnp.mean(_kl(logp_all, old_lp)),
                     frac_ratio_gt_upper=jnp.mean(ratio > 1 + eps),
                     frac_ratio_lt_lower=jnp.mean(ratio < 1 - eps),
                     max_ratio=ratio.max(), min_ratio=ratio.min(),
                     policy_entropy=jnp.mean(-jnp.sum(jnp.exp(logp_all) * logp_all, -1)),
                     critic_mse=jnp.mean((critic.apply(cp, data["obs"]) - tgt) ** 2),
                     aprp_eta=res["eta"])
            return (ap, cp, aopt, copt, obs, st, key, mret), m

        _, metrics = jax.lax.scan(update, carry0, None, length=cfg.num_updates)
        return metrics

    return train_single


@functools.lru_cache(maxsize=64)
def _compiled(config: TrainConfig):
    return jax.jit(jax.vmap(make_train_fn(config)))


def train_multi_seed(config: TrainConfig, seeds):
    """Returns dict of metric arrays with shape [num_seeds, num_updates]."""
    fn = _compiled(config)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32))
    return fn(keys)
