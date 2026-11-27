"""Clean Deep RL benchmarks: Real Atari 2600 ALE (Shared MLP / Nature-CNN) and Pure-JAX 2D Pixel ConvNet environments.

All runs use standard unperturbed Deep RL (state_bias_scale = 0.0) with Shared-Torso Actor-Critic
networks, where representation sharing organically induces state-dependent value residuals.
"""
from __future__ import annotations

import functools
import time
from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .algorithms import _kl, policy_objective
from .aprp import gae, mc_returns
from .envs import Env, EnvParams, auto_step


# ---------------------------------------------------------------------------
# 1. Shared-Torso Actor-Critic Networks
# ---------------------------------------------------------------------------

def _dense(n: int, scale: float):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale), bias_init=nn.initializers.zeros)


def _conv(features: int, kernel_size, strides=(1, 1), padding="SAME"):
    return nn.Conv(
        features=features,
        kernel_size=kernel_size,
        strides=strides,
        padding=padding,
        kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)),
        bias_init=nn.initializers.zeros,
    )


class SharedMLPActorCritic(nn.Module):
    """CleanRL-style Shared 256x256 Orthogonal-Init ReLU MLP Actor-Critic."""
    num_actions: int
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        h = jax.nn.relu(_dense(self.hidden, np.sqrt(2.0))(x))
        h = jax.nn.relu(_dense(self.hidden, np.sqrt(2.0))(h))
        logits = _dense(self.num_actions, 0.01)(h)
        value = _dense(1, 1.0)(h).squeeze(-1)
        return logits, value


class SharedNatureCNNActorCritic(nn.Module):
    """3-Layer Nature-CNN + 256 Dense Shared Actor-Critic for pixel Atari (84x84x4 or 42x42x4)."""
    num_actions: int
    hidden: int = 256
    small_input: bool = False

    @nn.compact
    def __call__(self, x):
        if self.small_input:
            # 42x42x4 input
            h = jax.nn.relu(_conv(32, (4, 4), strides=(2, 2), padding="VALID")(x))
            h = jax.nn.relu(_conv(64, (4, 4), strides=(2, 2), padding="VALID")(h))
            h = jax.nn.relu(_conv(64, (3, 3), strides=(1, 1), padding="VALID")(h))
        else:
            # 84x84x4 Nature-CNN
            h = jax.nn.relu(_conv(32, (8, 8), strides=(4, 4), padding="VALID")(x))
            h = jax.nn.relu(_conv(64, (4, 4), strides=(2, 2), padding="VALID")(h))
            h = jax.nn.relu(_conv(64, (3, 3), strides=(1, 1), padding="VALID")(h))
        h = h.reshape((h.shape[0], -1))
        h = jax.nn.relu(_dense(self.hidden, np.sqrt(2.0))(h))
        logits = _dense(self.num_actions, 0.01)(h)
        value = _dense(1, 1.0)(h).squeeze(-1)
        return logits, value


class SharedConvActorCritic(nn.Module):
    """Shared 2D ConvNet torso for 10x10xC MinAtar-style pixel environments.

    Conv2D(16, 3x3, relu) -> Conv2D(32, 3x3, relu) -> Flatten -> Dense(128, relu) -> Actor & Critic heads.
    When `critic_feat_phi=True`, appends `phi` after Conv flatten for the Critic branch.
    """
    num_actions: int
    hidden: int = 128
    critic_feat_phi: bool = False

    @nn.compact
    def __call__(self, x, phi=None):
        h = jax.nn.relu(_conv(16, (3, 3), strides=(1, 1), padding="SAME")(x))
        h = jax.nn.relu(_conv(32, (3, 3), strides=(1, 1), padding="SAME")(h))
        flat = h.reshape((h.shape[0], -1))
        actor_h = jax.nn.relu(_dense(self.hidden, np.sqrt(2.0))(flat))
        logits = _dense(self.num_actions, 0.01)(actor_h)
        if self.critic_feat_phi:
            phi_col = jnp.zeros((flat.shape[0], 1), dtype=flat.dtype) if phi is None else phi[:, None]
            c_in = jnp.concatenate([flat, phi_col], axis=-1)
            critic_h = jax.nn.relu(_dense(self.hidden, np.sqrt(2.0))(c_in))
            value = _dense(1, 1.0)(critic_h).squeeze(-1)
        else:
            value = _dense(1, 1.0)(actor_h).squeeze(-1)
        return logits, value


# ---------------------------------------------------------------------------
# 2. Advantage Scaling (NN-Diff) & Boundary-Corrected APRP (BC-APRP)
# ---------------------------------------------------------------------------

def compute_nn_diff_scale(obs_flat: jnp.ndarray, adv_flat: jnp.ndarray) -> jnp.ndarray:
    """State-paired nearest-neighbor difference scale tau_NN (Review Gap 2.1)."""
    B = obs_flat.shape[0]
    obs_2d = obs_flat.reshape((B, -1)).astype(jnp.float32)
    mean = jnp.mean(obs_2d, axis=0, keepdims=True)
    std = jnp.std(obs_2d, axis=0, keepdims=True) + 1e-6
    z = (obs_2d - mean) / std
    sq = jnp.sum(z ** 2, axis=-1)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (z @ z.T) + jnp.eye(B, dtype=jnp.float32) * 1e12
    nn_idx = jnp.argmin(dist2, axis=1)
    tau_nn = jnp.sqrt(0.5 * jnp.mean((adv_flat - adv_flat[nn_idx]) ** 2) + 1e-8)
    return tau_nn


def process_advantages_v2(adv_norm_mode: str, adv: jnp.ndarray, delta: jnp.ndarray,
                          obs: jnp.ndarray, gamma: float = 0.99, lam: float = 0.95):
    """Normalize/scale advantages. Returns (adv_scaled, tau_nn)."""
    adv_flat = adv.reshape(-1)
    tau_nn = compute_nn_diff_scale(obs.reshape((adv_flat.shape[0], -1)), adv_flat)
    if adv_norm_mode == "batch_norm":
        scaled = (adv_flat - jnp.mean(adv_flat)) / (jnp.std(adv_flat) + 1e-8)
        return scaled.reshape(adv.shape), tau_nn
    if adv_norm_mode == "nn_diff":
        scaled = (adv_flat - jnp.mean(adv_flat)) / tau_nn
        return scaled.reshape(adv.shape), tau_nn
    if adv_norm_mode == "td_scale":
        gl = gamma * lam
        s = jnp.sqrt(jnp.var(delta) / (1.0 - gl ** 2) + 1e-8)
        scaled = (adv_flat - jnp.mean(adv_flat)) / s
        return scaled.reshape(adv.shape), tau_nn
    if adv_norm_mode == "none":
        return adv, tau_nn
    raise ValueError(f"Unknown adv_norm_mode: {adv_norm_mode}")


def bc_aprp_advantages(true_r, v, v_last, phi, phi_last, dones, gamma: float, lam: float, ridge: float = 1e-6):
    """Boundary-Corrected APRP (Review Gap 2.3)."""
    d = dones.astype(jnp.float32)
    N = v_last.shape[0]

    def _surv(s_next, d_t):
        s_t = gamma * (1.0 - d_t) * s_next
        return s_t, s_t

    _, tau_boot = jax.lax.scan(_surv, jnp.ones((N,), dtype=jnp.float32), d, reverse=True)
    target = mc_returns(true_r, dones, v_last, gamma)
    y = (target - v).reshape(-1)
    x0 = (1.0 - tau_boot).reshape(-1)
    x1 = (phi - tau_boot * phi_last[None, :]).reshape(-1)

    a00 = jnp.mean(x0 ** 2) + 1e-8
    a01 = jnp.mean(x0 * x1)
    a11 = jnp.mean(x1 ** 2) + ridge
    b0 = jnp.mean(x0 * y)
    b1 = jnp.mean(x1 * y)
    det = a00 * a11 - a01 ** 2
    c = (a11 * b0 - a01 * b1) / det
    eta = (a00 * b1 - a01 * b0) / det

    veff = v + eta * phi + c
    veff_last = v_last + eta * phi_last + c
    adv, delta = gae(true_r, veff, veff_last, dones, gamma, lam)
    return dict(adv=adv, delta=delta, critic_target=target, eta=eta)


# ---------------------------------------------------------------------------
# 3. Pure-JAX 2D Pixel Arcade Environments (10x10x4)
# ---------------------------------------------------------------------------

class BreakoutPixelJAX(Env):
    """Pure-JAX MinAtar-style 10x10x4 Breakout environment.

    Channels: [0: paddle, 1: ball, 2: ball_trail, 3: bricks].
    Actions: 0=noop, 1=left, 2=right (extra actions up to num_actions map to noop).
    Deceptive potential Phi(s) rewards hugging the corners rather than tracking the ball.
    """
    obs_shape = (10, 10, 4)
    obs_dim = 400

    def __init__(self, num_actions: int = 3, horizon: int = 300):
        self.num_actions = num_actions
        self.horizon = horizon

    def _obs(self, st):
        grid = jnp.zeros((10, 10, 4), dtype=jnp.float32)
        px = st["paddle_x"]
        grid = grid.at[9, px, 0].set(1.0)
        grid = grid.at[9, jnp.minimum(px + 1, 9), 0].set(1.0)
        grid = grid.at[st["by"], st["bx"], 1].set(1.0)
        grid = grid.at[st["prev_by"], st["prev_bx"], 2].set(1.0)
        grid = grid.at[:, :, 3].set(st["bricks"])
        return grid

    def _reset_inner(self, key):
        k1, k2 = jax.random.split(key)
        px = jax.random.randint(k1, (), 3, 6)
        bx = jax.random.randint(k2, (), 2, 8)
        vx = jnp.where(bx < 5, jnp.int32(1), jnp.int32(-1))
        bricks = jnp.zeros((10, 10), dtype=jnp.float32).at[1:4, :].set(1.0)
        return dict(
            paddle_x=px,
            bx=bx,
            by=jnp.int32(5),
            prev_bx=bx,
            prev_by=jnp.int32(4),
            vx=vx,
            vy=jnp.int32(1),
            bricks=bricks,
        )

    def _phi(self, st):
        # Deceptive corner-hugging potential: +1 at edges, 0 at center
        return ((st["paddle_x"].astype(jnp.float32) - 4.0) ** 2) / 16.0

    def _dynamics(self, key, st, action):
        del key
        move = jnp.where(action == 1, -1, jnp.where(action == 2, 1, 0))
        px = jnp.clip(st["paddle_x"] + move, 0, 8)

        prev_bx, prev_by = st["bx"], st["by"]
        nx = st["bx"] + st["vx"]
        ny = st["by"] + st["vy"]
        vx, vy = st["vx"], st["vy"]

        # Wall bounce (x)
        vx = jnp.where(nx < 0, jnp.int32(1), jnp.where(nx > 9, jnp.int32(-1), vx))
        nx = jnp.clip(nx, 0, 9)

        # Ceiling bounce (y < 0)
        vy = jnp.where(ny < 0, jnp.int32(1), vy)
        ny = jnp.maximum(ny, 0)

        # Brick collision
        bricks = st["bricks"]
        in_bricks = (ny >= 0) & (ny < 9)
        hit_brick = in_bricks & (bricks[ny, nx] > 0.5)
        bricks = jnp.where(hit_brick, bricks.at[ny, nx].set(0.0), bricks)
        vy = jnp.where(hit_brick, -vy, vy)
        r = hit_brick.astype(jnp.float32)

        # Respawn bricks if cleared
        bricks = jnp.where(jnp.sum(bricks) < 0.5, jnp.zeros((10, 10), dtype=jnp.float32).at[1:4, :].set(1.0), bricks)

        # Paddle collision at row 9
        hit_paddle = (ny == 9) & (vy > 0) & ((nx == px) | (nx == px + 1))
        vy = jnp.where(hit_paddle, jnp.int32(-1), vy)
        vx = jnp.where(hit_paddle & (nx == px), jnp.int32(-1), jnp.where(hit_paddle & (nx == px + 1), jnp.int32(1), vx))

        missed = (ny == 9) & (vy > 0) & (~hit_paddle)
        nst = dict(
            paddle_x=px, bx=nx, by=ny, prev_bx=prev_bx, prev_by=prev_by,
            vx=vx, vy=vy, bricks=bricks,
        )
        return nst, r, missed


class AsterixPixelJAX(Env):
    """Pure-JAX MinAtar-style 10x10x4 Asterix environment.

    Channels: [0: player, 1: enemies, 2: enemy_trail, 3: gold].
    Actions: 0=noop, 1=up, 2=down, 3=left, 4=right (extra actions map to noop).
    Deceptive potential Phi(s) rewards staying in the bottom row (row 9) away from gold lanes.
    """
    obs_shape = (10, 10, 4)
    obs_dim = 400

    def __init__(self, num_actions: int = 5, horizon: int = 300):
        self.num_actions = num_actions
        self.horizon = horizon
        self.enemy_rows = jnp.array([1, 3, 5, 7], dtype=jnp.int32)
        self.gold_rows = jnp.array([2, 4, 6, 8], dtype=jnp.int32)

    def _obs(self, st):
        grid = jnp.zeros((10, 10, 4), dtype=jnp.float32)
        grid = grid.at[st["py"], st["px"], 0].set(1.0)
        grid = grid.at[self.enemy_rows, st["ex"], 1].set(1.0)
        grid = grid.at[self.enemy_rows, st["prev_ex"], 2].set(1.0)
        grid = grid.at[self.gold_rows, st["gx"], 3].set(1.0)
        return grid

    def _reset_inner(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        ex = jax.random.randint(k1, (4,), 0, 10)
        gx = jax.random.randint(k2, (4,), 0, 10)
        ev = jnp.array([1, -1, 1, -1], dtype=jnp.int32)
        px = jax.random.randint(k3, (), 3, 7)
        return dict(
            px=px, py=jnp.int32(4),
            ex=ex, prev_ex=ex, ev=ev,
            gx=gx, step_cnt=jnp.int32(0),
        )

    def _phi(self, st):
        # Deceptive bottom-row potential: encourages hiding at row 9 where no gold spawns
        return st["py"].astype(jnp.float32) / 9.0

    def _dynamics(self, key, st, action):
        dy = jnp.where(action == 1, -1, jnp.where(action == 2, 1, 0))
        dx = jnp.where(action == 3, -1, jnp.where(action == 4, 1, 0))
        px = jnp.clip(st["px"] + dx, 0, 9)
        py = jnp.clip(st["py"] + dy, 0, 9)

        # Move enemies every 2 steps so player can dodge
        move_e = (st["step_cnt"] % 2) == 0
        prev_ex = st["ex"]
        ex = jnp.where(move_e, (st["ex"] + st["ev"]) % 10, st["ex"])

        # Check enemy collision (either into enemy or enemy into player)
        hit_enemy = jnp.any((py == self.enemy_rows) & ((px == ex) | (px == prev_ex)))

        # Check gold collection
        gold_mask = (py == self.gold_rows) & (px == st["gx"])
        r = jnp.sum(gold_mask).astype(jnp.float32)
        new_gx = jax.random.randint(key, (4,), 0, 10)
        gx = jnp.where(gold_mask, new_gx, st["gx"])

        nst = dict(px=px, py=py, ex=ex, prev_ex=prev_ex, ev=st["ev"], gx=gx, step_cnt=st["step_cnt"] + 1)
        return nst, r, hit_enemy


# ---------------------------------------------------------------------------
# 4. Pure-JAX Shared-Torso ConvNet Trainer (Part B)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConvTrainConfig:
    env: Any = None
    loss_type: str = "ppo_clip"
    mode: str = "standard_pbrs"          # "standard_pbrs" | "bc_aprp" | "critic_feat_phi"
    shaping_coef: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    num_envs: int = 32
    rollout_len: int = 32
    num_updates: int = 391               # 32*32*391 = 400,384 steps
    lr: float = 3e-4
    actor_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    tau: float = 1.0
    kl_beta: float = 1.0
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.0
    adaptive_tau: bool = False
    target_div: float = 0.015
    dual_lr: float = 0.5
    adv_norm_mode: str = "batch_norm"    # "batch_norm" | "nn_diff" | "none"


def make_convnet_train_fn(cfg: ConvTrainConfig):
    env = cfg.env
    K, T, N = env.num_actions, cfg.rollout_len, cfg.num_envs
    B = T * N
    assert B % cfg.num_minibatches == 0
    mb = B // cfg.num_minibatches
    eps = cfg.clip_eps
    params = EnvParams(cfg.shaping_coef, cfg.gamma)
    use_feat_phi = (cfg.mode == "critic_feat_phi")
    net = SharedConvActorCritic(num_actions=K, hidden=128, critic_feat_phi=use_feat_phi)
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))

    def joint_loss(p, b):
        phi_in = cfg.shaping_coef * b["phi"] if use_feat_phi else None
        logits, val = net.apply(p, b["obs"], phi=phi_in)
        logp_all = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(logp_all, b["act"][:, None], 1)[:, 0]
        ratio = jnp.exp(logp - b["logp"])
        old_logp_all = jax.nn.log_softmax(b["logits"])
        pi_old = jnp.exp(old_logp_all)
        all_ratios = jnp.exp(logp_all - old_logp_all)
        kl_on = _kl(old_logp_all, logp_all)
        chi2_div = jnp.sum(pi_old * (all_ratios - 1.0) ** 2, axis=-1)
        kl_no = _kl(logp_all, old_logp_all)
        obj = policy_objective(cfg.loss_type, ratio, b["adv"], eps, cfg.tau, cfg.kl_beta, kl_on, chi2_div, kl_no)
        ent = -jnp.sum(jnp.exp(logp_all) * logp_all, -1)
        vf_loss = 0.5 * jnp.mean((val - b["tgt"]) ** 2)
        return -obj.mean() + cfg.vf_coef * vf_loss - cfg.ent_coef * ent.mean()

    def train_single(key):
        key, kn, kr = jax.random.split(key, 3)
        obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
        dummy_obs = jnp.zeros((1,) + env.obs_shape, dtype=jnp.float32)
        dummy_phi = jnp.zeros((1,), dtype=jnp.float32)
        p0 = net.init(kn, dummy_obs, phi=dummy_phi)
        opt0 = tx.init(p0)
        carry0 = (p0, opt0, obs0, st0, key, jnp.float32(0.0))

        def update(carry, _):
            p, opt, obs, st, key, last_ret = carry
            key, kroll, kupd = jax.random.split(key, 3)

            def rstep(c, k):
                obs, st = c
                phi_cur = jax.vmap(env.potential)(st)
                logits, _ = net.apply(p, obs, phi=(cfg.shaping_coef * phi_cur if use_feat_phi else None))
                ks = jax.random.split(k, N + 1)
                act = jax.random.categorical(ks[0], logits)
                logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
                nobs, nst, r, done, info = jax.vmap(lambda k_, s_, a_: auto_step(env, k_, s_, a_, params))(ks[1:], st, act)
                out = dict(obs=obs, act=act, logp=logp, logits=logits, shaped=r, true=info["true_reward"],
                           done=done, phi=info["potential_s"], ep_ret=info["episode_return"],
                           ep_done=info["episode_done"])
                return (nobs, nst), out

            (obs, st), ro = jax.lax.scan(rstep, (obs, st), jax.random.split(kroll, T))

            phi_last = jax.vmap(env.potential)(st)
            _, v = net.apply(p, ro["obs"].reshape((B,) + env.obs_shape),
                             phi=(cfg.shaping_coef * ro["phi"].reshape(-1) if use_feat_phi else None))
            v = v.reshape((T, N))
            _, v_last = net.apply(p, obs, phi=(cfg.shaping_coef * phi_last if use_feat_phi else None))

            if cfg.mode == "bc_aprp":
                res = bc_aprp_advantages(ro["true"], v, v_last, ro["phi"], phi_last, ro["done"], cfg.gamma, cfg.lam)
            elif cfg.mode == "critic_feat_phi":
                tgt = mc_returns(ro["true"], ro["done"], v_last, cfg.gamma)
                adv_raw, delta_raw = gae(ro["true"], v, v_last, ro["done"], cfg.gamma, cfg.lam)
                res = dict(adv=adv_raw, delta=delta_raw, critic_target=tgt, eta=jnp.float32(0.0))
            else:  # standard_pbrs
                tgt = mc_returns(ro["shaped"], ro["done"], v_last, cfg.gamma)
                adv_raw, delta_raw = gae(ro["shaped"], v, v_last, ro["done"], cfg.gamma, cfg.lam)
                res = dict(adv=adv_raw, delta=delta_raw, critic_target=tgt, eta=jnp.float32(0.0))

            adv, tau_nn = process_advantages_v2(cfg.adv_norm_mode, res["adv"], res["delta"], ro["obs"], cfg.gamma, cfg.lam)
            critic_res = (res["critic_target"] - v).reshape(-1)
            critic_res_std = jnp.std(critic_res)
            critic_res_abs = jnp.mean(jnp.abs(critic_res))

            flat = lambda x: x.reshape((B,) + x.shape[2:])
            data = dict(obs=flat(ro["obs"]), act=flat(ro["act"]), logp=flat(ro["logp"]),
                        logits=flat(ro["logits"]), adv=flat(adv), tgt=flat(res["critic_target"]),
                        phi=flat(ro["phi"]))

            def epoch_fn(c, k):
                p_, opt_ = c
                perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)
                def mbstep(c2, idx):
                    p2, opt2 = c2
                    batch = jax.tree.map(lambda x: x[idx], data)
                    g = jax.grad(joint_loss)(p2, batch)
                    u, opt2 = tx.update(g, opt2, p2)
                    return (optax.apply_updates(p2, u), opt2), None
                return jax.lax.scan(mbstep, (p_, opt_), perm)[0], None

            (p, opt), _ = jax.lax.scan(epoch_fn, (p, opt), jax.random.split(kupd, cfg.actor_epochs))

            logp_all = jax.nn.log_softmax(net.apply(p, data["obs"], phi=(cfg.shaping_coef * data["phi"] if use_feat_phi else None))[0])
            logp = jnp.take_along_axis(logp_all, data["act"][:, None], 1)[:, 0]
            ratio = jnp.exp(logp - data["logp"])
            old_lp = jax.nn.log_softmax(data["logits"])
            ep_sum = jnp.sum(jnp.where(ro["ep_done"], ro["ep_ret"], 0.0))
            ep_cnt = jnp.sum(ro["ep_done"])
            mret = jnp.where(ep_cnt > 0, ep_sum / jnp.maximum(ep_cnt, 1), last_ret)
            m = dict(
                mean_true_episode_return=mret,
                exact_kl=jnp.mean(_kl(logp_all, old_lp)),
                max_ratio=ratio.max(),
                policy_entropy=jnp.mean(-jnp.sum(jnp.exp(logp_all) * logp_all, -1)),
                critic_mse=jnp.mean(critic_res ** 2),
                critic_residual_std=critic_res_std,
                critic_residual_abs_mean=critic_res_abs,
                tau_nn=tau_nn,
                aprp_eta=res["eta"],
            )
            return (p, opt, obs, st, key, mret), m

        _, metrics = jax.lax.scan(update, carry0, None, length=cfg.num_updates)
        return metrics

    return train_single


@functools.lru_cache(maxsize=32)
def _compiled_conv(cfg: ConvTrainConfig):
    return jax.jit(jax.vmap(make_convnet_train_fn(cfg)))


def train_convnet_multi_seed(cfg: ConvTrainConfig, seeds):
    fn = _compiled_conv(cfg)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32))
    return fn(keys)


# ---------------------------------------------------------------------------
# 5. Real Atari 2600 ALE Trainer (Shared MLP for RAM / Nature-CNN for Pixels)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AtariConfig:
    env_id: str = "ALE/Boxing-v5"
    obs_mode: str = "ram"                # "ram" | "pixel42" | "pixel84"
    loss_type: str = "ppo_clip"
    adv_norm_mode: str = "batch_norm"    # "batch_norm" | "nn_diff"
    num_envs: int = 16
    rollout_len: int = 128
    total_steps: int = 300_000
    lr: float = 2.5e-4
    gamma: float = 0.99
    lam: float = 0.95
    actor_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    tau: float = 1.0
    kl_beta: float = 1.0
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.0
    adaptive_tau: bool = False
    target_div: float = 0.015
    dual_lr: float = 0.5


def make_atari_vec_env(env_id: str, num_envs: int, obs_mode: str = "ram", seed: int = 0):
    import ale_py
    gym.register_envs(ale_py)

    def _make(rank: int):
        def _thunk():
            import ale_py as _ale
            gym.register_envs(_ale)
            if obs_mode == "ram":
                env = gym.make(env_id, obs_type="ram")
                env = gym.wrappers.FrameStackObservation(env, 2)
            elif obs_mode in ("pixel42", "pixel84"):
                sz = 42 if obs_mode == "pixel42" else 84
                env = gym.make(env_id, frameskip=4)
                env = gym.wrappers.ResizeObservation(env, (sz, sz))
                env = gym.wrappers.GrayscaleObservation(env)
                env = gym.wrappers.FrameStackObservation(env, 4)
            else:
                raise ValueError(obs_mode)
            env.action_space.seed(seed + rank)
            return env
        return _thunk

    envs = gym.vector.SyncVectorEnv([_make(i) for i in range(num_envs)])
    return envs


def _format_atari_obs(obs: np.ndarray, obs_mode: str) -> np.ndarray:
    x = obs.astype(np.float32) * (1.0 / 255.0)
    if obs_mode == "ram":
        return x.reshape((x.shape[0], -1))  # (N, 256)
    # (N, 4, H, W) -> (N, H, W, 4)
    return np.transpose(x, (0, 2, 3, 1))


def train_atari_single_seed(cfg: AtariConfig, seed: int) -> dict:
    """Train one seed on Real Atari 2600 ALE with Shared-Torso Actor-Critic."""
    t0 = time.time()
    envs = make_atari_vec_env(cfg.env_id, cfg.num_envs, cfg.obs_mode, seed=seed)
    K = int(envs.single_action_space.n)
    N, T = cfg.num_envs, cfg.rollout_len
    B = N * T
    assert B % cfg.num_minibatches == 0
    mb = B // cfg.num_minibatches
    num_updates = max(1, cfg.total_steps // B)

    if cfg.obs_mode == "ram":
        net = SharedMLPActorCritic(num_actions=K, hidden=256)
        obs_shape = (256,)
    elif cfg.obs_mode == "pixel42":
        net = SharedNatureCNNActorCritic(num_actions=K, hidden=256, small_input=True)
        obs_shape = (42, 42, 4)
    else:
        net = SharedNatureCNNActorCritic(num_actions=K, hidden=256, small_input=False)
        obs_shape = (84, 84, 4)

    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))
    key = jax.random.PRNGKey(seed)
    key, kinit = jax.random.split(key)
    p = net.init(kinit, jnp.zeros((1,) + obs_shape, dtype=jnp.float32))
    opt = tx.init(p)

    @jax.jit
    def act_step(params, obs_j, rng):
        logits, val = net.apply(params, obs_j)
        rng, ka = jax.random.split(rng)
        act = jax.random.categorical(ka, logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
        return act, logp, logits, val, rng

    @jax.jit
    def value_only(params, obs_j):
        _, val = net.apply(params, obs_j)
        return val

    @jax.jit
    def compute_adv_and_update(params, opt_state, obs_tn, act_tn, logp_tn, logits_tn,
                               rew_tn, val_tn, done_tn, v_last, rng, log_tau, u_idx):
        tgt_tn = mc_returns(rew_tn, done_tn, v_last, cfg.gamma)
        adv_raw, delta_raw = gae(rew_tn, val_tn, v_last, done_tn, cfg.gamma, cfg.lam)
        adv_tn, tau_nn = process_advantages_v2(cfg.adv_norm_mode, adv_raw, delta_raw, obs_tn, cfg.gamma, cfg.lam)

        if cfg.adaptive_tau:
            adv_rms = jnp.maximum(jnp.sqrt(jnp.mean((adv_raw - jnp.mean(adv_raw)) ** 2)), 1e-6)
            log_tau_curr = jnp.where(u_idx == 0, jnp.log(cfg.tau * adv_rms), log_tau)
        else:
            log_tau_curr = log_tau
        tau_curr = jnp.exp(log_tau_curr)

        critic_res = (tgt_tn - val_tn).reshape(-1)
        critic_res_std = jnp.std(critic_res)
        critic_res_abs = jnp.mean(jnp.abs(critic_res))

        data = dict(
            obs=obs_tn.reshape((B,) + obs_shape),
            act=act_tn.reshape((B,)),
            logp=logp_tn.reshape((B,)),
            logits=logits_tn.reshape((B, K)),
            adv=adv_tn.reshape((B,)),
            tgt=tgt_tn.reshape((B,)),
            tau=jnp.full((B,), tau_curr),
        )

        def loss_fn(p_, b):
            logits, val = net.apply(p_, b["obs"])
            lp_all = jax.nn.log_softmax(logits)
            lp = jnp.take_along_axis(lp_all, b["act"][:, None], 1)[:, 0]
            ratio = jnp.exp(lp - b["logp"])
            old_lp_all = jax.nn.log_softmax(b["logits"])
            pi_old = jnp.exp(old_lp_all)
            all_r = jnp.exp(lp_all - old_lp_all)
            kl_on = _kl(old_lp_all, lp_all)
            chi2_div = jnp.sum(pi_old * (all_r - 1.0) ** 2, axis=-1)
            kl_no = _kl(lp_all, old_lp_all)
            adv_in = b["adv"] / b["tau"] if cfg.adaptive_tau else b["adv"]
            tau_in = jnp.ones_like(b["tau"]) if cfg.adaptive_tau else b["tau"]
            obj = policy_objective(cfg.loss_type, ratio, adv_in, cfg.clip_eps, tau_in, cfg.kl_beta, kl_on, chi2_div, kl_no)
            ent = -jnp.sum(jnp.exp(lp_all) * lp_all, -1)
            vf_loss = 0.5 * jnp.mean((val - b["tgt"]) ** 2)
            return -obj.mean() + cfg.vf_coef * vf_loss - cfg.ent_coef * ent.mean()

        def epoch_fn(c, k):
            p_, opt_ = c
            perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)
            def mbstep(c2, idx):
                p2, opt2 = c2
                batch = jax.tree.map(lambda x: x[idx], data)
                g = jax.grad(loss_fn)(p2, batch)
                u, opt_new = tx.update(g, opt2, p2)
                p_new = optax.apply_updates(p2, u)
                if cfg.target_kl > 0.0:
                    lp_cur = jax.nn.log_softmax(net.apply(p2, batch["obs"])[0])
                    old_lp_b = jax.nn.log_softmax(batch["logits"])
                    kl_mb = jnp.mean(_kl(lp_cur, old_lp_b))
                    stop = kl_mb > 1.5 * cfg.target_kl
                    p_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), p2, p_new)
                    opt_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt2, opt_new)
                    return (p_out, opt_out), None
                return (p_new, opt_new), None
            return jax.lax.scan(mbstep, (p_, opt_), perm)[0], None

        rng, ku = jax.random.split(rng)
        (params, opt_state), _ = jax.lax.scan(epoch_fn, (params, opt_state), jax.random.split(ku, cfg.actor_epochs))

        lp_all = jax.nn.log_softmax(net.apply(params, data["obs"])[0])
        lp = jnp.take_along_axis(lp_all, data["act"][:, None], 1)[:, 0]
        ratio = jnp.exp(lp - data["logp"])
        old_lp = jax.nn.log_softmax(data["logits"])
        exact_kl_v = jnp.mean(_kl(lp_all, old_lp))
        chi2_v = jnp.mean(jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1))
        if cfg.adaptive_tau:
            div_val = 0.5 * chi2_v if cfg.loss_type == "bipo_chi2_rb" else exact_kl_v
            log_tau_n = jnp.clip(log_tau_curr + cfg.dual_lr * (div_val / cfg.target_div - 1.0), -10.0, 10.0)
        else:
            log_tau_n = log_tau_curr
        metrics = dict(
            exact_kl=exact_kl_v,
            max_ratio=jnp.max(ratio),
            policy_entropy=jnp.mean(-jnp.sum(jnp.exp(lp_all) * lp_all, -1)),
            critic_mse=jnp.mean(critic_res ** 2),
            critic_residual_std=critic_res_std,
            critic_residual_abs_mean=critic_res_abs,
            tau_nn=tau_nn,
            mean_tau=tau_curr,
        )
        return params, opt_state, rng, log_tau_n, metrics

    raw_obs, _ = envs.reset(seed=seed)
    obs_np = _format_atari_obs(raw_obs, cfg.obs_mode)
    ep_returns = np.zeros(N, dtype=np.float64)
    last_mean_ret = 0.0

    obs_buf = np.zeros((T, N) + obs_shape, dtype=np.float32)
    act_buf = np.zeros((T, N), dtype=np.int32)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    logits_buf = np.zeros((T, N, K), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)

    hist = {k: [] for k in ("mean_true_episode_return", "exact_kl", "max_ratio", "policy_entropy",
                             "critic_mse", "critic_residual_std", "critic_residual_abs_mean", "tau_nn", "mean_tau")}
    all_completed_returns = []
    log_tau = jnp.log(jnp.float32(cfg.tau))

    for u_idx in range(num_updates):
        completed = []
        for t in range(T):
            obs_buf[t] = obs_np
            act_j, logp_j, logits_j, val_j, key = act_step(p, jnp.asarray(obs_np), key)
            act_np = np.asarray(act_j)
            act_buf[t] = act_np
            logp_buf[t] = np.asarray(logp_j)
            logits_buf[t] = np.asarray(logits_j)
            val_buf[t] = np.asarray(val_j)

            next_raw_obs, raw_r, term, trunc, _ = envs.step(act_np)
            done = np.logical_or(term, trunc)
            rew_buf[t] = np.sign(raw_r).astype(np.float32)
            done_buf[t] = done.astype(np.float32)

            ep_returns += raw_r
            if np.any(done):
                for idx in np.where(done)[0]:
                    completed.append(float(ep_returns[idx]))
                    all_completed_returns.append(float(ep_returns[idx]))
                    ep_returns[idx] = 0.0
            obs_np = _format_atari_obs(next_raw_obs, cfg.obs_mode)

        if completed:
            last_mean_ret = float(np.mean(completed))

        v_last = value_only(p, jnp.asarray(obs_np))
        p, opt, key, log_tau, m = compute_adv_and_update(
            p, opt,
            jnp.asarray(obs_buf), jnp.asarray(act_buf), jnp.asarray(logp_buf), jnp.asarray(logits_buf),
            jnp.asarray(rew_buf), jnp.asarray(val_buf), jnp.asarray(done_buf), v_last, key,
            log_tau, jnp.int32(u_idx),
        )
        hist["mean_true_episode_return"].append(last_mean_ret)
        for k, v in m.items():
            hist[k].append(float(v))

    envs.close()
    hist["num_completed_episodes"] = len(all_completed_returns)
    hist["wall_time_s"] = time.time() - t0
    hist["num_updates"] = num_updates
    hist["num_actions"] = K
    return hist
