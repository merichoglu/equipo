"""Continuous-action Diagonal Gaussian Actor-Critics & pure-JAX environments.

Resolves Review Gaps 3.2 & 3.4:
  - 4 pure-JAX continuous-action environments:
      PendulumContinuousJAX (d_s=3, d_a=1, H=200)
      MountainCarContinuousJAX (d_s=2, d_a=1, H=300)
      Reacher2DJAX (d_s=10, d_a=2, H=100)
      MultiJointSwimmerJAX (d_a in {2, 6, 12}, d_s=2*d_a+5, H=250)
  - 256x256 tanh Diagonal Gaussian Actor-Critic supporting both:
      shared_trunk=True  (CleanRL standard: joint actor+critic torso, L_actor + 0.5*L_vf)
      shared_trunk=False (separate actor & critic 256x256 MLPs)
  - Surrogates: ppo_clip, spo, kl_ppo, bipo_chi2_sampled, bipo_chi2_rb, bipo_chi2_rb_safe, bipo_kl_rb, a2c
  - Advantage normalization: batch_norm, nn_diff (state-paired NN difference), td_scale, none
  - Shaping modes: standard_pbrs, aprp, eb_aprp, bc_aprp (Boundary-Corrected APRP)
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .aprp import aprp_ols, gae, mc_returns
from .envs import Env, EnvParams, _wrap, auto_step
from .v2_upgrades import bc_aprp_ols, gls_bc_aprp_ols, iv_bc_aprp

CONT_LOSSES = (
    "ppo_clip",
    "spo",
    "kl_ppo",
    "kl_ppo_adaptive",
    "bipo_chi2_sampled",
    "bipo_chi2_rb",
    "bipo_chi2_rb_safe",
    "bipo_kl_rb",
    "a2c",
    "bppo",
    "btrpo",
    "equipo",
)

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


# ======================================================================
# 1. Pure-JAX Continuous-Action Environments
# ======================================================================

class PendulumContinuousJAX(Env):
    """Exact Gymnasium Pendulum-v1 physics with continuous torque u in [-2, 2]."""

    obs_dim = 3
    action_dim = 1
    num_actions = 1

    def __init__(self, horizon: int = 200, potential: str = "none"):
        self.horizon = horizon
        self.potential_name = potential

    def _reset_inner(self, key):
        k1, k2 = jax.random.split(key)
        return jnp.stack([
            jax.random.uniform(k1, (), minval=-math.pi, maxval=math.pi),
            jax.random.uniform(k2, (), minval=-1.0, maxval=1.0),
        ])

    def _obs(self, s):
        return jnp.stack([jnp.cos(s[0]), jnp.sin(s[0]), s[1]])

    def _phi(self, s):
        if self.potential_name == "upright":
            return jnp.cos(s[0])
        return jnp.float32(0.0)

    def _dynamics(self, key, s, action):
        g, m, l, dt = 10.0, 1.0, 1.0, 0.05
        th, thd = s[0], s[1]
        u = jnp.clip(jnp.asarray(action, jnp.float32).reshape(-1)[0], -2.0, 2.0)
        cost = _wrap(th) ** 2 + 0.1 * thd ** 2 + 0.001 * u ** 2
        thd2 = jnp.clip(
            thd + (3.0 * g / (2.0 * l) * jnp.sin(th) + 3.0 / (m * l ** 2) * u) * dt,
            -8.0,
            8.0,
        )
        th2 = _wrap(th + thd2 * dt)
        return jnp.stack([th2, thd2]), -cost, jnp.bool_(False)


class MountainCarContinuousJAX(Env):
    """Exact Gymnasium MountainCarContinuous-v0 physics: +100 at x >= 0.45 minus 0.1*u^2."""

    obs_dim = 2
    action_dim = 1
    num_actions = 1

    def __init__(self, horizon: int = 300, potential: str = "none"):
        self.horizon = horizon
        self.potential_name = potential

    def _reset_inner(self, key):
        return jnp.stack([jax.random.uniform(key, (), minval=-0.6, maxval=-0.4), jnp.float32(0.0)])

    def _obs(self, s):
        return jnp.stack([s[0], s[1] * 10.0])

    def _phi(self, s):
        if self.potential_name == "energy":
            return (0.5 * s[1] ** 2 + 0.0025 * jnp.sin(3.0 * s[0]) / 3.0) / (0.0025 / 3.0)
        if self.potential_name == "deceptive_position":
            return s[0]
        return jnp.float32(0.0)

    def _dynamics(self, key, s, action):
        x, v = s[0], s[1]
        u = jnp.clip(jnp.asarray(action, jnp.float32).reshape(-1)[0], -1.0, 1.0)
        v2 = jnp.clip(v + u * 0.0015 - 0.0025 * jnp.cos(3.0 * x), -0.07, 0.07)
        x2 = jnp.clip(x + v2, -1.2, 0.6)
        v2 = jnp.where((x2 <= -1.2) & (v2 < 0.0), 0.0, v2)
        term = x2 >= 0.45
        reward = jnp.where(term, 100.0, 0.0) - 0.1 * (u ** 2)
        return jnp.stack([x2, v2]), reward, term


class Reacher2DJAX(Env):
    """2-link planar robotic arm reaching random 2D targets in disk of radius 0.2."""

    obs_dim = 10
    action_dim = 2
    num_actions = 2

    def __init__(self, horizon: int = 100, potential: str = "none"):
        self.horizon = horizon
        self.potential_name = potential
        self.l1 = 0.1
        self.l2 = 0.1

    def _tip(self, th1, th2):
        xt = self.l1 * jnp.cos(th1) + self.l2 * jnp.cos(th1 + th2)
        yt = self.l1 * jnp.sin(th1) + self.l2 * jnp.sin(th1 + th2)
        return xt, yt

    def _reset_inner(self, key):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        th1 = jax.random.uniform(k1, (), minval=-math.pi, maxval=math.pi)
        th2 = jax.random.uniform(k2, (), minval=-math.pi, maxval=math.pi)
        dth1 = jax.random.uniform(k3, (), minval=-0.005, maxval=0.005)
        dth2 = jax.random.uniform(k4, (), minval=-0.005, maxval=0.005)
        r = 0.2 * jnp.sqrt(jax.random.uniform(k5, (), minval=0.0, maxval=1.0))
        ang = jax.random.uniform(jax.random.fold_in(k5, 1), (), minval=-math.pi, maxval=math.pi)
        xg = r * jnp.cos(ang)
        yg = r * jnp.sin(ang)
        return jnp.stack([th1, th2, dth1, dth2, xg, yg])

    def _obs(self, s):
        th1, th2, dth1, dth2, xg, yg = s[0], s[1], s[2], s[3], s[4], s[5]
        xt, yt = self._tip(th1, th2)
        return jnp.stack([
            jnp.cos(th1), jnp.sin(th1),
            jnp.cos(th2), jnp.sin(th2),
            xg, yg,
            dth1, dth2,
            xt - xg, yt - yg,
        ])

    def _phi(self, s):
        if self.potential_name == "tip_dist":
            xt, yt = self._tip(s[0], s[1])
            return -jnp.sqrt((xt - s[4]) ** 2 + (yt - s[5]) ** 2 + 1e-8)
        if self.potential_name == "deceptive_joint":
            return jnp.cos(s[0]) + jnp.cos(s[1])
        return jnp.float32(0.0)

    def _dynamics(self, key, s, action):
        th1, th2, dth1, dth2, xg, yg = s[0], s[1], s[2], s[3], s[4], s[5]
        u = jnp.clip(jnp.asarray(action, jnp.float32).reshape(2), -1.0, 1.0)
        l1, l2 = self.l1, self.l2
        lc1, lc2 = 0.5 * l1, 0.5 * l2
        m1, m2 = 1.0, 1.0
        I1, I2 = m1 * l1 ** 2 / 12.0, m2 * l2 ** 2 / 12.0
        b = 0.2
        armature = 0.02
        tau = 0.6 * u
        dt_sub = 0.01

        def substep(carry, _):
            t1, t2, dt1, dt2 = carry
            c2, s2 = jnp.cos(t2), jnp.sin(t2)
            M00 = armature + I1 + I2 + m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2.0 * l1 * lc2 * c2)
            M01 = I2 + m2 * (lc2 ** 2 + l1 * lc2 * c2)
            M11 = armature + I2 + m2 * lc2 ** 2
            h = -m2 * l1 * lc2 * s2
            C0 = h * (2.0 * dt1 * dt2 + dt2 ** 2)
            C1 = -h * dt1 ** 2
            rhs0 = tau[0] - C0 - b * dt1
            rhs1 = tau[1] - C1 - b * dt2
            det = M00 * M11 - M01 * M01 + 1e-8
            ddt1 = (M11 * rhs0 - M01 * rhs1) / det
            ddt2 = (-M01 * rhs0 + M00 * rhs1) / det
            dt1_n = jnp.clip(dt1 + dt_sub * ddt1, -10.0, 10.0)
            dt2_n = jnp.clip(dt2 + dt_sub * ddt2, -10.0, 10.0)
            t1_n = _wrap(t1 + dt_sub * dt1_n)
            t2_n = _wrap(t2 + dt_sub * dt2_n)
            return (t1_n, t2_n, dt1_n, dt2_n), None

        (th1_n, th2_n, dth1_n, dth2_n), _ = jax.lax.scan(substep, (th1, th2, dth1, dth2), None, length=2)
        xt, yt = self._tip(th1_n, th2_n)
        dist = jnp.sqrt((xt - xg) ** 2 + (yt - yg) ** 2 + 1e-8)
        reward = -dist - 0.05 * jnp.sum(u ** 2)
        return jnp.stack([th1_n, th2_n, dth1_n, dth2_n, xg, yg]), reward, jnp.bool_(False)


class MultiJointSwimmerJAX(Env):
    """Planar (d_a + 1)-link articulated swimmer in viscous fluid with anisotropic drag."""

    def __init__(self, num_joints: int = 2, horizon: int = 250, potential: str = "none"):
        assert num_joints >= 1
        self.num_joints = num_joints
        self.action_dim = num_joints
        self.num_actions = num_joints
        self.obs_dim = 2 * num_joints + 5
        self.horizon = horizon
        self.potential_name = potential
        self.num_links = num_joints + 1
        self.link_len = 0.5

    def _reset_inner(self, key):
        k1, k2 = jax.random.split(key)
        d = self.num_joints
        th0 = jax.random.uniform(k1, (), minval=-0.1, maxval=0.1)
        joints = jax.random.uniform(k2, (d,), minval=-0.1, maxval=0.1)
        zeros_v = jnp.zeros((3 + d,), jnp.float32)  # vx, vy, w0, djoints
        return jnp.concatenate([th0[None], joints, zeros_v])

    def _obs(self, s):
        d = self.num_joints
        th0 = s[0]
        joints = s[1 : 1 + d]
        vel = s[1 + d :]  # vx, vy, w0, djoints
        return jnp.concatenate([jnp.stack([jnp.cos(th0), jnp.sin(th0)]), joints, vel])

    def _phi(self, s):
        if self.potential_name == "forward_vel":
            return s[1 + self.num_joints]
        return jnp.float32(0.0)

    def _dynamics(self, key, s, action):
        d = self.num_joints
        L = self.num_links
        ell = self.link_len
        u = jnp.clip(jnp.asarray(action, jnp.float32).reshape(d), -1.0, 1.0)
        th0 = s[0]
        joints = s[1 : 1 + d]
        vx, vy, w0 = s[1 + d], s[2 + d], s[3 + d]
        djoints = s[4 + d :]

        c_par = 0.2
        c_perp = 12.0
        torque_scale = 15.0
        k_d = 1.5
        k_s = 0.5
        dt_sub = 0.025
        j_lim = math.pi * 0.5

        def substep(carry, _):
            t0, j, vx_, vy_, w0_, dj = carry
            ddj = torque_scale * u - k_d * dj - k_s * j
            dj_n = jnp.clip(dj + dt_sub * ddj, -8.0, 8.0)
            j_raw = j + dt_sub * dj_n
            hit_hi = j_raw > j_lim
            hit_lo = j_raw < -j_lim
            j_n = jnp.clip(j_raw, -j_lim, j_lim)
            dj_n = jnp.where((hit_hi & (dj_n > 0)) | (hit_lo & (dj_n < 0)), 0.0, dj_n)

            psi = t0 + jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(j_n)])
            dpsi = w0_ + jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(dj_n)])
            t_hat = jnp.stack([jnp.cos(psi), jnp.sin(psi)], axis=-1)      # [L, 2]
            n_hat = jnp.stack([-jnp.sin(psi), jnp.cos(psi)], axis=-1)     # [L, 2]

            dx_seg = ell * t_hat
            j_pos = jnp.concatenate([jnp.zeros((1, 2)), jnp.cumsum(dx_seg[:-1], axis=0)], axis=0)
            p_mid = j_pos + 0.5 * dx_seg
            r_mid = p_mid - jnp.mean(p_mid, axis=0, keepdims=True)

            v_seg = ell * dpsi[:, None] * n_hat
            v_j = jnp.concatenate([jnp.zeros((1, 2)), jnp.cumsum(v_seg[:-1], axis=0)], axis=0)
            v_mid_rel = v_j + 0.5 * v_seg
            v_mid_rel = v_mid_rel - jnp.mean(v_mid_rel, axis=0, keepdims=True)

            v_cm = jnp.stack([vx_, vy_])
            v_mid = v_cm[None, :] + v_mid_rel

            v_par = jnp.sum(v_mid * t_hat, axis=-1, keepdims=True)
            v_perp = jnp.sum(v_mid * n_hat, axis=-1, keepdims=True)
            F_links = (-c_par * v_par * t_hat - c_perp * v_perp * n_hat) / L

            F_tot = jnp.sum(F_links, axis=0)
            tau0 = jnp.sum(r_mid[:, 0] * F_links[:, 1] - r_mid[:, 1] * F_links[:, 0])
            I_tot = jnp.maximum(jnp.sum((1.0 / L) * jnp.sum(r_mid ** 2, axis=-1)), 1e-3)

            vx_n = jnp.clip(vx_ + dt_sub * F_tot[0], -10.0, 10.0)
            vy_n = jnp.clip(vy_ + dt_sub * F_tot[1], -10.0, 10.0)
            w0_n = jnp.clip(w0_ + dt_sub * (tau0 / I_tot), -10.0, 10.0)
            t0_n = _wrap(t0 + dt_sub * w0_n)
            return (t0_n, j_n, vx_n, vy_n, w0_n, dj_n), None

        (th0_n, j_n, vx_n, vy_n, w0_n, dj_n), _ = jax.lax.scan(
            substep, (th0, joints, vx, vy, w0, djoints), None, length=2
        )
        s_next = jnp.concatenate([th0_n[None], j_n, jnp.stack([vx_n, vy_n, w0_n]), dj_n])
        reward = vx_n - 0.01 * jnp.sum(u ** 2)
        return s_next, reward, jnp.bool_(False)


CONT_ENVS = {
    "pendulum": PendulumContinuousJAX,
    "mountaincar": MountainCarContinuousJAX,
    "reacher": Reacher2DJAX,
    "swimmer": MultiJointSwimmerJAX,
}


# ======================================================================
# 2. Diagonal Gaussian Actor-Critic Networks (256 x 256 tanh MLP)
# ======================================================================

def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale), bias_init=nn.initializers.zeros)


class SharedGaussianActorCritic(nn.Module):
    action_dim: int
    hidden: int = 256
    state_dependent_std: bool = False

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = jnp.tanh(_dense(self.hidden, np.sqrt(2.0))(x))
        mu = _dense(self.action_dim, 0.01)(x)
        if self.state_dependent_std:
            log_std = _dense(self.action_dim, 0.01)(x)
        else:
            log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            log_std = jnp.broadcast_to(log_std, mu.shape)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        v = _dense(1, 1.0)(x).squeeze(-1)
        return mu, log_std, v


class GaussianActor(nn.Module):
    action_dim: int
    hidden: int = 256
    state_dependent_std: bool = False

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = jnp.tanh(_dense(self.hidden, np.sqrt(2.0))(x))
        mu = _dense(self.action_dim, 0.01)(x)
        if self.state_dependent_std:
            log_std = _dense(self.action_dim, 0.01)(x)
        else:
            log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            log_std = jnp.broadcast_to(log_std, mu.shape)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std


class GaussianCritic(nn.Module):
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = jnp.tanh(_dense(self.hidden, np.sqrt(2.0))(x))
        return _dense(1, 1.0)(x).squeeze(-1)


# ======================================================================
# 3. Gaussian Divergences, Surrogates, NN-Diff, and BC-APRP
# ======================================================================

def gaussian_log_prob(act, mu, log_std):
    """Joint log-density of Diagonal Gaussian over last axis."""
    var = jnp.exp(2.0 * log_std)
    return -0.5 * jnp.sum(((act - mu) ** 2) / var + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)


def gaussian_entropy(log_std):
    """Differential entropy of Diagonal Gaussian over last axis."""
    return jnp.sum(log_std + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1)


def gaussian_kl(mu_p, log_std_p, mu_q, log_std_q):
    """Exact analytic KL(N_p || N_q) for Diagonal Gaussians."""
    var_p = jnp.exp(2.0 * log_std_p)
    var_q = jnp.exp(2.0 * log_std_q)
    return 0.5 * jnp.sum((var_p + (mu_p - mu_q) ** 2) / var_q - 1.0 + 2.0 * (log_std_q - log_std_p), axis=-1)


def gaussian_chi2(mu1, log_std1, mu0, log_std0, safe_barrier: bool = False):
    """Exact analytic chi2(N_1 || N_0) for Diagonal Gaussians.

    chi2(N_1 || N_0) = prod_j [sigma0^2 / (sigma1 * sqrt(2*sigma0^2 - sigma1^2))
                               * exp((mu1 - mu0)^2 / (2*sigma0^2 - sigma1^2))] - 1
    when sigma1_j^2 < 2 * sigma0_j^2 for all j, and +inf otherwise.
    Returns (chi2_val, blowup_mask) where blowup_mask is True if any j has sigma1^2 >= 1.95 * sigma0^2.
    """
    var1 = jnp.exp(2.0 * log_std1)
    var0 = jnp.exp(2.0 * log_std0)
    blowup = jnp.any(var1 >= 1.95 * var0, axis=-1)
    denom_raw = 2.0 * var0 - var1
    invalid = jnp.any(denom_raw <= 0.0, axis=-1)
    denom = jnp.maximum(denom_raw, 0.05 * var0 if safe_barrier else 1e-30)
    log_factor = (
        2.0 * log_std0
        - log_std1
        - 0.5 * jnp.log(denom)
        + ((mu1 - mu0) ** 2) / denom
    )
    chi2_val = jnp.exp(jnp.sum(log_factor, axis=-1)) - 1.0
    if not safe_barrier:
        chi2_val = jnp.where(invalid, jnp.inf, chi2_val)
    return chi2_val, blowup


def gaussian_bhattacharyya(mu1, log_std1, mu0, log_std0):
    """Exact analytic Bhattacharyya divergence D_B(N_1, N_0) for Diagonal Gaussians."""
    var1 = jnp.exp(2.0 * log_std1)
    var0 = jnp.exp(2.0 * log_std0)
    mean_term = ((mu1 - mu0) ** 2) / (4.0 * (var1 + var0) + 1e-12)
    log_num = jnp.logaddexp(2.0 * log_std1, 2.0 * log_std0)
    scale_term = 0.5 * (log_num - math.log(2.0) - log_std1 - log_std0)
    return jnp.maximum(jnp.sum(mean_term + scale_term, axis=-1), 0.0)


def continuous_policy_objective(
    loss_type: str,
    ratio,
    adv,
    eps: float,
    tau: float = 1.0,
    kl_beta: float = 1.0,
    kl_old_new=None,
    chi2_div=None,
    kl_new_old=None,
    bhat_div=None,
    btrpo_beta: float = -1.0,
    beta_tr: float = 1.0,
    hinge_coef: float = 0.0,
):
    """Per-sample continuous policy objective to MAXIMIZE."""
    if loss_type == "ppo_clip":
        return jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - eps, 1.0 + eps) * adv)
    if loss_type == "spo":
        return ratio * adv - jnp.abs(adv) / (2.0 * eps) * (ratio - 1.0) ** 2
    if loss_type in ("kl_ppo", "kl_ppo_adaptive"):
        return ratio * adv - kl_beta * kl_old_new
    if loss_type == "bipo_chi2_sampled":
        return ratio * adv - tau / (2.0 * eps) * (ratio - 1.0) ** 2
    if loss_type in ("bipo_chi2_rb", "bipo_chi2_rb_safe"):
        return ratio * adv - tau / (2.0 * eps) * chi2_div
    if loss_type == "bipo_kl_rb":
        return ratio * adv - tau / eps * kl_new_old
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
    if loss_type == "equipo_v2_kl":
        hinge = jnp.maximum(jnp.abs(ratio - 1.0) - eps, 0.0) ** 2
        return ratio * adv - beta_tr * (1.0 / eps) * kl_new_old - (hinge_coef / eps) * hinge
    if loss_type == "equipo_v2_h2":
        hinge = jnp.maximum(jnp.abs(ratio - 1.0) - eps, 0.0) ** 2
        return ratio * adv - beta_tr * (4.0 / eps) * (-jnp.expm1(-bhat_div)) - (hinge_coef / eps) * hinge
    raise ValueError(f"Unknown loss_type: {loss_type}")


def nn_diff_scale(obs_flat, adv_flat, traj_ids=None):
    """Cross-trajectory state-paired nearest-neighbor difference scale."""
    obs_std = (obs_flat - jnp.mean(obs_flat, axis=0, keepdims=True)) / (
        jnp.std(obs_flat, axis=0, keepdims=True) + 1e-6
    )
    sq_norms = jnp.sum(obs_std ** 2, axis=-1, keepdims=True)
    dist_sq = sq_norms + sq_norms.T - 2.0 * (obs_std @ obs_std.T)
    B = obs_flat.shape[0]
    if traj_ids is not None:
        same_traj = traj_ids[:, None] == traj_ids[None, :]
        has_other = jnp.any(~same_traj, axis=1, keepdims=True)
        dist_sq = dist_sq + jnp.where(has_other & same_traj, 1e9, 0.0)
    dist_sq = dist_sq + jnp.eye(B, dtype=dist_sq.dtype) * 1e9
    nn_idx = jnp.argmin(dist_sq, axis=-1)
    tau_nn = jnp.sqrt(0.5 * jnp.mean((adv_flat - adv_flat[nn_idx]) ** 2) + 1e-8)
    return tau_nn


def compute_continuous_advantages(
    mode: str,
    true_r,
    shaped_r,
    v,
    v_last,
    phi,
    phi_last,
    dones,
    gamma: float,
    lam: float,
    shaping_coef: float = 0.0,
    eb_prior_var: float = 1e-2,
):
    """Advantage and critic target computation supporting standard_pbrs, aprp, eb_aprp, bc_aprp, gls_bc_aprp, iv_aprp."""
    if mode == "standard_pbrs":
        target = mc_returns(shaped_r, dones, v_last, gamma)
        adv, delta = gae(shaped_r, v, v_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=jnp.float32(0.0))

    if mode in ("aprp", "eb_aprp", "bc_aprp", "gls_bc_aprp", "iv_aprp"):
        target = mc_returns(true_r, dones, v_last, gamma)
        if mode == "iv_aprp":
            eta, c = iv_bc_aprp(target, v, phi, phi_last, dones, gamma)
        elif mode == "gls_bc_aprp":
            eta, c = gls_bc_aprp_ols(target, v, phi, phi_last, dones, gamma)
        elif mode == "bc_aprp":
            eta, c = bc_aprp_ols(target, v, phi, phi_last, dones, gamma)
        else:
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

    raise ValueError(f"Unknown mode: {mode}")


def process_continuous_advantages(cfg, adv, delta, obs):
    """Normalize/scale advantages on [T, N] tensors."""
    if cfg.adv_norm_mode == "batch_norm":
        return (adv - adv.mean()) / (adv.std() + 1e-8)
    if cfg.adv_norm_mode == "nn_diff":
        t_len, n_env = adv.shape
        obs_flat = obs.reshape((-1, obs.shape[-1]))
        adv_flat = adv.reshape((-1,))
        traj_ids = jnp.broadcast_to(jnp.arange(n_env)[None, :], (t_len, n_env)).reshape(-1)
        tau_nn = nn_diff_scale(obs_flat, adv_flat, traj_ids=traj_ids)
        return (adv - adv.mean()) / tau_nn
    if cfg.adv_norm_mode == "td_scale":
        a = adv - adv.mean() if cfg.center_adv else adv
        gl = cfg.gamma * cfg.lam
        s = jnp.sqrt(delta.var() / (1.0 - gl ** 2) + 1e-8)
        return a / s
    if cfg.adv_norm_mode == "none":
        return adv - adv.mean() if cfg.center_adv else adv
    raise ValueError(f"Unknown adv_norm_mode: {cfg.adv_norm_mode}")


# ======================================================================
# 4. Unified Vectorized Continuous-Gaussian Trainer (jit + vmap + scan)
# ======================================================================

@dataclass(frozen=True)
class ContTrainConfig:
    env: Any = None
    loss_type: str = "ppo_clip"
    mode: str = "standard_pbrs"          # "standard_pbrs" | "aprp" | "eb_aprp" | "bc_aprp"
    shared_trunk: bool = True
    state_dependent_std: bool = False
    shaping_coef: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    num_envs: int = 16
    rollout_len: int = 128
    num_updates: int = 100
    lr: float = 3e-4                     # used when shared_trunk=True
    actor_lr: float = 3e-4               # used when shared_trunk=False
    critic_lr: float = 1e-3              # used when shared_trunk=False
    epochs: int = 4                      # used when shared_trunk=True
    actor_epochs: int = 4                # used when shared_trunk=False
    critic_epochs: int = 4               # used when shared_trunk=False
    num_minibatches: int = 4
    clip_eps: float = 0.2
    tau: float = 1.0
    kl_beta: float = 1.0
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    eb_prior_var: float = 1e-2
    max_grad_norm: float = 0.5
    adv_norm_mode: str = "batch_norm"    # "batch_norm" | "nn_diff" | "td_scale" | "none"
    center_adv: bool = True
    state_bias_scale: float = 0.0        # kept at 0.0 for clean benchmarks
    hidden_dim: int = 256
    adaptive_tau: bool = False
    adaptive_tau_warmstart: bool = True
    target_div: float = 0.015
    dual_lr: float = 0.2
    target_kl: float = 0.0
    return_rms_critic: bool = False
    btrpo_beta: float = -1.0
    deff_override: float = -1.0
    scale_decoupled: bool = False
    hinge_coef: float = 0.0


def make_continuous_train_fn(cfg: ContTrainConfig):
    env = cfg.env
    da, T, N = env.action_dim, cfg.rollout_len, cfg.num_envs
    B = T * N
    assert B % cfg.num_minibatches == 0
    mb = B // cfg.num_minibatches
    eps = cfg.clip_eps
    params = EnvParams(cfg.shaping_coef, cfg.gamma)
    safe_chi2 = cfg.loss_type == "bipo_chi2_rb_safe"

    bias_w = jax.random.normal(jax.random.PRNGKey(12345), (env.obs_dim,)) / np.sqrt(env.obs_dim)

    def state_bias(obs):
        return cfg.state_bias_scale * jnp.tanh(obs @ bias_w * 3.0)

    def _compute_surrogate_and_stats(mu, log_std, b):
        logp = gaussian_log_prob(b["act"], mu, log_std)
        log_ratio = jnp.clip(logp - b["logp"], -20.0, 20.0)
        ratio = jnp.exp(log_ratio)
        kl_on = gaussian_kl(b["old_mu"], b["old_log_std"], mu, log_std)
        kl_no = gaussian_kl(mu, log_std, b["old_mu"], b["old_log_std"])
        chi2_div, blowup = gaussian_chi2(mu, log_std, b["old_mu"], b["old_log_std"], safe_barrier=safe_chi2)
        bhat_div = gaussian_bhattacharyya(mu, log_std, b["old_mu"], b["old_log_std"])
        adv_in = b["adv"] if cfg.scale_decoupled else (b["adv"] / b["tau"] if cfg.adaptive_tau else b["adv"])
        tau_in = jnp.ones_like(b["tau"]) if (cfg.adaptive_tau or cfg.scale_decoupled) else b["tau"]
        obj = continuous_policy_objective(
            cfg.loss_type, ratio, adv_in, eps, tau_in, b["kl_beta"], kl_on, chi2_div, kl_no,
            bhat_div=bhat_div, btrpo_beta=cfg.btrpo_beta, beta_tr=b["beta_tr"], hinge_coef=cfg.hinge_coef,
        )
        ent = gaussian_entropy(log_std)
        return obj, ent, ratio, kl_no, blowup, chi2_div, bhat_div

    def _div_update(log_tau, kl_mean, chi2_mean, bhat_mean):
        if cfg.scale_decoupled:
            if cfg.loss_type == "equipo_v2":
                div = 4.0 * bhat_mean
            elif cfg.loss_type == "equipo_v2_h2":
                div = 4.0 * (-jnp.expm1(-bhat_mean))
            else:
                div = kl_mean
            step = jnp.clip(cfg.dual_lr * jnp.log(jnp.maximum(1e-3, div / cfg.target_div)), -0.5, 0.5)
            return jnp.where(div > 1e-6, jnp.clip(log_tau + step, jnp.log(0.05), jnp.log(50.0)), log_tau)
        if not cfg.adaptive_tau:
            return log_tau
        deff = float(da) if cfg.deff_override <= 0.0 else float(cfg.deff_override)
        if cfg.loss_type.startswith("bipo_chi2"):
            div = 0.5 * chi2_mean
        elif cfg.loss_type == "equipo":
            div = 4.0 * bhat_mean / deff
        else:
            div = kl_mean / deff
        return jnp.clip(log_tau + cfg.dual_lr * (div / cfg.target_div - 1.0), -10.0, 10.0)

    def _kl_beta_update(kl_beta_curr, kl_mean):
        if cfg.loss_type != "kl_ppo_adaptive":
            return kl_beta_curr
        deff = float(da) if cfg.deff_override <= 0.0 else float(cfg.deff_override)
        kl_eff = kl_mean / deff
        nxt = jnp.where(
            kl_eff > 1.5 * cfg.target_div,
            kl_beta_curr * 2.0,
            jnp.where(kl_eff < cfg.target_div / 1.5, kl_beta_curr * 0.5, kl_beta_curr),
        )
        return jnp.clip(nxt, 1e-4, 1e4)

    if cfg.shared_trunk:
        net = SharedGaussianActorCritic(da, hidden=cfg.hidden_dim, state_dependent_std=cfg.state_dependent_std)
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))

        def joint_loss(p, b):
            mu, log_std, v = net.apply(p, b["obs"])
            obj, ent, _, _, _, _, _ = _compute_surrogate_and_stats(mu, log_std, b)
            l_actor = -jnp.mean(obj)
            l_vf = 0.5 * jnp.mean((v - b["tgt"]) ** 2)
            l_ent = jnp.mean(ent)
            return l_actor + cfg.vf_coef * l_vf - cfg.ent_coef * l_ent

        def run_epochs(key, p, opt, data, epochs):
            def epoch(c, k):
                p_, opt_ = c
                perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)

                def mbstep(c_, idx):
                    p__, opt__ = c_
                    batch = jax.tree.map(lambda x: x[idx], data)
                    g = jax.grad(joint_loss)(p__, batch)
                    up, opt_new = tx.update(g, opt__, p__)
                    p_new = optax.apply_updates(p__, up)
                    if cfg.target_kl > 0.0:
                        mu_cur, ls_cur, _ = net.apply(p__, batch["obs"])
                        kl_mb = jnp.mean(gaussian_kl(mu_cur, ls_cur, batch["old_mu"], batch["old_log_std"]))
                        stop = kl_mb > 1.5 * cfg.target_kl
                        p_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), p__, p_new)
                        opt_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt__, opt_new)
                        return (p_out, opt_out), None
                    return (p_new, opt_new), None

                return jax.lax.scan(mbstep, (p_, opt_), perm)[0], None

            (p, opt), _ = jax.lax.scan(epoch, (p, opt), jax.random.split(key, epochs))
            return p, opt

        def train_single(key):
            key, kp, kr = jax.random.split(key, 3)
            obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
            dummy = jnp.zeros((env.obs_dim,))
            p0 = net.init(kp, dummy)
            carry0 = (
                p0, tx.init(p0), obs0, st0, key, jnp.float32(0.0),
                jnp.float32(0.0) if cfg.scale_decoupled else jnp.log(jnp.float32(cfg.tau)),
                jnp.int32(0), jnp.float32(1.0), jnp.float32(cfg.kl_beta),
                jnp.float32(0.0), jnp.bool_(False),
            )

            def update(carry, _):
                p, opt, obs, st, key, last_ret, log_tau, u_idx, ret_var, kl_beta_curr, adv_ema, adv_inited = carry
                key, kroll, kupd = jax.random.split(key, 3)

                sigma_ret = jnp.where(
                    cfg.return_rms_critic,
                    jnp.where(u_idx == 0, jnp.float32(0.0), jnp.sqrt(ret_var + 1e-8)),
                    jnp.float32(1.0),
                )

                def rstep(c, k):
                    obs_, st_ = c
                    mu, log_std, v_raw = net.apply(p, obs_)
                    v = v_raw * sigma_ret
                    ks = jax.random.split(k, N + 1)
                    act = mu + jnp.exp(log_std) * jax.random.normal(ks[0], mu.shape)
                    logp = gaussian_log_prob(act, mu, log_std)
                    nobs, nst, r, done, info = jax.vmap(
                        lambda k_, s_, a_: auto_step(env, k_, s_, a_, params)
                    )(ks[1:], st_, act)
                    out = dict(
                        obs=obs_, act=act, logp=logp, old_mu=mu, old_log_std=log_std, v=v,
                        shaped=r, true=info["true_reward"], done=done, phi=info["potential_s"],
                        ep_ret=info["episode_return"], ep_done=info["episode_done"],
                    )
                    return (nobs, nst), out

                (obs, st), ro = jax.lax.scan(rstep, (obs, st), jax.random.split(kroll, T))
                _, _, v_last_raw = net.apply(p, obs)
                v_last = v_last_raw * sigma_ret
                phi_last = jax.vmap(env.potential)(st)
                res = compute_continuous_advantages(
                    cfg.mode, ro["true"], ro["shaped"], ro["v"], v_last, ro["phi"], phi_last,
                    ro["done"], cfg.gamma, cfg.lam, shaping_coef=cfg.shaping_coef, eb_prior_var=cfg.eb_prior_var
                )
                adv = process_continuous_advantages(cfg, res["adv"], res["delta"], ro["obs"])
                adv = adv + state_bias(ro["obs"])

                flat = lambda x: x.reshape((B,) + x.shape[2:])
                obs_flat = flat(ro["obs"])
                raw_adv_flat = flat(res["adv"])
                traj_ids = jnp.broadcast_to(jnp.arange(N)[None, :], (T, N)).reshape(-1)
                tau_nn_raw = nn_diff_scale(obs_flat, raw_adv_flat, traj_ids=traj_ids)
                state_offset_ratio_v = jnp.sqrt(jnp.maximum(jnp.var(raw_adv_flat) - tau_nn_raw ** 2, 0.0)) / (tau_nn_raw + 1e-8)

                tgt_raw = flat(res["critic_target"])
                batch_ret_sq = jnp.mean(tgt_raw ** 2)
                ret_var_new = jnp.where(u_idx == 0, batch_ret_sq, 0.99 * ret_var + 0.01 * batch_ret_sq)
                sigma_ret_train = jnp.where(cfg.return_rms_critic, jnp.sqrt(ret_var_new + 1e-8), jnp.float32(1.0))

                if cfg.scale_decoupled:
                    trigger = (~adv_inited) & (tau_nn_raw > 1e-4 * sigma_ret_train)
                    adv_ema_n = jnp.where(trigger, tau_nn_raw, jnp.where(adv_inited, 0.95 * adv_ema + 0.05 * tau_nn_raw, adv_ema))
                    adv_inited_n = adv_inited | trigger
                    sigma_scale = jnp.maximum(jnp.maximum(adv_ema_n, 0.05 * sigma_ret_train), 1e-8)
                    adv_actor = flat(adv) / sigma_scale
                    beta_tr_curr = jnp.exp(log_tau)
                    log_tau_curr = log_tau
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
                    obs=obs_flat, act=flat(ro["act"]), logp=flat(ro["logp"]),
                    old_mu=flat(ro["old_mu"]), old_log_std=flat(ro["old_log_std"]),
                    adv=adv_actor, tgt=tgt_raw / sigma_ret_train, tau=jnp.full((B,), jnp.exp(log_tau_curr)),
                    kl_beta=jnp.full((B,), kl_beta_curr), beta_tr=jnp.full((B,), beta_tr_curr),
                )
                p, opt = run_epochs(kupd, p, opt, data, cfg.epochs)

                mu_new, log_std_new, v_new_raw = net.apply(p, data["obs"])
                _, ent, ratio, kl_no, blowup, chi2_new, bhat_new = _compute_surrogate_and_stats(mu_new, log_std_new, data)
                ep_sum = jnp.sum(jnp.where(ro["ep_done"], ro["ep_ret"], 0.0))
                ep_cnt = jnp.sum(ro["ep_done"])
                mret = jnp.where(ep_cnt > 0, ep_sum / jnp.maximum(ep_cnt, 1), last_ret)
                m = dict(
                    mean_true_episode_return=mret,
                    exact_kl=jnp.mean(kl_no),
                    chi2_blowup_frac=jnp.mean(blowup.astype(jnp.float32)),
                    frac_ratio_gt_upper=jnp.mean(ratio > 1.0 + eps),
                    frac_ratio_lt_lower=jnp.mean(ratio < 1.0 - eps),
                    frac_ratio_clipped=jnp.mean((ratio > 1.0 + eps) | (ratio < 1.0 - eps)),
                    state_offset_ratio=state_offset_ratio_v,
                    max_ratio=jnp.max(ratio),
                    min_ratio=jnp.min(ratio),
                    policy_entropy=jnp.mean(ent),
                    mean_std=jnp.mean(jnp.exp(log_std_new)),
                    critic_mse=jnp.mean((v_new_raw * sigma_ret_train - tgt_raw) ** 2),
                    aprp_eta=res["eta"],
                    mean_tau=jnp.exp(log_tau_curr),
                )
                log_tau_n = _div_update(log_tau_curr, jnp.mean(kl_no), jnp.mean(chi2_new), jnp.mean(bhat_new))
                kl_beta_n = _kl_beta_update(kl_beta_curr, jnp.mean(kl_no))
                return (p, opt, obs, st, key, mret, log_tau_n, u_idx + 1, ret_var_new, kl_beta_n, adv_ema_n, adv_inited_n), m

            _, metrics = jax.lax.scan(update, carry0, None, length=cfg.num_updates)
            return metrics

        return train_single

    else:
        actor = GaussianActor(da, hidden=cfg.hidden_dim, state_dependent_std=cfg.state_dependent_std)
        critic = GaussianCritic(hidden=cfg.hidden_dim)
        a_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.actor_lr, eps=1e-5))
        c_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.critic_lr, eps=1e-5))

        def actor_loss(p, b):
            mu, log_std = actor.apply(p, b["obs"])
            obj, ent, _, _, _, _, _ = _compute_surrogate_and_stats(mu, log_std, b)
            return -(jnp.mean(obj) + cfg.ent_coef * jnp.mean(ent))

        def critic_loss(p, b):
            return jnp.mean((critic.apply(p, b["obs"]) - b["tgt"]) ** 2)

        def run_epochs(key, p, opt, tx, loss_fn, data, epochs, check_kl: bool = False):
            def epoch(c, k):
                p_, opt_ = c
                perm = jax.random.permutation(k, B).reshape(cfg.num_minibatches, mb)

                def mbstep(c_, idx):
                    p__, opt__ = c_
                    batch = jax.tree.map(lambda x: x[idx], data)
                    g = jax.grad(loss_fn)(p__, batch)
                    up, opt_new = tx.update(g, opt__, p__)
                    p_new = optax.apply_updates(p__, up)
                    if check_kl and cfg.target_kl > 0.0:
                        mu_cur, ls_cur = actor.apply(p__, batch["obs"])
                        kl_mb = jnp.mean(gaussian_kl(mu_cur, ls_cur, batch["old_mu"], batch["old_log_std"]))
                        stop = kl_mb > 1.5 * cfg.target_kl
                        p_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), p__, p_new)
                        opt_out = jax.tree.map(lambda o, n: jnp.where(stop, o, n), opt__, opt_new)
                        return (p_out, opt_out), None
                    return (p_new, opt_new), None

                return jax.lax.scan(mbstep, (p_, opt_), perm)[0], None

            (p, opt), _ = jax.lax.scan(epoch, (p, opt), jax.random.split(key, epochs))
            return p, opt

        def train_single(key):
            key, ka, kc, kr = jax.random.split(key, 4)
            obs0, st0 = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(kr, N))
            dummy = jnp.zeros((env.obs_dim,))
            ap, cp = actor.init(ka, dummy), critic.init(kc, dummy)
            carry0 = (
                ap, cp, a_tx.init(ap), c_tx.init(cp), obs0, st0, key, jnp.float32(0.0),
                jnp.float32(0.0) if cfg.scale_decoupled else jnp.log(jnp.float32(cfg.tau)),
                jnp.int32(0), jnp.float32(1.0), jnp.float32(cfg.kl_beta),
                jnp.float32(0.0), jnp.bool_(False),
            )

            def update(carry, _):
                ap, cp, aopt, copt, obs, st, key, last_ret, log_tau, u_idx, ret_var, kl_beta_curr, adv_ema, adv_inited = carry
                key, kroll, ka_, kc_ = jax.random.split(key, 4)

                sigma_ret = jnp.where(
                    cfg.return_rms_critic,
                    jnp.where(u_idx == 0, jnp.float32(0.0), jnp.sqrt(ret_var + 1e-8)),
                    jnp.float32(1.0),
                )

                def rstep(c, k):
                    obs_, st_ = c
                    mu, log_std = actor.apply(ap, obs_)
                    ks = jax.random.split(k, N + 1)
                    act = mu + jnp.exp(log_std) * jax.random.normal(ks[0], mu.shape)
                    logp = gaussian_log_prob(act, mu, log_std)
                    nobs, nst, r, done, info = jax.vmap(
                        lambda k_, s_, a_: auto_step(env, k_, s_, a_, params)
                    )(ks[1:], st_, act)
                    out = dict(
                        obs=obs_, act=act, logp=logp, old_mu=mu, old_log_std=log_std,
                        shaped=r, true=info["true_reward"], done=done, phi=info["potential_s"],
                        ep_ret=info["episode_return"], ep_done=info["episode_done"],
                    )
                    return (nobs, nst), out

                (obs, st), ro = jax.lax.scan(rstep, (obs, st), jax.random.split(kroll, T))
                v = critic.apply(cp, ro["obs"]) * sigma_ret
                v_last = critic.apply(cp, obs) * sigma_ret
                phi_last = jax.vmap(env.potential)(st)
                res = compute_continuous_advantages(
                    cfg.mode, ro["true"], ro["shaped"], v, v_last, ro["phi"], phi_last,
                    ro["done"], cfg.gamma, cfg.lam, shaping_coef=cfg.shaping_coef, eb_prior_var=cfg.eb_prior_var
                )
                adv = process_continuous_advantages(cfg, res["adv"], res["delta"], ro["obs"])
                adv = adv + state_bias(ro["obs"])

                flat = lambda x: x.reshape((B,) + x.shape[2:])
                obs_flat = flat(ro["obs"])
                raw_adv_flat = flat(res["adv"])
                traj_ids = jnp.broadcast_to(jnp.arange(N)[None, :], (T, N)).reshape(-1)
                tau_nn_raw = nn_diff_scale(obs_flat, raw_adv_flat, traj_ids=traj_ids)
                state_offset_ratio_v = jnp.sqrt(jnp.maximum(jnp.var(raw_adv_flat) - tau_nn_raw ** 2, 0.0)) / (tau_nn_raw + 1e-8)

                tgt_raw = flat(res["critic_target"])
                batch_ret_sq = jnp.mean(tgt_raw ** 2)
                ret_var_new = jnp.where(u_idx == 0, batch_ret_sq, 0.99 * ret_var + 0.01 * batch_ret_sq)
                sigma_ret_train = jnp.where(cfg.return_rms_critic, jnp.sqrt(ret_var_new + 1e-8), jnp.float32(1.0))

                if cfg.scale_decoupled:
                    trigger = (~adv_inited) & (tau_nn_raw > 1e-4 * sigma_ret_train)
                    adv_ema_n = jnp.where(trigger, tau_nn_raw, jnp.where(adv_inited, 0.95 * adv_ema + 0.05 * tau_nn_raw, adv_ema))
                    adv_inited_n = adv_inited | trigger
                    sigma_scale = jnp.maximum(jnp.maximum(adv_ema_n, 0.05 * sigma_ret_train), 1e-8)
                    adv_actor = flat(adv) / sigma_scale
                    beta_tr_curr = jnp.exp(log_tau)
                    log_tau_curr = log_tau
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
                    obs=obs_flat, act=flat(ro["act"]), logp=flat(ro["logp"]),
                    old_mu=flat(ro["old_mu"]), old_log_std=flat(ro["old_log_std"]),
                    adv=adv_actor, tau=jnp.full((B,), jnp.exp(log_tau_curr)),
                    kl_beta=jnp.full((B,), kl_beta_curr), beta_tr=jnp.full((B,), beta_tr_curr),
                )
                ap, aopt = run_epochs(ka_, ap, aopt, a_tx, actor_loss, data, cfg.actor_epochs, check_kl=True)
                cdata = dict(obs=data["obs"], tgt=tgt_raw / sigma_ret_train)
                cp, copt = run_epochs(kc_, cp, copt, c_tx, critic_loss, cdata, cfg.critic_epochs, check_kl=False)

                mu_new, log_std_new = actor.apply(ap, data["obs"])
                _, ent, ratio, kl_no, blowup, chi2_new, bhat_new = _compute_surrogate_and_stats(mu_new, log_std_new, data)
                ep_sum = jnp.sum(jnp.where(ro["ep_done"], ro["ep_ret"], 0.0))
                ep_cnt = jnp.sum(ro["ep_done"])
                mret = jnp.where(ep_cnt > 0, ep_sum / jnp.maximum(ep_cnt, 1), last_ret)
                m = dict(
                    mean_true_episode_return=mret,
                    exact_kl=jnp.mean(kl_no),
                    chi2_blowup_frac=jnp.mean(blowup.astype(jnp.float32)),
                    frac_ratio_gt_upper=jnp.mean(ratio > 1.0 + eps),
                    frac_ratio_lt_lower=jnp.mean(ratio < 1.0 - eps),
                    frac_ratio_clipped=jnp.mean((ratio > 1.0 + eps) | (ratio < 1.0 - eps)),
                    state_offset_ratio=state_offset_ratio_v,
                    max_ratio=jnp.max(ratio),
                    min_ratio=jnp.min(ratio),
                    policy_entropy=jnp.mean(ent),
                    mean_std=jnp.mean(jnp.exp(log_std_new)),
                    critic_mse=jnp.mean((critic.apply(cp, cdata["obs"]) * sigma_ret_train - tgt_raw) ** 2),
                    aprp_eta=res["eta"],
                    mean_tau=jnp.exp(log_tau_curr),
                )
                log_tau_n = _div_update(log_tau_curr, jnp.mean(kl_no), jnp.mean(chi2_new), jnp.mean(bhat_new))
                kl_beta_n = _kl_beta_update(kl_beta_curr, jnp.mean(kl_no))
                return (ap, cp, aopt, copt, obs, st, key, mret, log_tau_n, u_idx + 1, ret_var_new, kl_beta_n, adv_ema_n, adv_inited_n), m

            _, metrics = jax.lax.scan(update, carry0, None, length=cfg.num_updates)
            return metrics

        return train_single


@functools.lru_cache(maxsize=64)
def _compiled_continuous(config: ContTrainConfig):
    return jax.jit(jax.vmap(make_continuous_train_fn(config)))


def train_continuous_multi_seed(config: ContTrainConfig, seeds):
    """Returns dict of metric arrays with shape [num_seeds, num_updates]."""
    fn = _compiled_continuous(config)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32))
    return fn(keys)
