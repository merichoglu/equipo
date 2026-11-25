"""Stateless pure-JAX RL environments with a uniform functional API.

    obs, state = env.reset(key, params)
    obs, next_state, reward, done, info = env.step(key, state, action, params)
    obs, next_state, reward, done, info = auto_step(env, key, state, action, params)  # auto-reset

`reward` is the *shaped* reward  r + beta*(gamma*Phi(s') - Phi(s))  (Phi(terminal)=0, so the
shaping telescopes exactly). `info` always carries the unshaped `true_reward`.
"""
from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class EnvParams(NamedTuple):
    shaping_coef: float = 0.0  # beta
    gamma: float = 0.99


DEFAULT_PARAMS = EnvParams()


def _wrap(x):
    return ((x + math.pi) % (2 * math.pi)) - math.pi


class Env:
    """Base class. Subclasses implement _reset_inner, _dynamics, _obs, _phi."""

    num_actions: int
    horizon: int
    obs_dim: int

    # ---- hooks -------------------------------------------------------
    def _reset_inner(self, key): raise NotImplementedError
    def _dynamics(self, key, inner, action): raise NotImplementedError  # -> inner2, r, terminal
    def _obs(self, inner): raise NotImplementedError
    def _phi(self, inner): return jnp.float32(0.0)

    # ---- API ---------------------------------------------------------
    def potential(self, state):
        return self._phi(state["inner"])

    def reset(self, key, params=DEFAULT_PARAMS):
        inner = self._reset_inner(key)
        state = {"inner": inner, "t": jnp.int32(0), "ep_ret": jnp.float32(0.0)}
        return self._obs(inner), state

    def step(self, key, state, action, params=DEFAULT_PARAMS):
        inner = state["inner"]
        phi = self._phi(inner)
        inner2, r, term = self._dynamics(key, inner, action)
        r = jnp.asarray(r, jnp.float32)
        phi2 = self._phi(inner2)
        t = state["t"] + 1
        done = jnp.logical_or(term, t >= self.horizon)
        phi2_eff = jnp.where(done, 0.0, phi2)  # terminal potential = 0
        shaped = r + params.shaping_coef * (params.gamma * phi2_eff - phi)
        ep_ret = state["ep_ret"] + r
        info = {"true_reward": r, "potential_s": phi, "potential_next_s": phi2,
                "episode_return": ep_ret, "episode_done": done}
        nstate = {"inner": inner2, "t": t, "ep_ret": ep_ret}
        return self._obs(inner2), nstate, shaped.astype(jnp.float32), done, info


def auto_step(env, key, state, action, params=DEFAULT_PARAMS):
    """step() + automatic episodic reset. Returned obs/state belong to the reset episode if done."""
    k1, k2 = jax.random.split(key)
    obs, nstate, r, done, info = env.step(k1, state, action, params)
    robs, rstate = env.reset(k2, params)
    sel = lambda a, b: jnp.where(done, b, a)
    return sel(obs, robs), jax.tree.map(sel, nstate, rstate), r, done, info


# ======================================================================
class ContextualBanditEnv(Env):
    """S=16 states, K actions, H=64. r = offset_scale*u_s + A*(s,a) + sigma(s,a)*xi."""

    def __init__(self, num_actions=16, num_states=16, horizon=64, offset_scale=1.0,
                 hetero_noise=True, noise_low=0.05, noise_high=1.0, adv_gap=1.0,
                 potential="none", seed=0):
        self.num_actions, self.S, self.horizon = num_actions, num_states, horizon
        self.obs_dim = num_states + 4
        self.potential_name = potential
        rng = np.random.RandomState(seed)
        u = np.linspace(-1, 1, num_states) if seed < 0 else rng.uniform(-1, 1, num_states)
        A = 0.3 * rng.randn(num_states, num_actions)
        best = rng.randint(0, num_actions, num_states)
        A[np.arange(num_states), best] += adv_gap
        A = A - A.mean(1, keepdims=True)  # centered true advantage
        sigma = np.full((num_states, num_actions), noise_low if not hetero_noise else noise_high)
        if hetero_noise:
            sigma[np.arange(num_states), best] = noise_low
        self.u, self.A, self.sigma, self.best = (jnp.asarray(x, jnp.float32) for x in (u, A, sigma, best))
        self.V0 = offset_scale * self.u
        ang = 2 * np.pi * np.arange(num_states) / num_states
        feats = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1)
        self.table = jnp.asarray(np.concatenate([np.eye(num_states), feats], 1), jnp.float32)

    def optimal_expected_reward(self):
        return float(jnp.mean(self.V0 + self.A[jnp.arange(self.S), self.best]))

    def _reset_inner(self, key): return jax.random.randint(key, (), 0, self.S)
    def _obs(self, s): return self.table[s]
    def _phi(self, s): return self.u[s] if self.potential_name == "offset" else jnp.float32(0.0)

    def _dynamics(self, key, s, a):
        k1, k2 = jax.random.split(key)
        r = self.V0[s] + self.A[s, a] + self.sigma[s, a] * jax.random.normal(k1)
        return jax.random.randint(k2, (), 0, self.S), r, jnp.bool_(False)


# ======================================================================
class UWallGridWorldEnv(Env):
    """9x9 grid, U-shaped wall (opening toward y=0). Start (4,3) in the pocket, goal (4,6)."""
    N = 9
    START, GOAL = (4, 3), (4, 6)
    WALLS = [(3, 4), (4, 4), (5, 4), (3, 3), (5, 3), (3, 2), (5, 2)]

    def __init__(self, horizon=80, num_dummy_actions=0, potential="none"):
        self.horizon, self.num_actions, self.obs_dim = horizon, 4 + num_dummy_actions, 81
        self.potential_name = potential
        N = self.N
        wall = np.zeros((N, N), bool)
        for w in self.WALLS: wall[w] = True
        self.wall = jnp.asarray(wall)
        # BFS distance to goal
        dist = np.full((N, N), -1.0)
        dist[self.GOAL] = 0
        q = deque([self.GOAL])
        while q:
            x, y = q.popleft()
            for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N and not wall[nx, ny] and dist[nx, ny] < 0:
                    dist[nx, ny] = dist[x, y] + 1
                    q.append((nx, ny))
        self.bfs_start_dist = dist[self.START]
        dmax = dist.max()
        xs, ys = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        euc = np.sqrt((xs - self.GOAL[0]) ** 2 + (ys - self.GOAL[1]) ** 2)
        tables = {
            "none": np.zeros((N, N)),
            "bfs_optimal": -np.where(dist < 0, dmax, dist) / dmax,
            "deceptive_euclidean": -euc / euc.max(),
            "oscillatory": np.sin(3.0 * xs) * np.cos(3.0 * ys),
        }
        self.phi_table = jnp.asarray(tables[potential], jnp.float32)
        self.moves = jnp.asarray([(0, 1), (0, -1), (-1, 0), (1, 0)] + [(0, 0)] * num_dummy_actions, jnp.int32)

    def _reset_inner(self, key): return jnp.asarray(self.START, jnp.int32)
    def _obs(self, pos): return jax.nn.one_hot(pos[0] * self.N + pos[1], 81, dtype=jnp.float32)
    def _phi(self, pos): return self.phi_table[pos[0], pos[1]]

    def _dynamics(self, key, pos, a):
        cand = jnp.clip(pos + self.moves[a], 0, self.N - 1)
        new = jnp.where(self.wall[cand[0], cand[1]], pos, cand)
        goal = jnp.all(new == jnp.asarray(self.GOAL))
        return new, goal.astype(jnp.float32), goal


# ======================================================================
class CartPoleEnv(Env):
    def __init__(self, num_actions=2, horizon=500, potential="none"):
        self.num_actions, self.horizon, self.obs_dim = num_actions, horizon, 4
        self.potential_name = potential
        self.forces = jnp.linspace(-10.0, 10.0, num_actions)
        self.theta_max = 12 * 2 * math.pi / 360
        self.x_max = 2.4

    def _reset_inner(self, key): return jax.random.uniform(key, (4,), minval=-0.05, maxval=0.05)
    def _obs(self, s): return s

    def _phi(self, s):
        if self.potential_name == "helpful_angle": return -jnp.abs(s[2]) / self.theta_max
        if self.potential_name == "deceptive_pos": return jnp.abs(s[0]) / self.x_max
        return jnp.float32(0.0)

    def _dynamics(self, key, s, a):
        g, mc, mp, l, tau = 9.8, 1.0, 0.1, 0.5, 0.02
        x, xd, th, thd = s
        f = self.forces[a]
        ct, st = jnp.cos(th), jnp.sin(th)
        tm = mc + mp
        temp = (f + mp * l * thd ** 2 * st) / tm
        thacc = (g * st - ct * temp) / (l * (4.0 / 3.0 - mp * ct ** 2 / tm))
        xacc = temp - mp * l * thacc * ct / tm
        s2 = jnp.stack([x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc])
        term = (jnp.abs(s2[0]) > self.x_max) | (jnp.abs(s2[2]) > self.theta_max)
        return s2, jnp.float32(1.0), term


# ======================================================================
class AcrobotEnv(Env):
    num_actions, obs_dim = 3, 6

    def __init__(self, horizon=500, potential="none"):
        self.horizon = horizon
        self.potential_name = potential

    def _reset_inner(self, key): return jax.random.uniform(key, (4,), minval=-0.1, maxval=0.1)

    def _obs(self, s):
        return jnp.stack([jnp.cos(s[0]), jnp.sin(s[0]), jnp.cos(s[1]), jnp.sin(s[1]), s[2], s[3]])

    @staticmethod
    def _height(s): return -jnp.cos(s[0]) - jnp.cos(s[0] + s[1])

    def _phi(self, s):
        return self._height(s) / 2.0 if self.potential_name == "height" else jnp.float32(0.0)

    @staticmethod
    def _dsdt(s, torque):
        m, l, lc, I, g = 1.0, 1.0, 0.5, 1.0, 9.8
        th1, th2, d1_, d2_ = s
        d1 = m * lc ** 2 + m * (l ** 2 + lc ** 2 + 2 * l * lc * jnp.cos(th2)) + 2 * I
        d2 = m * (lc ** 2 + l * lc * jnp.cos(th2)) + I
        p2 = m * lc * g * jnp.cos(th1 + th2 - math.pi / 2)
        p1 = (-m * l * lc * d2_ ** 2 * jnp.sin(th2) - 2 * m * l * lc * d2_ * d1_ * jnp.sin(th2)
              + (m * lc + m * l) * g * jnp.cos(th1 - math.pi / 2) + p2)
        dd2 = (torque + d2 / d1 * p1 - m * l * lc * d1_ ** 2 * jnp.sin(th2) - p2) / (m * lc ** 2 + I - d2 ** 2 / d1)
        dd1 = -(d2 * dd2 + p1) / d1
        return jnp.stack([d1_, d2_, dd1, dd2])

    def _dynamics(self, key, s, a):
        torque = a.astype(jnp.float32) - 1.0
        dt = 0.2
        k1 = self._dsdt(s, torque)
        k2 = self._dsdt(s + dt / 2 * k1, torque)
        k3 = self._dsdt(s + dt / 2 * k2, torque)
        k4 = self._dsdt(s + dt * k3, torque)
        s2 = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s2 = jnp.stack([_wrap(s2[0]), _wrap(s2[1]),
                        jnp.clip(s2[2], -4 * math.pi, 4 * math.pi), jnp.clip(s2[3], -9 * math.pi, 9 * math.pi)])
        term = self._height(s2) > 1.0
        return s2, jnp.where(term, 0.0, -1.0), term


# ======================================================================
class MountainCarSparseEnv(Env):
    obs_dim = 2

    def __init__(self, num_actions=3, horizon=200, potential="none"):
        self.num_actions, self.horizon = num_actions, horizon
        self.potential_name = potential
        self.throttle = jnp.linspace(-1.0, 1.0, num_actions)

    def _reset_inner(self, key):
        return jnp.stack([jax.random.uniform(key, (), minval=-0.6, maxval=-0.4), jnp.float32(0.0)])

    def _obs(self, s): return jnp.stack([s[0], s[1] * 10.0])  # velocity rescaled to O(1)

    def _phi(self, s):
        if self.potential_name == "energy":
            return (0.5 * s[1] ** 2 + 0.0025 * jnp.sin(3 * s[0]) / 3.0) / (0.0025 / 3.0)
        if self.potential_name == "deceptive_position": return s[0]
        return jnp.float32(0.0)

    def _dynamics(self, key, s, a):
        x, v = s
        v = jnp.clip(v + self.throttle[a] * 0.001 - 0.0025 * jnp.cos(3 * x), -0.07, 0.07)
        x = jnp.clip(x + v, -1.2, 0.6)
        v = jnp.where((x <= -1.2) & (v < 0), 0.0, v)
        term = x >= 0.5
        return jnp.stack([x, v]), term.astype(jnp.float32), term


# ======================================================================
class DiscretizedPendulumEnv(Env):
    obs_dim = 3

    def __init__(self, num_actions=11, horizon=200, potential="none"):
        assert num_actions in (5, 11, 21, 41, 81) or num_actions > 1
        self.num_actions, self.horizon = num_actions, horizon
        self.potential_name = potential
        self.torques = jnp.linspace(-2.0, 2.0, num_actions)

    def _reset_inner(self, key):
        k1, k2 = jax.random.split(key)
        return jnp.stack([jax.random.uniform(k1, (), minval=-math.pi, maxval=math.pi),
                          jax.random.uniform(k2, (), minval=-1.0, maxval=1.0)])

    def _obs(self, s): return jnp.stack([jnp.cos(s[0]), jnp.sin(s[0]), s[1]])
    def _phi(self, s): return jnp.cos(s[0]) if self.potential_name == "upright" else jnp.float32(0.0)

    def _dynamics(self, key, s, a):
        g, m, l, dt = 10.0, 1.0, 1.0, 0.05
        th, thd = s
        u = self.torques[a]
        cost = _wrap(th) ** 2 + 0.1 * thd ** 2 + 0.001 * u ** 2
        thd2 = jnp.clip(thd + (3 * g / (2 * l) * jnp.sin(th) + 3.0 / (m * l ** 2) * u) * dt, -8.0, 8.0)
        return jnp.stack([th + thd2 * dt, thd2]), -cost, jnp.bool_(False)


ENVS = {"bandit": ContextualBanditEnv, "uwall": UWallGridWorldEnv, "cartpole": CartPoleEnv,
        "acrobot": AcrobotEnv, "mountaincar": MountainCarSparseEnv, "pendulum": DiscretizedPendulumEnv}


def make_env(name, **kw):
    return ENVS[name](**kw)
