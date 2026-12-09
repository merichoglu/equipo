"""PyTorch Apple-AMX Pixel ConvNet (MinAtar 10x10x4) & Atari Nature-CNN (84x84x4) PPO/BiPO/SPO Trainers."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# 1. Networks (Orthogonal Init: sqrt(2) hidden, 0.01 actor, 1.0 critic)
# ======================================================================

def _ortho_init(layer: nn.Module, gain: float):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class MinAtarConvActorCritic(nn.Module):
    """Shared 2D ConvNet for 10x10x4 MinAtar observations (NCHW: [B, 4, 10, 10])."""

    def __init__(self, num_actions: int, in_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho_init(nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), math.sqrt(2.0)),
            nn.ReLU(),
            nn.Flatten(),
            _ortho_init(nn.Linear(3200, 128), math.sqrt(2.0)),
            nn.ReLU(),
        )
        self.actor = _ortho_init(nn.Linear(128, num_actions), 0.01)
        self.critic = _ortho_init(nn.Linear(128, 1), 1.0)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class NatureCNNActorCritic(nn.Module):
    """Shared 3-layer Nature-CNN for 84x84x4 grayscale Atari observations (NCHW: [B, 4, 84, 84])."""

    def __init__(self, num_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Conv2d(4, 32, kernel_size=8, stride=4), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho_init(nn.Conv2d(32, 64, kernel_size=4, stride=2), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho_init(nn.Conv2d(64, 64, kernel_size=3, stride=1), math.sqrt(2.0)),
            nn.ReLU(),
            nn.Flatten(),
            _ortho_init(nn.Linear(3136, 256), math.sqrt(2.0)),
            nn.ReLU(),
        )
        self.actor = _ortho_init(nn.Linear(256, num_actions), 0.01)
        self.critic = _ortho_init(nn.Linear(256, 1), 1.0)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


# ======================================================================
# 2. Vectorized Batched MinAtar Pixel Environments (10x10x4)
# ======================================================================

class BatchedBreakoutMinAtar:
    """Vectorized 10x10x4 Breakout environment matching BreakoutPixelJAX dynamics."""

    obs_shape = (4, 10, 10)

    def __init__(self, num_envs: int, num_actions: int = 9, horizon: int = 300, seed: int = 0):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.px = np.zeros(num_envs, dtype=np.int32)
        self.bx = np.zeros(num_envs, dtype=np.int32)
        self.by = np.zeros(num_envs, dtype=np.int32)
        self.prev_bx = np.zeros(num_envs, dtype=np.int32)
        self.prev_by = np.zeros(num_envs, dtype=np.int32)
        self.vx = np.zeros(num_envs, dtype=np.int32)
        self.vy = np.zeros(num_envs, dtype=np.int32)
        self.bricks = np.zeros((num_envs, 10, 10), dtype=np.float32)
        self.steps = np.zeros(num_envs, dtype=np.int32)
        self.ep_ret = np.zeros(num_envs, dtype=np.float32)

    def _reset_mask(self, mask: np.ndarray):
        n = int(np.sum(mask))
        if n == 0:
            return
        self.px[mask] = self.rng.integers(3, 6, size=n, dtype=np.int32)
        bx = self.rng.integers(2, 8, size=n, dtype=np.int32)
        self.bx[mask] = bx
        self.by[mask] = 5
        self.prev_bx[mask] = bx
        self.prev_by[mask] = 4
        self.vx[mask] = np.where(bx < 5, 1, -1).astype(np.int32)
        self.vy[mask] = 1
        self.bricks[mask] = 0.0
        self.bricks[mask, 1:4, :] = 1.0
        self.steps[mask] = 0
        self.ep_ret[mask] = 0.0

    def reset(self) -> np.ndarray:
        self._reset_mask(np.ones(self.num_envs, dtype=bool))
        return self._obs()

    def _obs(self) -> np.ndarray:
        grid = np.zeros((self.num_envs, 4, 10, 10), dtype=np.float32)
        idx = np.arange(self.num_envs)
        grid[idx, 0, 9, self.px] = 1.0
        grid[idx, 0, 9, np.minimum(self.px + 1, 9)] = 1.0
        grid[idx, 1, self.by, self.bx] = 1.0
        grid[idx, 2, self.prev_by, self.prev_bx] = 1.0
        grid[:, 3] = self.bricks
        return grid

    def step(self, action: np.ndarray):
        move = np.where(action == 1, -1, np.where(action == 2, 1, 0))
        self.px = np.clip(self.px + move, 0, 8)
        self.prev_bx = self.bx.copy()
        self.prev_by = self.by.copy()
        nx = self.bx + self.vx
        ny = self.by + self.vy

        self.vx = np.where(nx < 0, 1, np.where(nx > 9, -1, self.vx))
        nx = np.clip(nx, 0, 9)
        self.vy = np.where(ny < 0, 1, self.vy)
        ny = np.maximum(ny, 0)

        idx = np.arange(self.num_envs)
        in_bricks = (ny >= 0) & (ny < 9)
        hit_brick = in_bricks & (self.bricks[idx, np.clip(ny, 0, 9), nx] > 0.5)
        self.bricks[idx[hit_brick], ny[hit_brick], nx[hit_brick]] = 0.0
        self.vy = np.where(hit_brick, -self.vy, self.vy)
        r = hit_brick.astype(np.float32)

        empty = np.sum(self.bricks, axis=(1, 2)) < 0.5
        if np.any(empty):
            self.bricks[empty, 1:4, :] = 1.0

        hit_paddle = (ny == 9) & (self.vy > 0) & ((nx == self.px) | (nx == self.px + 1))
        self.vy = np.where(hit_paddle, -1, self.vy)
        self.vx = np.where(hit_paddle & (nx == self.px), -1,
                           np.where(hit_paddle & (nx == self.px + 1), 1, self.vx))
        missed = (ny == 9) & (self.vy > 0) & (~hit_paddle)

        self.bx = nx
        self.by = ny
        self.steps += 1
        self.ep_ret += r
        done = missed | (self.steps >= self.horizon)
        ep_ret_out = self.ep_ret.copy()
        if np.any(done):
            self._reset_mask(done)
        return self._obs(), r, done.astype(np.float32), ep_ret_out


class BatchedAsterixMinAtar:
    """Vectorized 10x10x4 Asterix environment matching AsterixPixelJAX dynamics."""

    obs_shape = (4, 10, 10)
    enemy_rows = np.array([1, 3, 5, 7], dtype=np.int32)
    gold_rows = np.array([2, 4, 6, 8], dtype=np.int32)

    def __init__(self, num_envs: int, num_actions: int = 15, horizon: int = 300, seed: int = 0):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.px = np.zeros(num_envs, dtype=np.int32)
        self.py = np.zeros(num_envs, dtype=np.int32)
        self.ex = np.zeros((num_envs, 4), dtype=np.int32)
        self.prev_ex = np.zeros((num_envs, 4), dtype=np.int32)
        self.ev = np.tile(np.array([1, -1, 1, -1], dtype=np.int32), (num_envs, 1))
        self.gx = np.zeros((num_envs, 4), dtype=np.int32)
        self.steps = np.zeros(num_envs, dtype=np.int32)
        self.ep_ret = np.zeros(num_envs, dtype=np.float32)

    def _reset_mask(self, mask: np.ndarray):
        n = int(np.sum(mask))
        if n == 0:
            return
        self.ex[mask] = self.rng.integers(0, 10, size=(n, 4), dtype=np.int32)
        self.prev_ex[mask] = self.ex[mask]
        self.gx[mask] = self.rng.integers(0, 10, size=(n, 4), dtype=np.int32)
        self.px[mask] = self.rng.integers(3, 7, size=n, dtype=np.int32)
        self.py[mask] = 4
        self.steps[mask] = 0
        self.ep_ret[mask] = 0.0

    def reset(self) -> np.ndarray:
        self._reset_mask(np.ones(self.num_envs, dtype=bool))
        return self._obs()

    def _obs(self) -> np.ndarray:
        grid = np.zeros((self.num_envs, 4, 10, 10), dtype=np.float32)
        idx = np.arange(self.num_envs)
        grid[idx, 0, self.py, self.px] = 1.0
        for j in range(4):
            grid[idx, 1, self.enemy_rows[j], self.ex[:, j]] = 1.0
            grid[idx, 2, self.enemy_rows[j], self.prev_ex[:, j]] = 1.0
            grid[idx, 3, self.gold_rows[j], self.gx[:, j]] = 1.0
        return grid

    def step(self, action: np.ndarray):
        dy = np.where(action == 1, -1, np.where(action == 2, 1, 0))
        dx = np.where(action == 3, -1, np.where(action == 4, 1, 0))
        self.px = np.clip(self.px + dx, 0, 9)
        self.py = np.clip(self.py + dy, 0, 9)

        move_e = (self.steps % 2) == 0
        self.prev_ex = self.ex.copy()
        self.ex = np.where(move_e[:, None], (self.ex + self.ev) % 10, self.ex)

        hit_enemy = np.any(
            (self.py[:, None] == self.enemy_rows[None, :])
            & ((self.px[:, None] == self.ex) | (self.px[:, None] == self.prev_ex)),
            axis=1,
        )
        gold_mask = (self.py[:, None] == self.gold_rows[None, :]) & (self.px[:, None] == self.gx)
        r = np.sum(gold_mask, axis=1).astype(np.float32)
        if np.any(gold_mask):
            new_gx = self.rng.integers(0, 10, size=self.gx.shape, dtype=np.int32)
            self.gx = np.where(gold_mask, new_gx, self.gx)

        self.steps += 1
        self.ep_ret += r
        done = hit_enemy | (self.steps >= self.horizon)
        ep_ret_out = self.ep_ret.copy()
        if np.any(done):
            self._reset_mask(done)
        return self._obs(), r, done.astype(np.float32), ep_ret_out


class BatchedRealMinAtar:
    """N copies of the real MinAtar package env with the same step contract as the clone envs above.

    Package defaults are kept (sticky actions 0.1, difficulty ramping, full 6-action set, no time limit).
    Envs that end are reset inside step(), and the returned obs is the first obs of the new episode.
    """

    def __init__(self, game: str, num_envs: int, seed: int):
        # Imported here so the clone-based scripts still run where minatar is not installed.
        from minatar import Environment

        self.envs = []
        for i in range(num_envs):
            env = Environment(game)
            # The constructor resets with an unseeded RNG, so seed and reset again.
            env.seed(seed * num_envs + i)
            env.reset()
            self.envs.append(env)
        self.num_actions = self.envs[0].num_actions()
        self.ep_ret = np.zeros(num_envs, dtype=np.float32)

    def _obs(self) -> np.ndarray:
        # Package state is (10, 10, C) bool, the trainer wants (N, C, 10, 10) float32.
        return np.stack([env.state().transpose(2, 0, 1) for env in self.envs]).astype(np.float32)

    def reset(self) -> np.ndarray:
        return self._obs()

    def step(self, action: np.ndarray):
        n = len(self.envs)
        r = np.zeros(n, dtype=np.float32)
        done = np.zeros(n, dtype=np.float32)
        for i in range(n):
            reward, terminal = self.envs[i].act(int(action[i]))
            r[i] = reward
            if terminal:
                done[i] = 1.0
        self.ep_ret += r
        ep_ret_out = self.ep_ret.copy()
        for i in range(n):
            if done[i] > 0.5:
                self.envs[i].reset()
                self.ep_ret[i] = 0.0
        return self._obs(), r, done, ep_ret_out


# ======================================================================
# 3. Shared PPO / BiPO / SPO Helpers (NN-Diff, GAE, Surrogates)
# ======================================================================

def compute_gae_and_targets(rew: np.ndarray, val: np.ndarray, v_last: np.ndarray,
                            done: np.ndarray, gamma: float, lam: float,
                            use_gls_bc_aprp: bool = False):
    """Vectorized GAE and truncated MC return targets on [T, N] numpy arrays."""
    T, N = rew.shape
    tgt = np.zeros((T, N), dtype=np.float32)
    ret_acc = v_last.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - done[t]
        ret_acc = rew[t] + gamma * ret_acc * nonterm
        tgt[t] = ret_acc

    val_eff = val
    v_last_eff = v_last
    if use_gls_bc_aprp:
        tau_boot = np.zeros((T, N), dtype=np.float32)
        s_next = np.ones(N, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            s_t = gamma * (1.0 - done[t]) * s_next
            tau_boot[t] = s_t
            s_next = s_t
        x0 = (1.0 - tau_boot).reshape(-1)
        y = (tgt - val).reshape(-1)
        w_raw = 1.0 / np.maximum(x0, 1.0 - gamma)
        w = w_raw / np.sum(w_raw)
        c_gls = float(np.sum(w * x0 * y) / (np.sum(w * x0 * x0) + 1e-8))
        val_eff = val + c_gls
        v_last_eff = v_last + c_gls

    adv = np.zeros((T, N), dtype=np.float32)
    gae_acc = np.zeros(N, dtype=np.float32)
    next_v = v_last_eff.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * next_v * nonterm - val_eff[t]
        gae_acc = delta + gamma * lam * nonterm * gae_acc
        adv[t] = gae_acc
        next_v = val_eff[t]
    return adv, tgt


@torch.no_grad()
def nn_diff_scale_torch(obs_flat: torch.Tensor, adv_flat: torch.Tensor, traj_ids: torch.Tensor | None = None):
    """Cross-trajectory state-paired NN-Diff scale in PyTorch, masking exact-duplicate observations."""
    B = obs_flat.shape[0]
    # float64: in float32, z_sq[i] + z_sq[j] - 2 z_i.z_j leaves exact duplicates at about 1e-3 to 0.2
    # instead of 0, so the 1e-8 duplicate mask below would miss most of them.
    x = obs_flat.reshape(B, -1).double()
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    z = (x - mean) / (std + 1e-6)
    z_sq = (z ** 2).sum(dim=-1)
    dist_sq = z_sq[:, None] + z_sq[None, :] - 2.0 * (z @ z.T)
    dist_sq = torch.where(dist_sq < 1e-8, dist_sq + 1e6, dist_sq)
    if traj_ids is not None:
        same_traj = traj_ids[:, None] == traj_ids[None, :]
        has_other = (~same_traj).any(dim=1, keepdim=True)
        dist_sq = dist_sq + torch.where(has_other & same_traj, 1e12, 0.0)
    dist_sq = dist_sq + torch.eye(B, device=x.device, dtype=x.dtype) * 1e12
    nn_idx = torch.argmin(dist_sq, dim=1)
    tau_nn = torch.sqrt(0.5 * torch.mean((adv_flat - adv_flat[nn_idx]) ** 2) + 1e-8)
    adv_scaled = (adv_flat - adv_flat.mean()) / tau_nn
    return adv_scaled, tau_nn


@torch.no_grad()
def fast_nn_diff_feat_torch(feat: torch.Tensor, adv_flat: torch.Tensor, traj_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Fast O(B^2 d_feat) cross-trajectory NN-Diff in torso feature space via exact float32 cdist."""
    B = feat.shape[0]
    x = feat.reshape(B, -1).float()
    z = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, unbiased=False, keepdim=True) + 1e-6)
    dist = torch.cdist(z, z, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    dist = torch.where(dist < 1e-5, dist + 1e6, dist)
    if traj_ids is not None:
        same_traj = traj_ids[:, None] == traj_ids[None, :]
        has_other = (~same_traj).any(dim=1, keepdim=True)
        dist = dist + torch.where(has_other & same_traj, 1e9, 0.0)
    dist = dist + torch.eye(B, device=x.device, dtype=x.dtype) * 1e9
    nn_idx = torch.argmin(dist, dim=1)
    return torch.sqrt(0.5 * torch.mean((adv_flat - adv_flat[nn_idx]) ** 2) + 1e-8)


def _kl_torch(logp_p: torch.Tensor, logp_q: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.exp(logp_p) * (logp_p - logp_q), dim=-1)


def bhattacharyya_torch(old_lp_all: torch.Tensor, lp_all: torch.Tensor) -> torch.Tensor:
    return torch.clamp(-torch.logsumexp(0.5 * old_lp_all + 0.5 * lp_all, dim=-1), min=0.0)


def policy_objective_torch(
    loss_type: str,
    ratio: torch.Tensor,
    adv: torch.Tensor,
    eps: float,
    tau: float = 1.0,
    kl_beta: float = 1.0,
    kl_old_new: torch.Tensor | None = None,
    chi2_div: torch.Tensor | None = None,
    kl_new_old: torch.Tensor | None = None,
    bhat_div: torch.Tensor | None = None,
    btrpo_beta: float = -1.0,
    beta_tr: float = 1.0,
    hinge_coef: float = 0.0,
) -> torch.Tensor:
    if loss_type == "ppo_clip":
        return torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv)
    if loss_type == "spo":
        return ratio * adv - torch.abs(adv) / (2.0 * eps) * (ratio - 1.0) ** 2
    if loss_type in ("kl_ppo", "kl_ppo_adaptive"):
        return ratio * adv - kl_beta * kl_old_new
    if loss_type == "bipo_chi2_rb":
        return ratio * adv - tau / (2.0 * eps) * chi2_div
    if loss_type == "bipo_kl_rb":
        return ratio * adv - tau / eps * kl_new_old
    if loss_type == "bppo":
        sr = torch.sqrt(torch.clamp(ratio, min=0.0))
        return torch.minimum(ratio * adv, (torch.clamp(sr, 1.0 - eps / 2.0, 1.0 + eps / 2.0) ** 2) * adv)
    if loss_type == "btrpo":
        h2 = -torch.expm1(-bhat_div)
        coef = (4.0 / eps) if btrpo_beta <= 0.0 else btrpo_beta
        return ratio * adv - coef * h2
    if loss_type == "equipo":
        return ratio * adv - (4.0 * tau / eps) * bhat_div
    if loss_type == "equipo_v2":
        hinge = torch.clamp(torch.abs(ratio - 1.0) - eps, min=0.0) ** 2
        return ratio * adv - beta_tr * (4.0 / eps) * bhat_div - (hinge_coef / eps) * hinge
    raise ValueError(f"Unknown loss_type: {loss_type}")


def schulman_kl_beta(kl_beta: float, kl_old_new: float, target: float = 0.01) -> float:
    """Adaptive KL penalty of Schulman et al. (2017), Sec. 4, on the total KL(old || new) after an update."""
    if kl_old_new > 1.5 * target:
        return min(1e4, kl_beta * 2.0)
    if kl_old_new < target / 1.5:
        return max(1e-4, kl_beta * 0.5)
    return kl_beta


# ======================================================================
# 4. Config & Core Training Loop
# ======================================================================

@dataclass(frozen=True)
class TorchPixelConfig:
    env_name: str = "breakout"             # "breakout" | "asterix" | "ALE/Boxing-v5"
    num_actions: int = 9
    loss_type: str = "ppo_clip"
    adv_norm_mode: str = "batch_norm"      # "batch_norm" | "nn_diff" | "none"
    center_adv: bool = True
    num_envs: int = 16
    rollout_len: int = 64
    num_updates: int = 200
    lr: float = 5e-4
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
    adaptive_tau_warmstart: bool = True
    target_div: float = 0.015
    dual_lr: float = 0.2
    return_rms_critic: bool = False
    use_gls_bc_aprp: bool = False
    btrpo_beta: float = -1.0
    scale_decoupled: bool = False
    hinge_coef: float = 0.0
    adapt_beta: bool = True
    use_batch_std_scale: bool = False
    use_ret_floor: bool = True


def _run_ppo_update(
    net: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: TorchPixelConfig,
    obs_t: torch.Tensor,
    act_t: torch.Tensor,
    logp_t: torch.Tensor,
    logits_t: torch.Tensor,
    adv_raw_t: torch.Tensor,
    tgt_t: torch.Tensor,
    log_tau: float,
    u_idx: int,
    sigma_ret_train: float = 1.0,
    kl_beta: float | None = None,
    scale_state: dict | None = None,
):
    B = obs_t.shape[0]
    mb = B // cfg.num_minibatches
    if kl_beta is None:
        kl_beta = cfg.kl_beta

    with torch.no_grad():
        if cfg.scale_decoupled:
            if scale_state is None:
                scale_state = dict(adv_ema=0.0, adv_inited=False, log_beta=0.0)
            if cfg.use_batch_std_scale:
                sigma_scale = float(adv_raw_t.std(unbiased=False).item()) + 1e-8
            else:
                traj_ids = torch.arange(cfg.num_envs, device=obs_t.device).repeat(cfg.rollout_len)
                feat = net.net(obs_t) if hasattr(net, "net") else obs_t
                tau_nn_val = float(fast_nn_diff_feat_torch(feat, adv_raw_t, traj_ids=traj_ids).item())
                if not scale_state["adv_inited"]:
                    if tau_nn_val > 1e-4 * sigma_ret_train:
                        scale_state["adv_ema"] = tau_nn_val
                        scale_state["adv_inited"] = True
                else:
                    scale_state["adv_ema"] = 0.95 * scale_state["adv_ema"] + 0.05 * tau_nn_val
                floor_v = (0.05 * sigma_ret_train) if cfg.use_ret_floor else 0.0
                sigma_scale = max(scale_state["adv_ema"], floor_v, 1e-8)
            adv_c = adv_raw_t - adv_raw_t.mean() if cfg.center_adv else adv_raw_t
            adv_in_all = adv_c / sigma_scale
            beta_tr = math.exp(scale_state["log_beta"]) if cfg.adapt_beta else 1.0
            tau_in = 1.0
            log_tau_curr = scale_state["log_beta"]
            tau_curr = beta_tr
            tau_nn_val = sigma_scale
        else:
            if cfg.adv_norm_mode == "batch_norm":
                adv_t = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
                tau_nn_val = 0.0
            elif cfg.adv_norm_mode == "nn_diff":
                traj_ids = torch.arange(cfg.num_envs, device=obs_t.device).repeat(cfg.rollout_len)
                adv_t, tau_nn_t = nn_diff_scale_torch(obs_t, adv_raw_t, traj_ids=traj_ids)
                tau_nn_val = float(tau_nn_t.item())
            elif cfg.adv_norm_mode == "none":
                adv_t = adv_raw_t - adv_raw_t.mean() if cfg.center_adv else adv_raw_t
                tau_nn_val = 0.0
            else:
                raise ValueError(f"Unknown adv_norm_mode: {cfg.adv_norm_mode}")

            if cfg.adaptive_tau and cfg.adaptive_tau_warmstart and u_idx == 0:
                traj_ids = torch.arange(cfg.num_envs, device=obs_t.device).repeat(cfg.rollout_len)
                _, tau_nn_w = nn_diff_scale_torch(obs_t, adv_raw_t, traj_ids=traj_ids)
                adv_rms = max(float(tau_nn_w.item()), 1e-6)
                log_tau_curr = math.log(cfg.tau * adv_rms)
            else:
                log_tau_curr = log_tau
            tau_curr = math.exp(log_tau_curr)
            adv_in_all = adv_t / tau_curr if cfg.adaptive_tau else adv_t
            tau_in = 1.0 if cfg.adaptive_tau else cfg.tau
            beta_tr = 1.0
    tgt_norm_all = tgt_t / sigma_ret_train

    early_stopped = False
    for _ in range(cfg.actor_epochs):
        perm = torch.randperm(B, device=obs_t.device)
        for start in range(0, B, mb):
            idx = perm[start : start + mb]
            b_obs = obs_t[idx]
            b_act = act_t[idx]
            b_logp = logp_t[idx]
            b_old_logits = logits_t[idx]
            b_adv = adv_in_all[idx]
            b_tgt = tgt_norm_all[idx]

            logits, val = net(b_obs)
            lp_all = F.log_softmax(logits, dim=-1)
            lp = lp_all.gather(1, b_act[:, None]).squeeze(1)
            ratio = torch.exp(lp - b_logp)
            old_lp_all = F.log_softmax(b_old_logits, dim=-1)
            pi_old = torch.exp(old_lp_all)
            all_r = torch.exp(lp_all - old_lp_all)
            kl_on = _kl_torch(old_lp_all, lp_all)
            chi2_div = torch.sum(pi_old * (all_r - 1.0) ** 2, dim=-1)
            kl_no = _kl_torch(lp_all, old_lp_all)
            bhat_div = bhattacharyya_torch(old_lp_all, lp_all)

            if cfg.target_kl > 0.0 and float(kl_no.mean().item()) > 1.5 * cfg.target_kl:
                early_stopped = True
                break

            obj = policy_objective_torch(
                cfg.loss_type, ratio, b_adv, cfg.clip_eps, tau_in, kl_beta, kl_on, chi2_div, kl_no,
                bhat_div=bhat_div, btrpo_beta=cfg.btrpo_beta, beta_tr=beta_tr, hinge_coef=cfg.hinge_coef,
            )
            ent = -torch.sum(torch.exp(lp_all) * lp_all, dim=-1)
            vf_loss = 0.5 * torch.mean((val - b_tgt) ** 2)
            loss = -obj.mean() + cfg.vf_coef * vf_loss - cfg.ent_coef * ent.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimizer.step()
        if early_stopped:
            break

    with torch.no_grad():
        logits_end, val_end = net(obs_t)
        lp_all = F.log_softmax(logits_end, dim=-1)
        lp = lp_all.gather(1, act_t[:, None]).squeeze(1)
        ratio = torch.exp(lp - logp_t)
        old_lp = F.log_softmax(logits_t, dim=-1)
        exact_kl_v = float(_kl_torch(lp_all, old_lp).mean().item())
        kl_old_new_v = float(_kl_torch(old_lp, lp_all).mean().item())
        chi2_v = float(torch.sum(torch.exp(old_lp) * (torch.exp(lp_all - old_lp) - 1.0) ** 2, dim=-1).mean().item())
        db_v = float(bhattacharyya_torch(old_lp, lp_all).mean().item())
        ent_v = float((-torch.sum(torch.exp(lp_all) * lp_all, dim=-1)).mean().item())
        critic_mse = float(torch.mean((val_end * sigma_ret_train - tgt_t) ** 2).item())
        max_ratio = float(ratio.max().item())

        if cfg.scale_decoupled:
            div_val = 4.0 * db_v
            if cfg.adapt_beta and div_val > 1e-6:
                step = max(-0.5, min(0.5, cfg.dual_lr * math.log(max(1e-3, div_val / cfg.target_div))))
                scale_state["log_beta"] = max(math.log(0.05), min(math.log(50.0), scale_state["log_beta"] + step))
            log_tau_n = scale_state["log_beta"]
        elif cfg.adaptive_tau:
            if cfg.loss_type == "bipo_chi2_rb":
                div_val = 0.5 * chi2_v
            elif cfg.loss_type == "equipo":
                div_val = 4.0 * db_v
            else:
                div_val = exact_kl_v
            log_tau_n = max(-10.0, min(10.0, log_tau_curr + cfg.dual_lr * (div_val / cfg.target_div - 1.0)))
        else:
            log_tau_n = log_tau_curr

    metrics = dict(
        exact_kl=exact_kl_v,
        kl_old_new=kl_old_new_v,
        max_ratio=max_ratio,
        policy_entropy=ent_v,
        critic_mse=critic_mse,
        tau_nn=tau_nn_val,
        mean_tau=tau_curr,
    )
    return log_tau_n, metrics


def train_minatar_torch_single_seed(cfg: TorchPixelConfig, seed: int, env=None) -> dict:
    """Train one seed on vectorized MinAtar. Without env, uses the in-repo clone (Breakout K=9 or Asterix K=15)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    if env is None:
        if cfg.env_name == "breakout":
            env = BatchedBreakoutMinAtar(cfg.num_envs, num_actions=cfg.num_actions, seed=seed)
        elif cfg.env_name == "asterix":
            env = BatchedAsterixMinAtar(cfg.num_envs, num_actions=cfg.num_actions, seed=seed)
        else:
            raise ValueError(f"Unknown MinAtar env_name: {cfg.env_name}")

    N, T = cfg.num_envs, cfg.rollout_len
    B = N * T
    assert B % cfg.num_minibatches == 0

    obs_np = env.reset()
    C = obs_np.shape[1]
    net = MinAtarConvActorCritic(cfg.num_actions, in_channels=C)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    obs_buf = np.zeros((T, N, C, 10, 10), dtype=np.float32)
    act_buf = np.zeros((T, N), dtype=np.int64)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    logits_buf = np.zeros((T, N, cfg.num_actions), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)

    hist = {k: [] for k in ("mean_true_episode_return", "exact_kl", "kl_old_new", "max_ratio",
                             "policy_entropy", "critic_mse", "tau_nn", "mean_tau")}
    hist["episodes_per_update"] = []
    hist["episode_returns"] = []
    last_ret = 0.0
    log_tau = math.log(cfg.tau)
    ret_var = 1.0
    kl_beta = cfg.kl_beta
    scale_state = dict(adv_ema=0.0, adv_inited=False, log_beta=0.0)
    t_after_first = t0

    for u_idx in range(cfg.num_updates):
        sigma_ret = (0.0 if u_idx == 0 else math.sqrt(ret_var + 1e-8)) if cfg.return_rms_critic else 1.0
        completed = []
        with torch.no_grad():
            for t in range(T):
                obs_buf[t] = obs_np
                logits_t, val_t = net(torch.from_numpy(obs_np))
                dist = torch.distributions.Categorical(logits=logits_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t)

                act_np = act_t.numpy()
                act_buf[t] = act_np
                logp_buf[t] = logp_t.numpy()
                logits_buf[t] = logits_t.numpy()
                val_buf[t] = val_t.numpy() * sigma_ret

                obs_np, rew, done, ep_ret = env.step(act_np)
                rew_buf[t] = rew
                done_buf[t] = done
                if np.any(done > 0.5):
                    for idx in np.where(done > 0.5)[0]:
                        completed.append(float(ep_ret[idx]))

            _, v_last_t = net(torch.from_numpy(obs_np))
            v_last = v_last_t.numpy() * sigma_ret

        if completed:
            last_ret = float(np.mean(completed))

        adv_np, tgt_np = compute_gae_and_targets(
            rew_buf, val_buf, v_last, done_buf, cfg.gamma, cfg.lam, use_gls_bc_aprp=cfg.use_gls_bc_aprp
        )
        batch_ret_sq = float(np.mean(tgt_np ** 2))
        ret_var = batch_ret_sq if u_idx == 0 else (0.99 * ret_var + 0.01 * batch_ret_sq)
        sigma_ret_train = math.sqrt(ret_var + 1e-8) if cfg.return_rms_critic else 1.0
        log_tau, m = _run_ppo_update(
            net, optimizer, cfg,
            torch.from_numpy(obs_buf.reshape(B, C, 10, 10)),
            torch.from_numpy(act_buf.reshape(B)),
            torch.from_numpy(logp_buf.reshape(B)),
            torch.from_numpy(logits_buf.reshape(B, cfg.num_actions)),
            torch.from_numpy(adv_np.reshape(B)),
            torch.from_numpy(tgt_np.reshape(B)),
            log_tau, u_idx, sigma_ret_train=sigma_ret_train, kl_beta=kl_beta, scale_state=scale_state,
        )
        if cfg.loss_type == "kl_ppo_adaptive":
            kl_beta = schulman_kl_beta(kl_beta, m["kl_old_new"])
        hist["mean_true_episode_return"].append(last_ret)
        hist["episodes_per_update"].append(len(completed))
        hist["episode_returns"].extend(completed)
        for k, v in m.items():
            hist[k].append(v)
        if u_idx == 0:
            t_after_first = time.time()

    hist["wall_time_s"] = time.time() - t0
    # Excludes setup and the first update, so short smoke runs project well to the full budget.
    hist["sec_per_update"] = (time.time() - t_after_first) / max(1, cfg.num_updates - 1)
    return hist


# ======================================================================
# 5. Pixel Atari 84x84x4 Nature-CNN Trainer (Persistent AsyncVectorEnv)
# ======================================================================

def make_atari_pixel84_env(env_id: str = "ALE/Boxing-v5", num_envs: int = 16, seed: int = 0, use_async: bool = False):
    """Create a vector env with standard 84x84x4 grayscale Atari preprocessing.

    AtariPreprocessing gives up to 30 no-op starts, frame skip 4 with a max over the last two frames,
    and an 84x84 grayscale resize. There are no sticky actions, no life-loss terminals and no FIRE reset.
    SAME_STEP autoreset returns the first obs of the new episode at the step that ends an episode,
    so no fake transition enters the rollout (the NEXT_STEP default adds one per episode end).
    """
    import ale_py
    gym.register_envs(ale_py)

    def _make(rank: int):
        def _thunk():
            import ale_py as _ale
            gym.register_envs(_ale)
            env = gym.make(env_id, frameskip=1, repeat_action_probability=0.0)
            env = gym.wrappers.AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84)
            env = gym.wrappers.FrameStackObservation(env, 4)
            return env
        return _thunk

    thunks = [_make(i) for i in range(num_envs)]
    if not use_async:
        return gym.vector.SyncVectorEnv(thunks, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    try:
        return gym.vector.AsyncVectorEnv(thunks, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    except Exception:
        return gym.vector.SyncVectorEnv(thunks, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def train_atari_torch_single_seed(cfg: TorchPixelConfig, seed: int, envs=None) -> dict:
    """Train one seed on 84x84x4 grayscale pixel Atari using NatureCNNActorCritic (on the GPU when there is one)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    owns_env = envs is None
    if owns_env:
        envs = make_atari_pixel84_env(cfg.env_name, cfg.num_envs, seed=seed)

    K = int(envs.single_action_space.n)
    cfg_run = cfg if cfg.num_actions == K else TorchPixelConfig(**{**cfg.__dict__, "num_actions": K})
    N, T = cfg_run.num_envs, cfg_run.rollout_len
    B = N * T
    assert B % cfg_run.num_minibatches == 0

    net = NatureCNNActorCritic(K).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg_run.lr, eps=1e-5)

    # Env i of run seed s gets seed s*N + i, so different run seeds never share env RNG streams.
    raw_obs, _ = envs.reset(seed=[seed * N + i for i in range(N)])  # (N, 4, 84, 84) uint8

    # Frames stay uint8 on the host and are scaled on the device. One pinned staging buffer and one
    # device-to-host copy per step, because the DGX Spark is very slow at many small pageable copies.
    obs_stage = torch.zeros((N, 4, 84, 84), dtype=torch.uint8, pin_memory=(device.type == "cuda"))
    obs_buf = np.zeros((T, N, 4, 84, 84), dtype=np.uint8)
    act_buf = np.zeros((T, N), dtype=np.int64)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    logits_buf = np.zeros((T, N, K), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)

    hist = {k: [] for k in ("mean_true_episode_return", "exact_kl", "kl_old_new", "max_ratio",
                             "policy_entropy", "critic_mse", "tau_nn", "mean_tau")}
    hist["episodes_per_update"] = []
    hist["episode_returns"] = []
    ep_returns = np.zeros(N, dtype=np.float64)
    all_completed = []
    last_ret = 0.0
    log_tau = math.log(cfg_run.tau)
    ret_var = 1.0
    kl_beta = cfg_run.kl_beta
    scale_state = dict(adv_ema=0.0, adv_inited=False, log_beta=0.0)
    t_after_first = t0

    for u_idx in range(cfg_run.num_updates):
        sigma_ret = (0.0 if u_idx == 0 else math.sqrt(ret_var + 1e-8)) if cfg_run.return_rms_critic else 1.0
        completed = []
        with torch.no_grad():
            for t in range(T):
                obs_buf[t] = raw_obs
                obs_stage.numpy()[:] = raw_obs
                x = obs_stage.to(device, non_blocking=True).float() * (1.0 / 255.0)
                logits_t, val_t = net(x)
                dist = torch.distributions.Categorical(logits=logits_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t)

                # This .cpu() also waits for the staging copy, so obs_stage is free to overwrite next step.
                out = torch.cat([act_t.float()[:, None], logp_t[:, None], val_t[:, None], logits_t], dim=1).cpu().numpy()
                act_np = out[:, 0].astype(np.int64)
                act_buf[t] = act_np
                logp_buf[t] = out[:, 1]
                val_buf[t] = out[:, 2] * sigma_ret
                logits_buf[t] = out[:, 3:]

                next_raw, raw_r, term, trunc, _ = envs.step(act_np)
                done = np.logical_or(term, trunc)
                rew_buf[t] = np.sign(raw_r).astype(np.float32)
                done_buf[t] = done.astype(np.float32)

                ep_returns += raw_r
                if np.any(done):
                    for idx in np.where(done)[0]:
                        val_ret = float(ep_returns[idx])
                        completed.append(val_ret)
                        all_completed.append(val_ret)
                        ep_returns[idx] = 0.0
                raw_obs = next_raw

            x = torch.from_numpy(raw_obs).to(device).float() * (1.0 / 255.0)
            _, v_last_t = net(x)
            v_last = v_last_t.cpu().numpy() * sigma_ret

        if completed:
            last_ret = float(np.mean(completed))

        adv_np, tgt_np = compute_gae_and_targets(
            rew_buf, val_buf, v_last, done_buf, cfg_run.gamma, cfg_run.lam, use_gls_bc_aprp=cfg_run.use_gls_bc_aprp
        )
        batch_ret_sq = float(np.mean(tgt_np ** 2))
        ret_var = batch_ret_sq if u_idx == 0 else (0.99 * ret_var + 0.01 * batch_ret_sq)
        sigma_ret_train = math.sqrt(ret_var + 1e-8) if cfg_run.return_rms_critic else 1.0
        log_tau, m = _run_ppo_update(
            net, optimizer, cfg_run,
            torch.from_numpy(obs_buf.reshape(B, 4, 84, 84)).to(device).float() * (1.0 / 255.0),
            torch.from_numpy(act_buf.reshape(B)).to(device),
            torch.from_numpy(logp_buf.reshape(B)).to(device),
            torch.from_numpy(logits_buf.reshape(B, K)).to(device),
            torch.from_numpy(adv_np.reshape(B)).to(device),
            torch.from_numpy(tgt_np.reshape(B)).to(device),
            log_tau, u_idx, sigma_ret_train=sigma_ret_train, kl_beta=kl_beta, scale_state=scale_state,
        )
        if cfg_run.loss_type == "kl_ppo_adaptive":
            kl_beta = schulman_kl_beta(kl_beta, m["kl_old_new"])
        hist["mean_true_episode_return"].append(last_ret)
        hist["episodes_per_update"].append(len(completed))
        hist["episode_returns"].extend(completed)
        for k, v in m.items():
            hist[k].append(v)
        if u_idx == 0:
            t_after_first = time.time()

    if owns_env:
        envs.close()
    hist["num_completed_episodes"] = len(all_completed)
    hist["wall_time_s"] = time.time() - t0
    hist["sec_per_update"] = (time.time() - t_after_first) / max(1, cfg_run.num_updates - 1)
    return hist
