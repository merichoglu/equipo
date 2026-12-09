"""DGX benchmark grid: MuJoCo-v5, dm_control, real MinAtar and Atari.

One task is one (suite, env, method, seed). Each task writes its own file,
results/dgx_final/<suite>/<env>/<method>/seed<k>.json, so parallel workers never share a file.
Smoke runs write to results/dgx_smoke/ instead.

  --list-tasks [--smoke]                               print one argument line per task, in queue order
  --suite S --env E --method M --seed K [--smoke]      run one task (skipped if its file already exists)
  --summary [--smoke] [--workers N]                    check completeness, write summary.json, and in
                                                       smoke mode project the full-run wall time
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.torch_pixel_ppo import (  # noqa: E402
    BatchedRealMinAtar,
    TorchPixelConfig,
    schulman_kl_beta,
    train_atari_torch_single_seed,
    train_minatar_torch_single_seed,
)

# Updates per seed. MuJoCo and DMC: 1M env steps / (8 envs x 256). MinAtar: 5M agent steps / (16 x 64).
# Atari: 10M frames = 2.5M agent steps at frame skip 4, / (16 x 64).
FULL_UPDATES = {"mujoco": 488, "dmc": 488, "minatar": 4882, "atari": 2441}
# Smoke keeps the full batch shapes so its per-update time carries over to the full run.
# 10 continuous updates = 2560 steps per env, enough to cross the 1000-step time limit twice.
# 40 MinAtar updates = 2560 steps per env, enough to finish one 2500-step Freeway episode.
SMOKE_UPDATES = {"mujoco": 10, "dmc": 10, "minatar": 40, "atari": 30}
BATCH_SHAPE = {"mujoco": (8, 256), "dmc": (8, 256), "minatar": (16, 64), "atari": (16, 64)}

MUJOCO_ENVS = ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5", "Swimmer-v5"]
DMC_ENVS = ["walker-walk", "cheetah-run", "quadruped-walk"]
MINATAR_TIER_A = ["breakout", "asterix"]
MINATAR_TIER_B = ["seaquest", "space_invaders", "freeway"]
ATARI_ENVS = ["ALE/Breakout-v5", "ALE/Pong-v5", "ALE/Boxing-v5"]

CONT_METHODS = {
    "ppo_clip": dict(loss_type="ppo_clip", ret_rms=False),
    # Reference row configured like CleanRL ppo_continuous_action, to anchor PPO-Clip against published numbers.
    "ppo_clip_cleanrl": dict(loss_type="ppo_clip", ret_rms=False, cleanrl=True),
    "ppo_clip_ret_rms": dict(loss_type="ppo_clip", ret_rms=True),
    "ppo_clip_klstop_ret_rms": dict(loss_type="ppo_clip", ret_rms=True, target_kl=0.015),
    "kl_ppo_adaptive_ret_rms": dict(loss_type="kl_ppo_adaptive", ret_rms=True),
    "spo_ret_rms": dict(loss_type="spo", ret_rms=True),
    "bppo_ret_rms": dict(loss_type="bppo", ret_rms=True),
    "btrpo_005_ret_rms": dict(loss_type="btrpo", btrpo_beta=0.05, ret_rms=True),
    "equipo": dict(loss_type="equipo", ret_rms=True, adaptive_tau=True, use_gls=True),
    "equipo_kl": dict(loss_type="bipo_kl_rb", ret_rms=True, adaptive_tau=True, use_gls=True),
    "equipo_h2": dict(loss_type="equipo_h2", ret_rms=True, adaptive_tau=True, use_gls=True),
    # Fixed EQUIPO: scale-decoupled adv norm + bounded symmetric beta_TR (d_eff=1) + decoupled ratio hinge.
    "equipo_v2": dict(loss_type="equipo_v2", ret_rms=True, scale_decoupled=True, use_gls=True, hinge_coef=1.0),
    "equipo_v2_kl": dict(loss_type="equipo_v2_kl", ret_rms=True, scale_decoupled=True, use_gls=True, hinge_coef=1.0),
    "equipo_v2_h2": dict(loss_type="equipo_v2_h2", ret_rms=True, scale_decoupled=True, use_gls=True, hinge_coef=1.0),
}
DMC_METHODS = ["ppo_clip_ret_rms", "kl_ppo_adaptive_ret_rms", "bppo_ret_rms", "btrpo_005_ret_rms",
               "equipo", "equipo_kl", "equipo_h2", "equipo_v2", "equipo_v2_kl", "equipo_v2_h2"]
# Extra seeds 10-19 in tier C go to the comparisons the paper leans on most.
CONT_TIER_C_METHODS = ["equipo", "equipo_kl", "equipo_h2", "equipo_v2", "equipo_v2_kl", "equipo_v2_h2",
                       "ppo_clip_cleanrl", "ppo_clip_ret_rms", "kl_ppo_adaptive_ret_rms"]

PIXEL_METHODS = {
    "ppo_clip": dict(loss_type="ppo_clip", adv_norm_mode="batch_norm"),
    "ppo_clip_ret_rms": dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", return_rms_critic=True),
    "ppo_clip_klstop_ret_rms": dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", return_rms_critic=True, target_kl=0.015),
    "kl_ppo_adaptive_ret_rms": dict(loss_type="kl_ppo_adaptive", adv_norm_mode="batch_norm", return_rms_critic=True),
    "spo_ret_rms": dict(loss_type="spo", adv_norm_mode="batch_norm", return_rms_critic=True),
    "bppo_ret_rms": dict(loss_type="bppo", adv_norm_mode="batch_norm", return_rms_critic=True),
    "btrpo_005_ret_rms": dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm", return_rms_critic=True),
    "equipo": dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True,
                   use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2),
    "equipo_v2": dict(loss_type="equipo_v2", adv_norm_mode="none", center_adv=True, return_rms_critic=True,
                      use_gls_bc_aprp=True, scale_decoupled=True, hinge_coef=1.0, dual_lr=0.2),
}

# Longer runs start first within each seed, so the queue packs well.
SUITE_ORDER = {"atari": 0, "minatar": 1, "dmc": 2, "mujoco": 3}


def iqm_ci(vals, n_boot: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return dict(iqm=float("nan"), ci_low=float("nan"), ci_high=float("nan"), mean=float("nan"), n_finite=0)

    def _iqm(x):
        s = np.sort(x)
        lo, hi = int(np.floor(0.25 * len(s))), int(np.ceil(0.75 * len(s)))
        return float(np.mean(s[lo : max(lo + 1, hi)]))

    rng = np.random.default_rng(seed)
    boots = np.array([_iqm(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return dict(
        iqm=_iqm(arr),
        ci_low=float(np.percentile(boots, 2.5)),
        ci_high=float(np.percentile(boots, 97.5)),
        mean=float(np.mean(arr)),
        n_finite=n,
    )


# ----------------------------------------------------------------------
# PyTorch Gaussian Actor-Critic & Divergences (MuJoCo-v5 & dm_control)
# ----------------------------------------------------------------------
def _ortho(layer: nn.Module, gain: float):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class GaussianAC(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), math.sqrt(2.0)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), math.sqrt(2.0)), nn.Tanh(),
            _ortho(nn.Linear(hidden, act_dim), 0.01),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.critic = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), math.sqrt(2.0)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), math.sqrt(2.0)), nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )

    def get_dist_val(self, x: torch.Tensor):
        mu = self.actor(x)
        ls = torch.clamp(self.log_std, -5.0, 2.0).expand_as(mu)
        v = self.critic(x).squeeze(-1)
        return mu, ls, v


def _gauss_logp(act: torch.Tensor, mu: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    std = torch.exp(ls)
    return (-0.5 * (((act - mu) / (std + 1e-8)) ** 2 + 2.0 * ls + math.log(2.0 * math.pi))).sum(dim=-1)


def _gauss_kl(mu_p, ls_p, mu_q, ls_q) -> torch.Tensor:
    vp, vq = torch.exp(2.0 * ls_p), torch.exp(2.0 * ls_q)
    return 0.5 * ((vp + (mu_p - mu_q) ** 2) / (vq + 1e-12) - 1.0 + 2.0 * (ls_q - ls_p)).sum(dim=-1)


def _gauss_db(mu1, ls1, mu0, ls0) -> torch.Tensor:
    v1, v0 = torch.exp(2.0 * ls1), torch.exp(2.0 * ls0)
    mean_t = ((mu1 - mu0) ** 2) / (4.0 * (v1 + v0) + 1e-12)
    scale_t = 0.5 * (torch.logaddexp(2.0 * ls1, 2.0 * ls0) - math.log(2.0) - ls1 - ls0)
    return torch.clamp((mean_t + scale_t).sum(dim=-1), min=0.0)


@torch.no_grad()
def _cross_traj_nn_diff(obs_t: torch.Tensor, adv_t: torch.Tensor, traj_ids: torch.Tensor) -> torch.Tensor:
    B = obs_t.shape[0]
    z = (obs_t - obs_t.mean(0, keepdim=True)) / (obs_t.std(0, unbiased=False, keepdim=True) + 1e-6)
    z_sq = (z ** 2).sum(-1)
    dist_sq = z_sq[:, None] + z_sq[None, :] - 2.0 * (z @ z.T)
    same = traj_ids[:, None] == traj_ids[None, :]
    has_other = (~same).any(1, keepdim=True)
    dist_sq = dist_sq + torch.where(has_other & same, 1e9, 0.0) + torch.eye(B, device=obs_t.device) * 1e9
    nn_idx = torch.argmin(dist_sq, dim=1)
    return torch.sqrt(0.5 * torch.mean((adv_t - adv_t[nn_idx]) ** 2) + 1e-8)


def _cont_obj(loss_type, ratio, adv, eps, tau, kl_beta, kl_on, kl_no, db_div,
              btrpo_beta=-1.0, beta_tr=1.0, hinge_coef=0.0):
    if loss_type == "ppo_clip":
        return torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv)
    if loss_type == "spo":
        return ratio * adv - torch.abs(adv) / (2.0 * eps) * (ratio - 1.0) ** 2
    if loss_type in ("kl_ppo", "kl_ppo_adaptive"):
        return ratio * adv - kl_beta * kl_on
    if loss_type == "bipo_kl_rb":
        return ratio * adv - tau / eps * kl_no
    if loss_type == "bppo":
        sr = torch.sqrt(torch.clamp(ratio, min=0.0))
        return torch.minimum(ratio * adv, (torch.clamp(sr, 1.0 - eps / 2.0, 1.0 + eps / 2.0) ** 2) * adv)
    if loss_type == "btrpo":
        h2 = -torch.expm1(-db_div)
        coef = (4.0 / eps) if btrpo_beta <= 0.0 else btrpo_beta
        return ratio * adv - coef * h2
    if loss_type == "equipo":
        return ratio * adv - (4.0 * tau / eps) * db_div
    if loss_type == "equipo_h2":
        # EQUIPO with the squared Hellinger distance H^2 = 1 - exp(-D_B) in place of D_B.
        return ratio * adv - (4.0 * tau / eps) * (-torch.expm1(-db_div))
    if loss_type == "equipo_v2":
        hinge = torch.clamp(torch.abs(ratio - 1.0) - eps, min=0.0) ** 2
        return ratio * adv - beta_tr * (4.0 / eps) * db_div - (hinge_coef / eps) * hinge
    if loss_type == "equipo_v2_kl":
        hinge = torch.clamp(torch.abs(ratio - 1.0) - eps, min=0.0) ** 2
        return ratio * adv - beta_tr * (1.0 / eps) * kl_no - (hinge_coef / eps) * hinge
    if loss_type == "equipo_v2_h2":
        hinge = torch.clamp(torch.abs(ratio - 1.0) - eps, min=0.0) ** 2
        return ratio * adv - beta_tr * (4.0 / eps) * (-torch.expm1(-db_div)) - (hinge_coef / eps) * hinge
    raise ValueError(loss_type)


def _compute_gae_gls(rew, val, v_last, done, gamma, lam, use_gls: bool, valid):
    T, N = rew.shape
    tgt = np.zeros((T, N), dtype=np.float32)
    ret_acc = v_last.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        ret_acc = rew[t] + gamma * ret_acc * (1.0 - done[t])
        tgt[t] = ret_acc

    v_eff, v_last_eff = val, v_last
    if use_gls:
        # GLS-BC-APRP with Phi = 0: fit the constant critic offset c, as the pixel trainer does.
        kappa_boot = np.zeros((T, N), dtype=np.float32)
        s_next = np.ones(N, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            s_t = gamma * (1.0 - done[t]) * s_next
            kappa_boot[t] = s_t
            s_next = s_t
        x0 = (1.0 - kappa_boot).reshape(-1)
        u = (tgt - val).reshape(-1)
        # Masked autoreset steps get zero weight.
        w_raw = valid.reshape(-1) / np.maximum(x0, 1.0 - gamma)
        w = w_raw / np.sum(w_raw)
        c_gls = float(np.sum(w * x0 * u) / (np.sum(w * x0 * x0) + 1e-8))
        v_eff = val + c_gls
        v_last_eff = v_last + c_gls

    adv = np.zeros((T, N), dtype=np.float32)
    acc = np.zeros(N, dtype=np.float32)
    nv = v_last_eff.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        nt = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nt - v_eff[t]
        acc = delta + gamma * lam * nt * acc
        adv[t] = acc
        nv = v_eff[t]
    return adv, tgt


class DMCGymWrapper(gym.Env):
    def __init__(self, domain: str, task: str, seed: int):
        from dm_control import suite as dmc_suite

        self._env = dmc_suite.load(domain, task, task_kwargs={"random": seed})
        obs_spec = self._env.observation_spec()
        obs_dim = sum(int(np.prod(v.shape)) for v in obs_spec.values())
        act_spec = self._env.action_spec()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(act_spec.minimum.astype(np.float32), act_spec.maximum.astype(np.float32), dtype=np.float32)

    def _flat(self, ts):
        return np.concatenate([np.asarray(v, np.float32).ravel() for v in ts.observation.values()])

    def reset(self, seed=None, options=None):
        return self._flat(self._env.reset()), {}

    def step(self, action):
        ts = self._env.step(action)
        # The 1000-step time limit ends with discount 1 (truncation). Only discount 0 is a true terminal.
        # Training treats both as episode ends, as before. The split only feeds the num_term/num_trunc counts.
        terminated = bool(ts.last() and ts.discount == 0.0)
        truncated = bool(ts.last() and not terminated)
        return self._flat(ts), float(ts.reward or 0.0), terminated, truncated, {}


def _make_cont_env_fn(suite: str, env_id: str):
    if suite == "mujoco":
        return lambda env_seed: (lambda: gym.make(env_id))
    domain, task = env_id.split("-")
    return lambda env_seed: (lambda: DMCGymWrapper(domain, task, env_seed))


def run_continuous_seed(make_env, loss_type: str, seed: int, num_updates: int, num_envs: int = 8, rollout_len: int = 256,
                        ret_rms: bool = True, adaptive_tau: bool = False, use_gls: bool = False,
                        target_kl: float = 0.0, btrpo_beta: float = -1.0, cleanrl: bool = False,
                        scale_decoupled: bool = False, hinge_coef: float = 0.0,
                        adapt_beta: bool = True, use_batch_std_scale: bool = False,
                        use_ret_floor: bool = True) -> dict:
    # The 64x64 MLP sees 8 rows per env step. On the GPU the per-step host-device copies would dominate.
    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Env i of run seed s gets seed s*num_envs + i, so different run seeds never share env RNG streams.
    env_seeds = [seed * num_envs + i for i in range(num_envs)]
    envs = gym.vector.SyncVectorEnv([make_env(s) for s in env_seeds])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs = gym.wrappers.vector.NormalizeObservation(envs)
    if cleanrl:
        # CleanRL wrappers. RecordEpisodeStatistics sits below them, so logged returns stay raw.
        envs = gym.wrappers.vector.TransformObservation(envs, lambda o: np.clip(o, -10.0, 10.0))
        envs = gym.wrappers.vector.NormalizeReward(envs, gamma=0.99)
        envs = gym.wrappers.vector.ClipReward(envs, -10.0, 10.0)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))
    act_lo = torch.tensor(envs.single_action_space.low, device=device, dtype=torch.float32)
    act_hi = torch.tensor(envs.single_action_space.high, device=device, dtype=torch.float32)

    net = GaussianAC(obs_dim, act_dim, hidden=64).to(device)
    lr0 = 3e-4
    opt = torch.optim.Adam(net.parameters(), lr=lr0, eps=1e-5)

    B = num_envs * rollout_len
    num_minibatches = 32 if cleanrl else 8
    gamma, lam, eps = 0.99, 0.95, 0.2
    ret_var, log_tau, kl_beta, last_ret = 1.0, 0.0, 1.0, 0.0
    adv_ema, adv_inited, log_beta = 0.0, False, 0.0
    deff = float(act_dim)

    obs, _ = envs.reset(seed=env_seeds)
    # Gymnasium's default NEXT_STEP autoreset spends the step after an episode end on the reset:
    # the action is ignored and the reward is 0. Those rows are masked out of training below.
    prev_done = np.zeros(num_envs, dtype=bool)
    rets, eps_per_update, clip_fracs, offset_ratios = [], [], [], []
    num_masked = num_term = num_trunc = 0
    t0 = time.time()
    t_after_first = t0

    for u_idx in range(num_updates):
        if cleanrl:
            for g in opt.param_groups:
                g["lr"] = lr0 * (1.0 - u_idx / num_updates)
        sigma_ret = (0.0 if u_idx == 0 else math.sqrt(ret_var + 1e-8)) if ret_rms else 1.0
        obs_b = np.zeros((rollout_len, num_envs, obs_dim), dtype=np.float32)
        act_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        lp_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        mu_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        ls_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        rew_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        val_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        done_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        valid_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        ep_rets = []

        for t in range(rollout_len):
            obs_b[t] = obs
            valid_b[t] = (~prev_done).astype(np.float32)
            with torch.no_grad():
                mu, ls, v_raw = net.get_dist_val(torch.tensor(obs, device=device, dtype=torch.float32))
                act = mu + torch.exp(ls) * torch.randn_like(mu)
                lp = _gauss_logp(act, mu, ls)
                act_clip = torch.clamp(act, act_lo, act_hi).cpu().numpy()
            act_b[t] = act.cpu().numpy()
            lp_b[t] = lp.cpu().numpy()
            mu_b[t] = mu.cpu().numpy()
            ls_b[t] = ls.cpu().numpy()
            val_b[t] = v_raw.cpu().numpy() * sigma_ret

            nobs, rew, term, trunc, info = envs.step(act_clip)
            done = np.logical_or(term, trunc)
            rew_b[t] = rew
            done_b[t] = done.astype(np.float32)
            num_term += int(np.sum(term))
            num_trunc += int(np.sum(np.logical_and(trunc, np.logical_not(term))))
            if "episode" in info and "_episode" in info:
                for k_i, flag in enumerate(info["_episode"]):
                    if flag:
                        ep_rets.append(float(info["episode"]["r"][k_i]))
            prev_done = done
            obs = nobs

        with torch.no_grad():
            _, _, v_last_raw = net.get_dist_val(torch.tensor(obs, device=device, dtype=torch.float32))
            v_last = v_last_raw.cpu().numpy() * sigma_ret

        # A masked row never leaks into the rows before it, because the row before it has done=1.
        adv_np, tgt_np = _compute_gae_gls(rew_b, val_b, v_last, done_b, gamma, lam, use_gls=use_gls, valid=valid_b)
        if cleanrl:
            tgt_np = adv_np + val_b
        keep = np.flatnonzero(valid_b.reshape(B) > 0.5)
        num_masked += B - len(keep)
        n_keep = len(keep)
        obs_t = torch.tensor(obs_b.reshape(B, obs_dim)[keep], device=device)
        act_t = torch.tensor(act_b.reshape(B, act_dim)[keep], device=device)
        lp_t = torch.tensor(lp_b.reshape(B)[keep], device=device)
        mu_old_t = torch.tensor(mu_b.reshape(B, act_dim)[keep], device=device)
        ls_old_t = torch.tensor(ls_b.reshape(B, act_dim)[keep], device=device)
        val_old_t = torch.tensor(val_b.reshape(B)[keep], device=device)
        adv_raw_t = torch.tensor(adv_np.reshape(B)[keep], device=device)
        tgt_raw_t = torch.tensor(tgt_np.reshape(B)[keep], device=device)
        traj_ids = torch.arange(num_envs, device=device).repeat(rollout_len)[torch.as_tensor(keep, device=device)]

        with torch.no_grad():
            ret_sq = float(torch.mean(tgt_raw_t ** 2).item())
            ret_var = ret_sq if u_idx == 0 else (0.99 * ret_var + 0.01 * ret_sq)
            sigma_ret_train = math.sqrt(ret_var + 1e-8) if ret_rms else 1.0
            tgt_norm = tgt_raw_t / sigma_ret_train

            tau_nn_raw = _cross_traj_nn_diff(obs_t, adv_raw_t, traj_ids)
            sor = float((torch.sqrt(torch.clamp(torch.var(adv_raw_t) - tau_nn_raw ** 2, min=0.0)) / (tau_nn_raw + 1e-8)).item())
            offset_ratios.append(sor)
            if scale_decoupled:
                if use_batch_std_scale:
                    sigma_scale = float(adv_raw_t.std(unbiased=False).item()) + 1e-8
                else:
                    tau_nn_v = float(tau_nn_raw.item())
                    if not adv_inited:
                        if tau_nn_v > 1e-4 * sigma_ret_train:
                            adv_ema = tau_nn_v
                            adv_inited = True
                    else:
                        adv_ema = 0.95 * adv_ema + 0.05 * tau_nn_v
                    floor_v = (0.05 * sigma_ret_train) if use_ret_floor else 0.0
                    sigma_scale = max(adv_ema, floor_v, 1e-8)
                adv_in_all = (adv_raw_t - adv_raw_t.mean()) / sigma_scale
                tau_in = 1.0
                beta_tr = math.exp(log_beta) if adapt_beta else 1.0
            else:
                if adaptive_tau and u_idx == 0:
                    log_tau = math.log(max(float(tau_nn_raw.item()), 1e-6))
                tau_curr = math.exp(log_tau)
                if cleanrl:
                    # CleanRL normalizes advantages per minibatch, inside the loop below.
                    adv_in_all = adv_raw_t
                elif loss_type in ("equipo", "equipo_h2", "bipo_kl_rb") and adaptive_tau:
                    adv_in_all = (adv_raw_t - adv_raw_t.mean()) / tau_curr
                else:
                    adv_in_all = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
                tau_in = 1.0
                beta_tr = 1.0

        early_stop = False
        for _ in range(10):
            perm = torch.randperm(n_keep, device=device)
            for idx in torch.tensor_split(perm, num_minibatches):
                mu_c, ls_c, v_c = net.get_dist_val(obs_t[idx])
                lp_c = _gauss_logp(act_t[idx], mu_c, ls_c)
                ratio = torch.exp(torch.clamp(lp_c - lp_t[idx], -20.0, 20.0))
                kl_on = _gauss_kl(mu_old_t[idx], ls_old_t[idx], mu_c, ls_c)
                kl_no = _gauss_kl(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                db_div = _gauss_db(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                if target_kl > 0.0 and float(kl_no.mean().item()) > 1.5 * target_kl:
                    early_stop = True
                    break
                adv_mb = adv_in_all[idx]
                if cleanrl:
                    adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                obj = _cont_obj(loss_type, ratio, adv_mb, eps, tau_in, kl_beta, kl_on, kl_no, db_div,
                                btrpo_beta=btrpo_beta, beta_tr=beta_tr, hinge_coef=hinge_coef)
                if cleanrl:
                    v_old = val_old_t[idx]
                    v_clipped = v_old + torch.clamp(v_c - v_old, -eps, eps)
                    vf_loss = 0.5 * torch.mean(torch.maximum((v_c - tgt_norm[idx]) ** 2, (v_clipped - tgt_norm[idx]) ** 2))
                else:
                    vf_loss = 0.5 * torch.mean((v_c - tgt_norm[idx]) ** 2)
                loss = -obj.mean() + 0.5 * vf_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            if early_stop:
                break

        with torch.no_grad():
            mu_e, ls_e, _ = net.get_dist_val(obs_t)
            lp_e = _gauss_logp(act_t, mu_e, ls_e)
            r_e = torch.exp(torch.clamp(lp_e - lp_t, -20.0, 20.0))
            clip_fracs.append(float(((r_e > 1.0 + eps) | (r_e < 1.0 - eps)).float().mean().item()))
            kl_mean = float(_gauss_kl(mu_e, ls_e, mu_old_t, ls_old_t).mean().item())
            db_mean = float(_gauss_db(mu_e, ls_e, mu_old_t, ls_old_t).mean().item())
            if scale_decoupled:
                if loss_type == "equipo_v2":
                    div = 4.0 * db_mean
                elif loss_type == "equipo_v2_h2":
                    h2_mean = float((-torch.expm1(-_gauss_db(mu_e, ls_e, mu_old_t, ls_old_t))).mean().item())
                    div = 4.0 * h2_mean
                else:
                    div = kl_mean
                if adapt_beta and div > 1e-6:
                    step = max(-0.5, min(0.5, 0.2 * math.log(max(1e-3, div / 0.015))))
                    log_beta = max(math.log(0.05), min(math.log(50.0), log_beta + step))
            elif adaptive_tau:
                if loss_type == "equipo":
                    div = 4.0 * db_mean / deff
                elif loss_type == "equipo_h2":
                    h2_mean = float((-torch.expm1(-_gauss_db(mu_e, ls_e, mu_old_t, ls_old_t))).mean().item())
                    div = 4.0 * h2_mean / deff
                else:
                    div = kl_mean / deff
                log_tau = max(-10.0, min(10.0, log_tau + 0.2 * (div / 0.015 - 1.0)))
            if loss_type == "kl_ppo_adaptive":
                kl_old_new = float(_gauss_kl(mu_old_t, ls_old_t, mu_e, ls_e).mean().item())
                kl_beta = schulman_kl_beta(kl_beta, kl_old_new)

        if ep_rets:
            last_ret = float(np.mean(ep_rets))
        rets.append(last_ret)
        eps_per_update.append(len(ep_rets))
        if u_idx == 0:
            t_after_first = time.time()

    envs.close()
    tail = max(1, len(rets) // 5)
    return dict(
        final_return=float(np.mean(rets[-tail:])),
        auc_return=float(np.mean(rets)),
        mean_frac_clipped=float(np.mean(clip_fracs)),
        mean_state_offset_ratio=float(np.mean(offset_ratios)),
        curve=[round(x, 4) for x in rets],
        episodes_per_update=eps_per_update,
        clip_frac_curve=[round(x, 4) for x in clip_fracs],
        state_offset_curve=[round(x, 4) for x in offset_ratios],
        num_masked_steps=num_masked,
        num_term=num_term,
        num_trunc=num_trunc,
        total_env_steps=num_updates * B,
        sec_per_update=(time.time() - t_after_first) / max(1, num_updates - 1),
    )


def _pixel_result(h: dict, total_agent_steps: int) -> dict:
    curve = h["mean_true_episode_return"]
    tail = max(1, len(curve) // 5)
    return dict(
        final_return=float(np.mean(curve[-tail:])),
        auc_return=float(np.mean(curve)),
        curve=[round(x, 4) for x in curve],
        episodes_per_update=h["episodes_per_update"],
        episode_returns=[round(x, 4) for x in h["episode_returns"]],
        exact_kl_curve=[round(x, 6) for x in h["exact_kl"]],
        mean_tau_curve=[round(x, 6) for x in h["mean_tau"]],
        total_agent_steps=total_agent_steps,
        sec_per_update=h["sec_per_update"],
    )


# ----------------------------------------------------------------------
# Tasks, per-seed files and resume
# ----------------------------------------------------------------------
def task_list(smoke: bool) -> list:
    """Return (tier, suite, env, method, seed) tuples in queue order."""
    tier_a = [("mujoco", e, m) for e in MUJOCO_ENVS for m in CONT_METHODS]
    tier_a += [("minatar", g, m) for g in MINATAR_TIER_A for m in PIXEL_METHODS]
    tier_b = [("atari", e, m) for e in ATARI_ENVS for m in PIXEL_METHODS]
    tier_b += [("minatar", g, m) for g in MINATAR_TIER_B for m in PIXEL_METHODS]
    tier_b += [("dmc", e, m) for e in DMC_ENVS for m in DMC_METHODS]
    tier_c = [("mujoco", e, m) for e in MUJOCO_ENVS for m in CONT_TIER_C_METHODS]
    tier_c += [("minatar", g, m) for g in MINATAR_TIER_A for m in PIXEL_METHODS]

    tasks = []
    if smoke:
        for cell in tier_a + tier_b:
            tasks.append(("smoke",) + cell + (0,))
        return tasks
    for tier, cells, seeds in (("A", tier_a, range(10)), ("B", tier_b, range(10)), ("C", tier_c, range(10, 20))):
        cells = sorted(cells, key=lambda c: SUITE_ORDER[c[0]])
        # Seed-major order: a deadline cut leaves every method within one seed of the others.
        for seed in seeds:
            for cell in cells:
                tasks.append((tier,) + cell + (seed,))
    return tasks


def task_kwargs(suite: str, method: str) -> dict:
    if suite in ("mujoco", "dmc"):
        return dict(CONT_METHODS[method])
    kw = dict(PIXEL_METHODS[method])
    if suite == "atari":
        kw["lr"] = 2.5e-4
    return kw


def task_config(suite: str, env_id: str, method: str, smoke: bool) -> dict:
    num_envs, rollout_len = BATCH_SHAPE[suite]
    num_updates = SMOKE_UPDATES[suite] if smoke else FULL_UPDATES[suite]
    return dict(suite=suite, env=env_id, method=method, smoke=smoke, num_updates=num_updates,
                num_envs=num_envs, rollout_len=rollout_len, kwargs=task_kwargs(suite, method))


def seed_path(suite: str, env_id: str, method: str, seed: int, smoke: bool) -> Path:
    out_root = ROOT / "results" / ("dgx_smoke" if smoke else "dgx_final")
    return out_root / suite / env_id.replace("/", "_") / method / f"seed{seed}.json"


def write_json_atomic(path: Path, payload: dict):
    # fsync the file and its directory, so a hard reboot cannot leave an empty or half-written file.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(payload))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def run_task(suite: str, env_id: str, method: str, seed: int, smoke: bool):
    path = seed_path(suite, env_id, method, seed, smoke)
    config = json.loads(json.dumps(task_config(suite, env_id, method, smoke)))
    if path.exists():
        # A corrupt file raises here on purpose, so it is never silently overwritten.
        done = json.loads(path.read_text())
        if done["config"] != config:
            raise RuntimeError(f"{path} was made with a different config:\n{done['config']}\nexpected:\n{config}")
        print(f"skip: {path} already done", flush=True)
        return

    t0 = time.time()
    num_envs, rollout_len = config["num_envs"], config["rollout_len"]
    num_updates = config["num_updates"]
    if suite in ("mujoco", "dmc"):
        res = run_continuous_seed(_make_cont_env_fn(suite, env_id), seed=seed, num_updates=num_updates,
                                  num_envs=num_envs, rollout_len=rollout_len, **config["kwargs"])
    elif suite == "minatar":
        env = BatchedRealMinAtar(env_id, num_envs, seed)
        cfg = TorchPixelConfig(env_name=env_id, num_actions=env.num_actions, num_envs=num_envs,
                               rollout_len=rollout_len, num_updates=num_updates, **config["kwargs"])
        h = train_minatar_torch_single_seed(cfg, seed=seed, env=env)
        res = _pixel_result(h, num_updates * num_envs * rollout_len)
    elif suite == "atari":
        # num_actions is a placeholder; the trainer takes the real count from the env.
        cfg = TorchPixelConfig(env_name=env_id, num_actions=18, num_envs=num_envs,
                               rollout_len=rollout_len, num_updates=num_updates, **config["kwargs"])
        h = train_atari_torch_single_seed(cfg, seed=seed)
        res = _pixel_result(h, num_updates * num_envs * rollout_len)
    else:
        raise ValueError(suite)
    res["wall_time_s"] = round(time.time() - t0, 1)

    write_json_atomic(path, dict(config=config, git_commit=git_commit(), seed=seed, result=res))
    print(f"done: {suite} {env_id} {method} seed={seed} final_return={res['final_return']:.3f} "
          f"wall={res['wall_time_s']}s sec_per_update={res['sec_per_update']:.3f}", flush=True)


def project_wall_hours(tasks: list, hours: dict, workers: int) -> dict:
    """Simulate the queue in list order on `workers` slots. Returns the hour at which each tier finishes."""
    slots = [0.0] * workers
    heapq.heapify(slots)
    tier_end = {}
    for tier, suite, env_id, method, seed in tasks:
        start = heapq.heappop(slots)
        end = start + hours[(suite, env_id, method)]
        heapq.heappush(slots, end)
        tier_end[tier] = max(tier_end.get(tier, 0.0), end)
    return tier_end


def summarize(smoke: bool, workers: int):
    tasks = task_list(smoke)
    results, missing, bad = {}, [], []
    for tier, suite, env_id, method, seed in tasks:
        path = seed_path(suite, env_id, method, seed, smoke)
        if not path.exists():
            missing.append((tier, suite, env_id, method, seed))
            continue
        try:
            d = json.loads(path.read_text())
            file_config = d["config"]
        except (json.JSONDecodeError, KeyError):
            # Listed so the user can delete it. run_task refuses to overwrite it on its own.
            bad.append(f"{path} (unreadable)")
            continue
        expected = json.loads(json.dumps(task_config(suite, env_id, method, smoke)))
        if file_config != expected:
            bad.append(str(path))
            continue
        results[(suite, env_id, method, seed)] = d["result"]

    print(f"tasks done: {len(results)} of {len(tasks)}, missing: {len(missing)}, config mismatch: {len(bad)}")
    for p in bad:
        print(f"  config mismatch: {p}")
    missing_by_tier = {}
    for tier, *_ in missing:
        missing_by_tier[tier] = missing_by_tier.get(tier, 0) + 1
    for tier in sorted(missing_by_tier):
        print(f"  tier {tier}: {missing_by_tier[tier]} tasks missing")

    # Tables must compare methods on the same seeds, so each (suite, env) reports the seeds all its methods finished.
    methods_by_env = {}
    for tier, suite, env_id, method, seed in tasks:
        methods_by_env.setdefault((suite, env_id), {}).setdefault(method, set())
    for (suite, env_id, method, seed) in results:
        methods_by_env[(suite, env_id)][method].add(seed)
    rows = []
    for (suite, env_id), by_method in methods_by_env.items():
        # Every method on the env, plus, for MuJoCo, the tier C subset that also has seeds 10-19.
        groups = [("all_methods", list(by_method))]
        if suite == "mujoco" and not smoke:
            groups.append(("tier_c_methods", CONT_TIER_C_METHODS))
        for group_name, group in groups:
            matched = sorted(set.intersection(*[by_method[m] for m in group]))
            counts = {m: len(by_method[m]) for m in group}
            note = "" if len(set(counts.values())) == 1 else f" (unequal: {counts})"
            print(f"{suite:8s} {env_id:18s} {group_name:15s} matched seeds: {len(matched)}{note}")
            for method in group:
                finals = [results[(suite, env_id, method, s)]["final_return"] for s in matched]
                aucs = [results[(suite, env_id, method, s)]["auc_return"] for s in matched]
                rows.append(dict(suite=suite, env=env_id, method=method, method_set=group_name, seeds=matched,
                                 final_return=iqm_ci(finals), auc_return=iqm_ci(aucs)))
    out_root = ROOT / "results" / ("dgx_smoke" if smoke else "dgx_final")
    write_json_atomic(out_root / "summary.json", dict(rows=rows, missing=[list(t) for t in missing], config_mismatch=bad))
    print(f"wrote {out_root / 'summary.json'}")

    if not smoke:
        return
    full_tasks = task_list(smoke=False)
    hours = {}
    for (suite, env_id, method, seed), res in results.items():
        hours[(suite, env_id, method)] = res["sec_per_update"] * FULL_UPDATES[suite] / 3600.0
    if any((s, e, m) not in hours for _, s, e, m, _ in full_tasks):
        print("projection skipped: some smoke tasks are missing")
        return
    by_suite = {}
    for (suite, env_id, method), h in hours.items():
        by_suite.setdefault(suite, []).append(h)
    for suite in sorted(by_suite):
        hs = by_suite[suite]
        print(f"projected hours per full run, {suite}: min {min(hs):.2f}, median {float(np.median(hs)):.2f}, max {max(hs):.2f}")
    tier_end = project_wall_hours(full_tasks, hours, workers)
    for tier in sorted(tier_end):
        print(f"projected wall clock with {workers} workers: tier {tier} done at {tier_end[tier]:.1f} h")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list-tasks", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--suite", choices=["mujoco", "dmc", "minatar", "atari"])
    p.add_argument("--env")
    p.add_argument("--method")
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    if args.list_tasks:
        for tier, suite, env_id, method, seed in task_list(args.smoke):
            line = f"--suite {suite} --env {env_id} --method {method} --seed {seed}"
            if args.smoke:
                line += " --smoke"
            print(line)
        return
    if args.summary:
        summarize(args.smoke, args.workers)
        return
    run_task(args.suite, args.env, args.method, args.seed, args.smoke)


if __name__ == "__main__":
    main()
