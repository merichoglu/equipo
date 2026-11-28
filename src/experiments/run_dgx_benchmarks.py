"""Autonomous GPU/CPU DGX benchmark suite: MuJoCo-v5, dm_control, MinAtar, and 10M-frame Atari.

Outputs atomic checkpointed JSONs under results/dgx_final/ with --resume support:
  - results/dgx_final/mujoco_v5.json
  - results/dgx_final/dm_control.json
  - results/dgx_final/minatar_full.json
  - results/dgx_final/atari_10m.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "dgx_final"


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


def load_json(name: str) -> dict:
    p = OUT_DIR / name
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {"runs": [], "seed_checkpoints": {}}


def save_json(name: str, payload: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(p)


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


def _cont_obj(loss_type, ratio, adv, eps, tau, kl_beta, kl_on, kl_no, db_div, btrpo_beta=-1.0):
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
    raise ValueError(loss_type)


def _compute_gae_iv(rew, val, v_last, done, gamma, lam, use_iv: bool):
    T, N = rew.shape
    tgt = np.zeros((T, N), dtype=np.float32)
    ret_acc = v_last.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        ret_acc = rew[t] + gamma * ret_acc * (1.0 - done[t])
        tgt[t] = ret_acc

    v_eff, v_last_eff = val, v_last
    if use_iv:
        kappa_boot = np.zeros((T, N), dtype=np.float32)
        s_next = np.ones(N, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            s_t = gamma * (1.0 - done[t]) * s_next
            kappa_boot[t] = s_t
            s_next = s_t
        t_idx = np.arange(T, dtype=np.float32)[:, None]
        z0 = np.broadcast_to(1.0 - (gamma ** (T - t_idx)), (T, N)).reshape(-1)
        x0 = (1.0 - kappa_boot).reshape(-1)
        u = (tgt - val).reshape(-1)
        w_raw = 1.0 / np.maximum(z0, 1.0 - gamma)
        w = w_raw / np.sum(w_raw)
        c_iv = float(np.sum(w * z0 * u) / (np.sum(w * z0 * x0) + 1e-8))
        v_eff = val + c_iv
        v_last_eff = v_last + c_iv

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


def run_continuous_seed(env_fn, loss_type: str, seed: int, total_steps: int, num_envs: int = 8, rollout_len: int = 256,
                        ret_rms: bool = True, adaptive_tau: bool = False, use_iv: bool = False,
                        target_kl: float = 0.0, btrpo_beta: float = -1.0, deff_override: float = -1.0) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    envs = gym.vector.SyncVectorEnv([env_fn(seed + i) for i in range(num_envs)])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs = gym.wrappers.vector.NormalizeObservation(envs)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))
    act_lo = torch.tensor(envs.single_action_space.low, device=device, dtype=torch.float32)
    act_hi = torch.tensor(envs.single_action_space.high, device=device, dtype=torch.float32)

    net = GaussianAC(obs_dim, act_dim, hidden=64).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

    num_updates = max(1, total_steps // (num_envs * rollout_len))
    B = num_envs * rollout_len
    mb = max(1, B // 8)
    gamma, lam, eps = 0.99, 0.95, 0.2
    ret_var, log_tau, kl_beta, last_ret = 1.0, 0.0, 1.0, 0.0
    deff = float(act_dim) if deff_override <= 0.0 else float(deff_override)

    obs, _ = envs.reset(seed=seed)
    rets, clip_fracs, offset_ratios = [], [], []

    for u_idx in range(num_updates):
        sigma_ret = (0.0 if u_idx == 0 else math.sqrt(ret_var + 1e-8)) if ret_rms else 1.0
        obs_b = np.zeros((rollout_len, num_envs, obs_dim), dtype=np.float32)
        act_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        lp_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        mu_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        ls_b = np.zeros((rollout_len, num_envs, act_dim), dtype=np.float32)
        rew_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        val_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        done_b = np.zeros((rollout_len, num_envs), dtype=np.float32)
        ep_rets = []

        for t in range(rollout_len):
            obs_b[t] = obs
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
            rew_b[t] = rew
            done_b[t] = np.logical_or(term, trunc).astype(np.float32)
            if "episode" in info and "_episode" in info:
                for k_i, flag in enumerate(info["_episode"]):
                    if flag:
                        ep_rets.append(float(info["episode"]["r"][k_i]))
            obs = nobs

        with torch.no_grad():
            _, _, v_last_raw = net.get_dist_val(torch.tensor(obs, device=device, dtype=torch.float32))
            v_last = v_last_raw.cpu().numpy() * sigma_ret

        adv_np, tgt_np = _compute_gae_iv(rew_b, val_b, v_last, done_b, gamma, lam, use_iv=use_iv)
        obs_t = torch.tensor(obs_b.reshape(B, obs_dim), device=device)
        act_t = torch.tensor(act_b.reshape(B, act_dim), device=device)
        lp_t = torch.tensor(lp_b.reshape(B), device=device)
        mu_old_t = torch.tensor(mu_b.reshape(B, act_dim), device=device)
        ls_old_t = torch.tensor(ls_b.reshape(B, act_dim), device=device)
        adv_raw_t = torch.tensor(adv_np.reshape(B), device=device)
        tgt_raw_t = torch.tensor(tgt_np.reshape(B), device=device)
        traj_ids = torch.arange(num_envs, device=device).repeat(rollout_len)

        with torch.no_grad():
            tau_nn_raw = _cross_traj_nn_diff(obs_t, adv_raw_t, traj_ids)
            sor = float((torch.sqrt(torch.clamp(torch.var(adv_raw_t) - tau_nn_raw ** 2, min=0.0)) / (tau_nn_raw + 1e-8)).item())
            offset_ratios.append(sor)
            if adaptive_tau and u_idx == 0:
                log_tau = math.log(max(float(tau_nn_raw.item()), 1e-6))
            tau_curr = math.exp(log_tau)
            if loss_type in ("equipo", "bipo_kl_rb") and adaptive_tau:
                adv_in_all = (adv_raw_t - adv_raw_t.mean()) / tau_curr
                tau_in = 1.0
            else:
                adv_in_all = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
                tau_in = 1.0

            ret_sq = float(torch.mean(tgt_raw_t ** 2).item())
            ret_var = ret_sq if u_idx == 0 else (0.99 * ret_var + 0.01 * ret_sq)
            sigma_ret_train = math.sqrt(ret_var + 1e-8) if ret_rms else 1.0
            tgt_norm = tgt_raw_t / sigma_ret_train

        early_stop = False
        for _ in range(10):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                mu_c, ls_c, v_c = net.get_dist_val(obs_t[idx])
                lp_c = _gauss_logp(act_t[idx], mu_c, ls_c)
                ratio = torch.exp(torch.clamp(lp_c - lp_t[idx], -20.0, 20.0))
                kl_on = _gauss_kl(mu_old_t[idx], ls_old_t[idx], mu_c, ls_c)
                kl_no = _gauss_kl(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                db_div = _gauss_db(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                if target_kl > 0.0 and float(kl_no.mean().item()) > 1.5 * target_kl:
                    early_stop = True
                    break
                obj = _cont_obj(loss_type, ratio, adv_in_all[idx], eps, tau_in, kl_beta, kl_on, kl_no, db_div, btrpo_beta=btrpo_beta)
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
            if adaptive_tau:
                div = (4.0 * db_mean / deff) if loss_type == "equipo" else (kl_mean / deff)
                log_tau = max(-10.0, min(10.0, log_tau + 0.2 * (div / 0.015 - 1.0)))
            if loss_type == "kl_ppo_adaptive":
                kl_eff = kl_mean / deff
                if kl_eff > 1.5 * 0.015:
                    kl_beta = min(1e4, kl_beta * 2.0)
                elif kl_eff < 0.015 / 1.5:
                    kl_beta = max(1e-4, kl_beta * 0.5)

        if ep_rets:
            last_ret = float(np.mean(ep_rets))
        rets.append(last_ret)

    envs.close()
    tail = max(1, len(rets) // 5)
    return dict(
        final_return=float(np.mean(rets[-tail:])),
        auc_return=float(np.mean(rets)),
        mean_frac_clipped=float(np.mean(clip_fracs)),
        mean_state_offset_ratio=float(np.mean(offset_ratios)),
    )


def _cont_methods():
    return [
        ("ppo_clip", dict(loss_type="ppo_clip", ret_rms=False)),
        ("ppo_clip_ret_rms", dict(loss_type="ppo_clip", ret_rms=True)),
        ("ppo_clip_klstop_ret_rms", dict(loss_type="ppo_clip", ret_rms=True, target_kl=0.015)),
        ("kl_ppo_adaptive_ret_rms", dict(loss_type="kl_ppo_adaptive", ret_rms=True)),
        ("spo_ret_rms", dict(loss_type="spo", ret_rms=True)),
        ("bppo_ret_rms", dict(loss_type="bppo", ret_rms=True)),
        ("btrpo_005_ret_rms", dict(loss_type="btrpo", btrpo_beta=0.05, ret_rms=True)),
        ("btrpo_20_ret_rms", dict(loss_type="btrpo", btrpo_beta=20.0, ret_rms=True)),
        ("equipo_kl", dict(loss_type="bipo_kl_rb", ret_rms=True, adaptive_tau=True, use_iv=True)),
        ("equipo", dict(loss_type="equipo", ret_rms=True, adaptive_tau=True, use_iv=True)),
    ]


def run_suite_cont(suite_name: str, env_specs: list, out_file: str, seeds: int, steps: int, smoke: bool):
    data = load_json(out_file)
    s_list = list(range(2 if smoke else seeds))
    total_steps = 4096 if smoke else steps
    rollout_len = 128 if smoke else 256
    num_envs = 4 if smoke else 8

    for env_id, factory in env_specs:
        for mname, mkw in _cont_methods():
            ck = data["seed_checkpoints"].setdefault(f"{env_id}|{mname}", {})
            for s in s_list:
                if str(s) in ck:
                    continue
                t0 = time.time()
                res_s = run_continuous_seed(factory, seed=s, total_steps=total_steps, num_envs=num_envs, rollout_len=rollout_len, **mkw)
                res_s["wall_time_s"] = round(time.time() - t0, 1)
                ck[str(s)] = res_s
                save_json(out_file, data)
                print(f"  [{suite_name}] {env_id} | {mname} | seed={s} | ret={res_s['final_return']:.2f} ({res_s['wall_time_s']}s)", flush=True)
            if all(str(s) in ck for s in s_list):
                finals = [ck[str(s)]["final_return"] for s in s_list]
                aucs = [ck[str(s)]["auc_return"] for s in s_list]
                row = dict(
                    env=env_id, method=mname, num_seeds=len(s_list), total_steps=total_steps,
                    final_return=iqm_ci(finals), auc_return=iqm_ci(aucs),
                    mean_frac_clipped=float(np.mean([ck[str(s)]["mean_frac_clipped"] for s in s_list])),
                    mean_state_offset_ratio=float(np.mean([ck[str(s)]["mean_state_offset_ratio"] for s in s_list])),
                )
                data["runs"] = [r for r in data["runs"] if not (r["env"] == env_id and r["method"] == mname)]
                data["runs"].append(row)
                save_json(out_file, data)


def suite_mujoco(seeds: int, steps: int, smoke: bool):
    envs = [
        (eid, (lambda s, _id=eid: (lambda: gym.make(_id))))
        for eid in ("HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5", "Swimmer-v5", "Reacher-v5")
    ]
    run_suite_cont("MuJoCo", envs, "mujoco_v5.json", seeds, steps, smoke)


def suite_dmc(seeds: int, steps: int, smoke: bool):
    from dm_control import suite as dmc_suite

    class DMCGymWrapper(gym.Env):
        def __init__(self, domain: str, task: str, seed: int):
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
            return self._flat(ts), float(ts.reward or 0.0), bool(ts.last()), False, {}

    specs = [
        (f"dmc_{d}_{t}", (lambda s, _d=d, _t=t: (lambda: DMCGymWrapper(_d, _t, s))))
        for d, t in (("walker", "walk"), ("cheetah", "run"), ("quadruped", "walk"))
    ]
    run_suite_cont("DMC", specs, "dm_control.json", seeds, steps, smoke)


def suite_minatar(seeds: int, steps: int, smoke: bool):
    from src.rl.torch_pixel_ppo import TorchPixelConfig, train_minatar_torch_single_seed

    out_file = "minatar_full.json"
    data = load_json(out_file)
    s_list = list(range(2 if smoke else seeds))
    num_updates = 4 if smoke else max(1, steps // (16 * 64))
    meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo_005", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm")),
        ("equipo_no_retrms", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=False, use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2)),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2)),
    ]
    for ename, k in (("breakout", 9), ("asterix", 15)):
        for mname, mkw in meths:
            ck = data["seed_checkpoints"].setdefault(f"{ename}|{mname}", {})
            for s in s_list:
                if str(s) in ck:
                    continue
                cfg = TorchPixelConfig(env_name=ename, num_actions=k, num_envs=4 if smoke else 16, rollout_len=16 if smoke else 64, num_updates=num_updates, **mkw)
                h = train_minatar_torch_single_seed(cfg, seed=s)
                tail = max(1, len(h["mean_true_episode_return"]) // 5)
                ck[str(s)] = dict(
                    final_return=float(np.mean(h["mean_true_episode_return"][-tail:])),
                    auc_return=float(np.mean(h["mean_true_episode_return"])),
                )
                save_json(out_file, data)
            if all(str(s) in ck for s in s_list):
                data["runs"] = [r for r in data["runs"] if not (r["env"] == ename and r["method"] == mname)]
                data["runs"].append(dict(
                    env=ename, method=mname, num_seeds=len(s_list),
                    final_return=iqm_ci([ck[str(s)]["final_return"] for s in s_list]),
                    auc_return=iqm_ci([ck[str(s)]["auc_return"] for s in s_list]),
                ))
                save_json(out_file, data)


def suite_atari(seeds: int, frames: int, smoke: bool):
    from src.rl.torch_pixel_ppo import TorchPixelConfig, train_atari_torch_single_seed

    out_file = "atari_10m.json"
    data = load_json(out_file)
    s_list = list(range(2 if smoke else seeds))
    num_updates = 3 if smoke else max(1, frames // (4 * 16 * 64))
    meths = [
        ("ppo_clip", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm")),
        ("ppo_clip_klstop", dict(loss_type="ppo_clip", adv_norm_mode="batch_norm", target_kl=0.015)),
        ("spo", dict(loss_type="spo", adv_norm_mode="batch_norm")),
        ("kl_ppo", dict(loss_type="kl_ppo", adv_norm_mode="batch_norm")),
        ("bppo", dict(loss_type="bppo", adv_norm_mode="batch_norm")),
        ("btrpo_005", dict(loss_type="btrpo", btrpo_beta=0.05, adv_norm_mode="batch_norm")),
        ("equipo", dict(loss_type="equipo", adv_norm_mode="none", center_adv=True, return_rms_critic=True, use_gls_bc_aprp=True, adaptive_tau=True, dual_lr=0.2)),
    ]
    for ename in ("ALE/Boxing-v5", "ALE/Breakout-v5", "ALE/Pong-v5"):
        for mname, mkw in meths:
            ck = data["seed_checkpoints"].setdefault(f"{ename}|{mname}", {})
            for s in s_list:
                if str(s) in ck:
                    continue
                cfg = TorchPixelConfig(env_name=ename, num_actions=18, num_envs=4 if smoke else 16, rollout_len=16 if smoke else 64, num_updates=num_updates, lr=2.5e-4, **mkw)
                h = train_atari_torch_single_seed(cfg, seed=s)
                tail = max(1, len(h["mean_true_episode_return"]) // 5)
                ck[str(s)] = dict(
                    final_return=float(np.mean(h["mean_true_episode_return"][-tail:])),
                    auc_return=float(np.mean(h["mean_true_episode_return"])),
                )
                save_json(out_file, data)
            if all(str(s) in ck for s in s_list):
                data["runs"] = [r for r in data["runs"] if not (r["env"] == ename and r["method"] == mname)]
                data["runs"].append(dict(
                    env=ename, method=mname, num_seeds=len(s_list), atari_frames=frames,
                    final_return=iqm_ci([ck[str(s)]["final_return"] for s in s_list]),
                    auc_return=iqm_ci([ck[str(s)]["auc_return"] for s in s_list]),
                ))
                save_json(out_file, data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["all", "mujoco", "dmc", "minatar", "atari"], default="all")
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--frames", type=int, default=10_000_000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    args = p.parse_args()

    if args.suite in ("all", "mujoco"):
        suite_mujoco(args.seeds, args.steps, args.smoke)
    if args.suite in ("all", "dmc"):
        suite_dmc(args.seeds, args.steps, args.smoke)
    if args.suite in ("all", "minatar"):
        suite_minatar(args.seeds, args.steps, args.smoke)
    if args.suite in ("all", "atari"):
        suite_atari(min(args.seeds, 10), args.frames, args.smoke)


if __name__ == "__main__":
    main()
