"""DGX MuJoCo-v5 symmetry stress-test grid (Option 2):
  1. scale100:       100x reward rescaling (reports true unscaled return = raw / 100)
  2. deceptive_pbrs: state-only potential Phi(s) = -x_pos (beta=10, x_pos in obs; reports true unshaped return)
  3. state_shift:    5-sigma state-dependent advantage bias Delta b(s) injected before normalization

One task is one (stress, env, method, seed). Each task writes its own atomic JSON file:
  results/dgx_stress/<stress>/<env>/<method>/seed<k>.json
Smoke runs write to results/dgx_stress_smoke/ instead.

  --list-tasks [--smoke]
  --stress S --env E --method M --seed K [--smoke]
  --summary [--smoke] [--workers N]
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

from src.experiments.run_dgx_benchmarks import (  # noqa: E402
    GaussianAC,
    _cont_obj,
    _cross_traj_nn_diff,
    _gauss_db,
    _gauss_kl,
    _gauss_logp,
    iqm_ci,
    write_json_atomic,
)
from src.rl.torch_pixel_ppo import schulman_kl_beta  # noqa: E402

FULL_UPDATES = 488       # 1M env steps = 488 * (8 * 256)
SMOKE_UPDATES = 10
NUM_ENVS = 8
ROLLOUT_LEN = 256
NUM_SEEDS = 10

STRESS_ENVS = ["Hopper-v5", "Walker2d-v5"]
STRESS_MODES = ["scale100", "deceptive_pbrs", "state_shift"]

STRESS_METHODS = {
    "ppo_clip": dict(loss_type="ppo_clip", ret_rms=False, use_gls=False),
    "ppo_clip_ret_rms": dict(loss_type="ppo_clip", ret_rms=True, use_gls=False),
    "bppo_ret_rms": dict(loss_type="bppo", ret_rms=True, use_gls=False),
    "spo_ret_rms": dict(loss_type="spo", ret_rms=True, use_gls=False),
    "kl_ppo_adaptive_ret_rms": dict(loss_type="kl_ppo_adaptive", ret_rms=True, use_gls=False),
    "equipo_v2": dict(loss_type="equipo_v2", ret_rms=True, scale_decoupled=True, hinge_coef=1.0, use_gls=True),
}


def _compute_gae_stress(
    true_r: np.ndarray,
    shaped_r: np.ndarray,
    val: np.ndarray,
    v_last: np.ndarray,
    phi: np.ndarray,
    phi_last: np.ndarray,
    done: np.ndarray,
    gamma: float,
    lam: float,
    use_gls_aprp: bool,
    valid: np.ndarray,
):
    """Compute GAE + critic targets: standard PBRS on shaped_r, or GLS-BC-APRP on true_r + phi."""
    T, N = true_r.shape
    r_src = true_r if use_gls_aprp else shaped_r

    tgt = np.zeros((T, N), dtype=np.float32)
    ret_acc = v_last.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        ret_acc = r_src[t] + gamma * ret_acc * (1.0 - done[t])
        tgt[t] = ret_acc

    v_eff, v_last_eff = val, v_last
    eta_val = 0.0
    if use_gls_aprp:
        kappa_boot = np.zeros((T, N), dtype=np.float32)
        s_next = np.ones(N, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            s_t = gamma * (1.0 - done[t]) * s_next
            kappa_boot[t] = s_t
            s_next = s_t
        x0 = (1.0 - kappa_boot).reshape(-1)
        x1 = (phi - kappa_boot * phi_last[None, :]).reshape(-1)
        u = (tgt - val).reshape(-1)
        w_raw = valid.reshape(-1) / np.maximum(x0, 1.0 - gamma)
        w = w_raw / (np.sum(w_raw) + 1e-12)

        a00 = float(np.sum(w * x0 * x0) + 1e-8)
        a01 = float(np.sum(w * x0 * x1))
        a11 = float(np.sum(w * x1 * x1) + 1e-6)
        b0 = float(np.sum(w * x0 * u))
        b1 = float(np.sum(w * x1 * u))
        det = a00 * a11 - a01 * a01
        if abs(det) >= 1e-8 and float(np.var(x1)) > 1e-10:
            c_gls = (a11 * b0 - a01 * b1) / det
            eta_val = float(np.clip((-a01 * b0 + a00 * b1) / det, -1e4, 1e4))
        else:
            c_gls = b0 / a00
            eta_val = 0.0
        v_eff = val + eta_val * phi + c_gls
        v_last_eff = v_last + eta_val * phi_last + c_gls

    adv = np.zeros((T, N), dtype=np.float32)
    acc = np.zeros(N, dtype=np.float32)
    nv = v_last_eff.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        nt = 1.0 - done[t]
        delta = r_src[t] + gamma * nv * nt - v_eff[t]
        acc = delta + gamma * lam * nt * acc
        adv[t] = acc
        nv = v_eff[t]
    return adv, tgt, eta_val


def run_stress_seed(
    stress: str,
    env_id: str,
    loss_type: str,
    seed: int,
    num_updates: int,
    ret_rms: bool = True,
    use_gls: bool = False,
    scale_decoupled: bool = False,
    hinge_coef: float = 0.0,
) -> dict:
    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    env_seeds = [seed * NUM_ENVS + i for i in range(NUM_ENVS)]
    env_kw = {"exclude_current_positions_from_observation": False} if stress == "deceptive_pbrs" else {}
    envs = gym.vector.SyncVectorEnv([lambda _kw=env_kw: gym.make(env_id, **_kw) for _ in env_seeds])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs = gym.wrappers.vector.NormalizeObservation(envs)

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))
    act_lo = torch.tensor(envs.single_action_space.low, device=device, dtype=torch.float32)
    act_hi = torch.tensor(envs.single_action_space.high, device=device, dtype=torch.float32)

    net = GaussianAC(obs_dim, act_dim, hidden=64).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

    # Fixed random state-bias direction for state_shift stress test.
    rng_bias = np.random.default_rng(12345)
    bias_w = torch.tensor(rng_bias.normal(size=(obs_dim,)) / math.sqrt(obs_dim), dtype=torch.float32)

    B = NUM_ENVS * ROLLOUT_LEN
    num_minibatches = 8
    gamma, lam, eps = 0.99, 0.95, 0.2
    rew_scale = 100.0 if stress == "scale100" else 1.0
    pbrs_beta = 10.0 if stress == "deceptive_pbrs" else 0.0

    ret_var, kl_beta, last_ret = 1.0, 1.0, 0.0
    adv_ema, adv_inited, log_beta = 0.0, False, 0.0

    obs, _ = envs.reset(seed=env_seeds)

    def _get_phi_vec() -> np.ndarray:
        if stress != "deceptive_pbrs":
            return np.zeros(NUM_ENVS, dtype=np.float32)
        # Deceptive potential Phi(s) = -x_pos (negative forward distance; observable in qpos[0]/obs[0]).
        return np.array([-float(e.unwrapped.data.qpos[0]) for e in envs.unwrapped.envs], dtype=np.float32)

    phi_curr = _get_phi_vec()
    prev_done = np.zeros(NUM_ENVS, dtype=bool)
    rets, clip_fracs, etas = [], [], []
    t0 = time.time()
    t_after_first = t0

    for u_idx in range(num_updates):
        sigma_ret = (0.0 if u_idx == 0 else math.sqrt(ret_var + 1e-8)) if ret_rms else 1.0
        obs_b = np.zeros((ROLLOUT_LEN, NUM_ENVS, obs_dim), dtype=np.float32)
        act_b = np.zeros((ROLLOUT_LEN, NUM_ENVS, act_dim), dtype=np.float32)
        lp_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        mu_b = np.zeros((ROLLOUT_LEN, NUM_ENVS, act_dim), dtype=np.float32)
        ls_b = np.zeros((ROLLOUT_LEN, NUM_ENVS, act_dim), dtype=np.float32)
        true_r_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        shaped_r_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        phi_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        val_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        done_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        valid_b = np.zeros((ROLLOUT_LEN, NUM_ENVS), dtype=np.float32)
        ep_rets = []

        for t in range(ROLLOUT_LEN):
            obs_b[t] = obs
            phi_b[t] = phi_curr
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
            phi_next_raw = _get_phi_vec()
            # On true terminal, Phi(s_term) = 0 per Ng et al. (1999) / Grzes (2017).
            phi_next_eff = np.where(term, 0.0, phi_next_raw).astype(np.float32)

            r_true = rew.astype(np.float32) * rew_scale
            r_shaped = r_true + pbrs_beta * (gamma * phi_next_eff - phi_curr)
            true_r_b[t] = r_true
            shaped_r_b[t] = r_shaped
            done_b[t] = done.astype(np.float32)

            if "episode" in info and "_episode" in info:
                for k_i, flag in enumerate(info["_episode"]):
                    if flag:
                        ep_rets.append(float(info["episode"]["r"][k_i]))
            prev_done = done
            obs = nobs
            phi_curr = phi_next_raw

        with torch.no_grad():
            _, _, v_last_raw = net.get_dist_val(torch.tensor(obs, device=device, dtype=torch.float32))
            v_last = v_last_raw.cpu().numpy() * sigma_ret
        phi_last = phi_curr.copy()

        adv_np, tgt_np, eta_val = _compute_gae_stress(
            true_r_b, shaped_r_b, val_b, v_last, phi_b, phi_last, done_b,
            gamma, lam, use_gls_aprp=use_gls, valid=valid_b,
        )
        etas.append(eta_val)

        keep = np.flatnonzero(valid_b.reshape(B) > 0.5)
        n_keep = len(keep)
        obs_t = torch.tensor(obs_b.reshape(B, obs_dim)[keep], device=device)
        act_t = torch.tensor(act_b.reshape(B, act_dim)[keep], device=device)
        lp_t = torch.tensor(lp_b.reshape(B)[keep], device=device)
        mu_old_t = torch.tensor(mu_b.reshape(B, act_dim)[keep], device=device)
        ls_old_t = torch.tensor(ls_b.reshape(B, act_dim)[keep], device=device)
        adv_raw_t = torch.tensor(adv_np.reshape(B)[keep], device=device)
        tgt_raw_t = torch.tensor(tgt_np.reshape(B)[keep], device=device)
        traj_ids = torch.arange(NUM_ENVS, device=device).repeat(ROLLOUT_LEN)[torch.as_tensor(keep, device=device)]

        with torch.no_grad():
            if stress == "state_shift":
                adv_scale_clean = float(adv_raw_t.std(unbiased=False).item()) + 1e-8
                delta_b = 5.0 * adv_scale_clean * torch.tanh(obs_t @ bias_w * 3.0)
                adv_raw_t = adv_raw_t + delta_b

            ret_sq = float(torch.mean(tgt_raw_t ** 2).item())
            ret_var = ret_sq if u_idx == 0 else (0.99 * ret_var + 0.01 * ret_sq)
            sigma_ret_train = math.sqrt(ret_var + 1e-8) if ret_rms else 1.0
            tgt_norm = tgt_raw_t / sigma_ret_train

            if scale_decoupled:
                tau_nn_v = float(_cross_traj_nn_diff(obs_t, adv_raw_t, traj_ids).item())
                if not adv_inited:
                    if tau_nn_v > 1e-4 * sigma_ret_train:
                        adv_ema = tau_nn_v
                        adv_inited = True
                else:
                    adv_ema = 0.95 * adv_ema + 0.05 * tau_nn_v
                sigma_scale = max(adv_ema, 0.05 * sigma_ret_train, 1e-8)
                adv_in_all = (adv_raw_t - adv_raw_t.mean()) / sigma_scale
                beta_tr = math.exp(log_beta)
            else:
                adv_in_all = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
                beta_tr = 1.0

        for _ in range(10):
            perm = torch.randperm(n_keep, device=device)
            for idx in torch.tensor_split(perm, num_minibatches):
                mu_c, ls_c, v_c = net.get_dist_val(obs_t[idx])
                lp_c = _gauss_logp(act_t[idx], mu_c, ls_c)
                ratio = torch.exp(torch.clamp(lp_c - lp_t[idx], -20.0, 20.0))
                kl_on = _gauss_kl(mu_old_t[idx], ls_old_t[idx], mu_c, ls_c)
                kl_no = _gauss_kl(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                db_div = _gauss_db(mu_c, ls_c, mu_old_t[idx], ls_old_t[idx])
                obj = _cont_obj(
                    loss_type, ratio, adv_in_all[idx], eps, 1.0, kl_beta, kl_on, kl_no, db_div,
                    beta_tr=beta_tr, hinge_coef=hinge_coef,
                )
                vf_loss = 0.5 * torch.mean((v_c - tgt_norm[idx]) ** 2)
                loss = -obj.mean() + 0.5 * vf_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        with torch.no_grad():
            mu_e, ls_e, _ = net.get_dist_val(obs_t)
            lp_e = _gauss_logp(act_t, mu_e, ls_e)
            r_e = torch.exp(torch.clamp(lp_e - lp_t, -20.0, 20.0))
            clip_fracs.append(float(((r_e > 1.0 + eps) | (r_e < 1.0 - eps)).float().mean().item()))
            db_mean = float(_gauss_db(mu_e, ls_e, mu_old_t, ls_old_t).mean().item())
            if scale_decoupled:
                div = 4.0 * db_mean
                if div > 1e-6:
                    step = max(-0.5, min(0.5, 0.2 * math.log(max(1e-3, div / 0.015))))
                    log_beta = max(math.log(0.05), min(math.log(50.0), log_beta + step))
            if loss_type == "kl_ppo_adaptive":
                kl_old_new = float(_gauss_kl(mu_old_t, ls_old_t, mu_e, ls_e).mean().item())
                kl_beta = schulman_kl_beta(kl_beta, kl_old_new)

        if ep_rets:
            last_ret = float(np.mean(ep_rets))
        rets.append(last_ret)
        if u_idx == 0:
            t_after_first = time.time()

    envs.close()
    tail = max(1, len(rets) // 5)
    return dict(
        final_return=float(np.mean(rets[-tail:])),
        auc_return=float(np.mean(rets)),
        mean_frac_clipped=float(np.mean(clip_fracs)),
        mean_aprp_eta=float(np.mean(etas[-tail:])),
        curve=[round(x, 4) for x in rets],
        total_env_steps=num_updates * B,
        sec_per_update=(time.time() - t_after_first) / max(1, num_updates - 1),
    )


def task_list(smoke: bool) -> list:
    seeds = [0] if smoke else list(range(NUM_SEEDS))
    tasks = []
    for seed in seeds:
        for stress in STRESS_MODES:
            for env_id in STRESS_ENVS:
                for method in STRESS_METHODS:
                    tasks.append((stress, env_id, method, seed))
    return tasks


def task_config(stress: str, env_id: str, method: str, smoke: bool) -> dict:
    return dict(
        stress=stress,
        env=env_id,
        method=method,
        smoke=smoke,
        num_updates=SMOKE_UPDATES if smoke else FULL_UPDATES,
        num_envs=NUM_ENVS,
        rollout_len=ROLLOUT_LEN,
        kwargs=dict(STRESS_METHODS[method]),
    )


def seed_path(stress: str, env_id: str, method: str, seed: int, smoke: bool) -> Path:
    out_root = ROOT / "results" / ("dgx_stress_smoke" if smoke else "dgx_stress")
    return out_root / stress / env_id / method / f"seed{seed}.json"


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def run_task(stress: str, env_id: str, method: str, seed: int, smoke: bool):
    path = seed_path(stress, env_id, method, seed, smoke)
    config = json.loads(json.dumps(task_config(stress, env_id, method, smoke)))
    if path.exists():
        done = json.loads(path.read_text())
        if done["config"] != config:
            raise RuntimeError(f"{path} config mismatch:\n{done['config']}\nexpected:\n{config}")
        print(f"skip: {path} already done", flush=True)
        return

    t0 = time.time()
    res = run_stress_seed(
        stress=stress, env_id=env_id, seed=seed, num_updates=config["num_updates"], **config["kwargs"]
    )
    res["wall_time_s"] = round(time.time() - t0, 1)
    write_json_atomic(path, dict(config=config, git_commit=git_commit(), seed=seed, result=res))
    print(
        f"done: {stress} {env_id} {method} seed={seed} final_return={res['final_return']:.2f} "
        f"wall={res['wall_time_s']}s sec_per_update={res['sec_per_update']:.3f}",
        flush=True,
    )


def summarize(smoke: bool, workers: int):
    tasks = task_list(smoke)
    results, missing, bad = {}, [], []
    for stress, env_id, method, seed in tasks:
        path = seed_path(stress, env_id, method, seed, smoke)
        if not path.exists():
            missing.append((stress, env_id, method, seed))
            continue
        try:
            d = json.loads(path.read_text())
            fc = d["config"]
        except (json.JSONDecodeError, KeyError):
            bad.append(f"{path} (unreadable)")
            continue
        expected = json.loads(json.dumps(task_config(stress, env_id, method, smoke)))
        if fc != expected:
            bad.append(str(path))
            continue
        results[(stress, env_id, method, seed)] = d["result"]

    print(f"tasks done: {len(results)} of {len(tasks)}, missing: {len(missing)}, config mismatch: {len(bad)}")
    rows = []
    for stress in STRESS_MODES:
        for env_id in STRESS_ENVS:
            by_m = {m: {sd for (st, e, mm, sd) in results if st == stress and e == env_id and mm == m} for m in STRESS_METHODS}
            matched = sorted(set.intersection(*by_m.values()))
            print(f"\n=== {stress:15s} | {env_id:12s} | matched seeds: {len(matched)} ===")
            for m in STRESS_METHODS:
                finals = [results[(stress, env_id, m, sd)]["final_return"] for sd in matched]
                aucs = [results[(stress, env_id, m, sd)]["auc_return"] for sd in matched]
                fr, ar = iqm_ci(finals), iqm_ci(aucs)
                rows.append(dict(stress=stress, env=env_id, method=m, seeds=matched, final_return=fr, auc_return=ar))
                print(f"  {m:24s} final IQM={fr['iqm']:8.2f} [{fr['ci_low']:8.2f}, {fr['ci_high']:8.2f}]  auc={ar['iqm']:8.2f}")

    out_root = ROOT / "results" / ("dgx_stress_smoke" if smoke else "dgx_stress")
    write_json_atomic(out_root / "summary.json", dict(rows=rows, missing=[list(t) for t in missing], config_mismatch=bad))
    print(f"\nwrote {out_root / 'summary.json'}")

    if smoke and len(missing) == 0:
        slots = [0.0] * workers
        heapq.heapify(slots)
        for stress, env_id, method, _ in task_list(smoke=False):
            h = results[(stress, env_id, method, 0)]["sec_per_update"] * FULL_UPDATES / 3600.0
            heapq.heappush(slots, heapq.heappop(slots) + h)
        print(f"projected full wall clock ({workers} workers, 360 tasks): {max(slots):.2f} h")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list-tasks", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--stress", choices=STRESS_MODES)
    p.add_argument("--env")
    p.add_argument("--method")
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    if args.list_tasks:
        for stress, env_id, method, seed in task_list(args.smoke):
            line = f"--stress {stress} --env {env_id} --method {method} --seed {seed}"
            if args.smoke:
                line += " --smoke"
            print(line)
        return
    if args.summary:
        summarize(args.smoke, args.workers)
        return
    run_task(args.stress, args.env, args.method, args.seed, args.smoke)


if __name__ == "__main__":
    main()
