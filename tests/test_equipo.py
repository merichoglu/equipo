"""Unit tests for EQUIPO, BPPO, BTRPO, Return-RMS critic scaling, and GLS-BC-APRP."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np
import torch

from src.rl.algorithms import policy_objective
from src.rl.continuous_gaussian import (
    ContTrainConfig,
    PendulumContinuousJAX,
    continuous_policy_objective,
    gaussian_bhattacharyya,
    gaussian_chi2,
    train_continuous_multi_seed,
)
from src.rl.envs import ContextualBanditEnv, UWallGridWorldEnv
from src.rl.torch_pixel_ppo import (
    TorchPixelConfig,
    bhattacharyya_torch,
    compute_gae_and_targets,
    policy_objective_torch,
    train_minatar_torch_single_seed,
)
from src.rl.v2_upgrades import (
    V2TrainConfig,
    bc_aprp_ols,
    discrete_bhattacharyya,
    gls_bc_aprp_ols,
    train_multi_seed_v2,
)


def test_bhattacharyya_finite_even_when_chi2_blows_up():
    """D_B stays finite and smooth even when sigma_1^2 >= 2 * sigma_0^2 where chi2 = +inf."""
    mu0 = jnp.zeros((4, 6))
    ls0 = jnp.zeros((4, 6))
    mu1 = jnp.ones((4, 6)) * 0.5
    ls1 = jnp.full((4, 6), 0.6)  # exp(2*0.6) = 3.32 >= 2.0 * 1.0
    chi2, blowup = gaussian_chi2(mu1, ls1, mu0, ls0, safe_barrier=False)
    assert jnp.all(blowup) and jnp.all(jnp.isinf(chi2))

    db = gaussian_bhattacharyya(mu1, ls1, mu0, ls0)
    assert db.shape == (4,)
    assert jnp.all(jnp.isfinite(db)) and jnp.all(db > 0.0)

    # Identical distributions -> D_B == 0
    db_zero = gaussian_bhattacharyya(mu0, ls0, mu0, ls0)
    assert float(jnp.max(jnp.abs(db_zero))) < 1e-6


def test_discrete_and_torch_bhattacharyya():
    old_lp = jax.nn.log_softmax(jnp.array([[0.0, 1.0, -1.0], [2.0, -1.0, 0.0]]))
    new_lp = jax.nn.log_softmax(jnp.array([[0.5, 0.5, -0.5], [1.5, -0.5, 0.2]]))
    db_jax = discrete_bhattacharyya(old_lp, new_lp)
    assert jnp.all(jnp.isfinite(db_jax)) and jnp.all(db_jax > 0.0)
    assert float(jnp.max(discrete_bhattacharyya(old_lp, old_lp))) < 1e-6

    db_torch = bhattacharyya_torch(torch.tensor(np.asarray(old_lp)), torch.tensor(np.asarray(new_lp)))
    assert np.allclose(np.asarray(db_jax), db_torch.numpy(), atol=1e-6)


def test_bppo_btrpo_equipo_gradients():
    """All three objectives produce finite, non-zero gradients in JAX and PyTorch."""
    def fn_jax(loss_name, logits):
        lp = jax.nn.log_softmax(logits)
        old_lp = jax.nn.log_softmax(jnp.zeros_like(logits))
        r = jnp.exp(lp[0] - old_lp[0])
        db = discrete_bhattacharyya(old_lp, lp)
        return policy_objective(loss_name, r, jnp.float32(1.5), 0.2, tau=1.0, bhat_div=db)

    for ln in ("bppo", "btrpo", "equipo"):
        g = jax.grad(lambda x: fn_jax(ln, x))(jnp.array([0.2, -0.1, -0.1]))
        assert jnp.all(jnp.isfinite(g)) and float(jnp.linalg.norm(g)) > 1e-5

    # Continuous Gaussian gradient
    def fn_cont(loss_name, mu):
        ls = jnp.zeros_like(mu)
        mu0 = jnp.zeros_like(mu)
        db = gaussian_bhattacharyya(mu, ls, mu0, ls)
        r = jnp.exp(-0.5 * jnp.sum((0.3 - mu) ** 2) + 0.5 * jnp.sum((0.3 - mu0) ** 2))
        return continuous_policy_objective(loss_name, r, jnp.float32(1.0), 0.2, tau=1.0, bhat_div=db)

    for ln in ("bppo", "btrpo", "equipo"):
        g = jax.grad(lambda m: fn_cont(ln, m))(jnp.array([0.1, -0.2, 0.05]))
        assert jnp.all(jnp.isfinite(g)) and float(jnp.linalg.norm(g)) > 1e-5

    # PyTorch gradient
    for ln in ("bppo", "btrpo", "equipo"):
        logits = torch.tensor([[0.2, -0.1, -0.1]], requires_grad=True)
        old_lp = torch.log_softmax(torch.zeros_like(logits), dim=-1)
        lp = torch.log_softmax(logits, dim=-1)
        r = torch.exp(lp[:, 0] - old_lp[:, 0])
        db = bhattacharyya_torch(old_lp, lp)
        obj = policy_objective_torch(ln, r, torch.tensor([1.5]), 0.2, tau=1.0, bhat_div=db)
        obj.sum().backward()
        assert torch.all(torch.isfinite(logits.grad)) and logits.grad.norm().item() > 1e-5


def test_bppo_baseline_non_invariance():
    """BPPO gradient changes when a constant state-only baseline Delta_b is added to A_hat."""
    logits0 = jnp.array([0.0, 0.0, 0.0])
    logits1 = jnp.array([0.6, -0.3, -0.3])  # ratio > (1 + eps/2)^2 for action 0
    old_lp = jax.nn.log_softmax(logits0)

    def grad_bppo(db, adv0):
        def loss(l):
            lp = jax.nn.log_softmax(l)
            r = jnp.exp(lp[0] - old_lp[0])
            return policy_objective("bppo", r, adv0 + db, 0.2)
        return jax.grad(loss)(logits1)

    g0 = grad_bppo(0.0, 1.0)
    g5 = grad_bppo(5.0, 1.0)
    g_neg = grad_bppo(-5.0, 1.0)
    # Clipped at r > (1+0.1)^2 = 1.21 for positive adv, unclipped for negative adv -> different directions
    cos_neg = float(jnp.dot(g0, g_neg) / (jnp.linalg.norm(g0) * jnp.linalg.norm(g_neg) + 1e-12))
    assert float(jnp.linalg.norm(g0)) < 1e-6 or cos_neg < 0.0
    assert float(jnp.linalg.norm(g5)) < 1e-6 and float(jnp.linalg.norm(g_neg)) > 1e-2


def test_gls_bc_aprp_exactness():
    """GLS-BC-APRP has zero truncation bias when Phi != 0 and reduces to unbiased c_GLS when Phi == 0."""
    T, N, gamma = 8, 64, 0.99
    rng = np.random.default_rng(42)
    phi = jnp.array(rng.normal(size=(T, N)), dtype=jnp.float32)
    phi_last = jnp.array(rng.normal(size=(N,)), dtype=jnp.float32)
    dones = jnp.zeros((T, N), dtype=jnp.float32)
    # Exact model: G_raw - V = c*(1 - tau) + eta*(phi - tau*phi_last)
    from src.rl.v2_upgrades import compute_tau_boot
    tau = compute_tau_boot(dones, gamma)
    c_true, eta_true = 3.5, -2.0
    v = jnp.zeros((T, N), dtype=jnp.float32)
    g_raw = c_true * (1.0 - tau) + eta_true * (phi - tau * phi_last[None, :])
    eta_hat, c_hat = gls_bc_aprp_ols(g_raw, v, phi, phi_last, dones, gamma, ridge=0.0)
    assert abs(float(eta_hat) - eta_true) < 1e-4
    assert abs(float(c_hat) - c_true) < 1e-4

    # When Phi == 0, eta == 0 and c_hat is exact
    eta0, c0 = gls_bc_aprp_ols(c_true * (1.0 - tau), v, jnp.zeros_like(phi), jnp.zeros_like(phi_last), dones, gamma)
    assert abs(float(eta0)) < 1e-6
    assert abs(float(c0) - c_true) < 1e-4

    # PyTorch compute_gae_and_targets with use_gls_bc_aprp=True
    adv, tgt = compute_gae_and_targets(
        np.ones((T, N), dtype=np.float32),
        np.zeros((T, N), dtype=np.float32),
        np.zeros(N, dtype=np.float32),
        np.zeros((T, N), dtype=np.float32),
        gamma, 0.95, use_gls_bc_aprp=True,
    )
    assert np.all(np.isfinite(adv)) and np.all(np.isfinite(tgt))


def test_equipo_trainers_smoke_all_domains():
    """Verify EQUIPO (with Return-RMS + d_eff dual tau + GLS-BC-APRP) runs cleanly across all 4 trainers."""
    # 1. Discrete V2 (Bandit + PBRSChain)
    for env in (ContextualBanditEnv(num_actions=16), UWallGridWorldEnv()):
        cfg = V2TrainConfig(
            env=env, loss_type="equipo", mode="gls_bc_aprp",
            num_envs=8, rollout_len=16, num_updates=4,
            adv_norm_mode="none", center_adv=True,
            return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )
        m = train_multi_seed_v2(cfg, [0, 1])
        assert jnp.all(jnp.isfinite(m["mean_true_episode_return"]))
        assert jnp.all(jnp.isfinite(m["mean_tau"]))

    # 2. Continuous Gaussian (both shared_trunk=True and False)
    for shared in (True, False):
        cfg_c = ContTrainConfig(
            env=PendulumContinuousJAX(), loss_type="equipo", mode="gls_bc_aprp",
            shared_trunk=shared, num_envs=8, rollout_len=32, num_updates=4,
            adv_norm_mode="none", center_adv=True,
            return_rms_critic=True, adaptive_tau=True, dual_lr=0.2, target_div=0.015,
        )
        mc = train_continuous_multi_seed(cfg_c, [0, 1])
        assert jnp.all(jnp.isfinite(mc["mean_true_episode_return"]))
        assert jnp.all(jnp.isfinite(mc["mean_tau"]))

    # 3. PyTorch MinAtar ConvNet
    cfg_p = TorchPixelConfig(
        env_name="breakout", num_actions=9, loss_type="equipo",
        adv_norm_mode="none", center_adv=True,
        num_envs=4, rollout_len=16, num_updates=3,
        return_rms_critic=True, use_gls_bc_aprp=True,
        adaptive_tau=True, dual_lr=0.2, target_div=0.015,
    )
    hp = train_minatar_torch_single_seed(cfg_p, seed=0)
    assert np.all(np.isfinite(hp["mean_true_episode_return"]))
    assert np.all(np.isfinite(hp["mean_tau"]))


def test_iv_aprp_endogenous_unbiasedness():
    """IV-APRP removes next-state reward endogeneity bias where OLS/GLS are biased."""
    from src.rl.v2_upgrades import gls_bc_aprp_ols, iv_bc_aprp
    rng = np.random.default_rng(1)
    T, N, gam, eta_true, c_true = 16, 2000, 0.97, 2.0, 1.0
    Vpi = 0.5 / (1.0 - gam)
    st = rng.integers(0, 2, size=(T + 1, N))
    rew = st[1:].astype(np.float32)  # reward depends on next state s_{t+1}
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
    g_raw_j = jnp.asarray(g_raw, jnp.float32)
    eta_gls, _ = gls_bc_aprp_ols(g_raw_j, v, phi, phi_last, dones, gam, ridge=1e-6)
    eta_iv, _ = iv_bc_aprp(g_raw_j, v, phi, phi_last, dones, gam, ridge=1e-6)
    assert abs(float(eta_gls) - eta_true) > 0.25, f"Expected GLS bias, got {float(eta_gls)}"
    assert abs(float(eta_iv) - eta_true) < 0.08, f"Expected IV unbiased ~2.0, got {float(eta_iv)}"


def test_cross_traj_nn_diff_and_shift_invariant_warmstart():
    """Cross-trajectory NN-Diff is invariant to constant advantage shifts and GAE autocorrelation."""
    from src.rl.v2_upgrades import nn_diff_scale
    rng = np.random.default_rng(7)
    T, N = 64, 16
    s = np.cumsum(rng.normal(scale=0.01, size=(T, N, 2)), axis=0) + rng.uniform(size=(1, N, 2))
    xi = rng.normal(size=(T, N))
    gl = 0.99 * 0.95
    e = np.zeros((T, N))
    for t in range(T):
        for l in range(T - t):
            e[t] += (gl ** l) * xi[t + l]
    obs_flat = jnp.asarray(s.reshape(-1, 2), jnp.float32)
    adv_flat = jnp.asarray(e.reshape(-1), jnp.float32)
    traj_ids = jnp.broadcast_to(jnp.arange(N)[None, :], (T, N)).reshape(-1)
    _, tau0 = nn_diff_scale(obs_flat, adv_flat, traj_ids=traj_ids)
    _, tau_shifted = nn_diff_scale(obs_flat, adv_flat + 123.45, traj_ids=traj_ids)
    assert abs(float(tau0) - float(tau_shifted)) < 1e-4


def test_kl_ppo_adaptive_and_btrpo_beta():
    """Verify kl_ppo_adaptive, btrpo_beta, iv_aprp, and standard_pbrs_no_trunc run cleanly."""
    env = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    for cfg in (
        V2TrainConfig(env=env, loss_type="kl_ppo_adaptive", num_envs=8, rollout_len=16, num_updates=4),
        V2TrainConfig(env=env, loss_type="btrpo", btrpo_beta=0.05, mode="standard_pbrs_no_trunc", num_envs=8, rollout_len=16, num_updates=4),
        V2TrainConfig(env=env, loss_type="equipo", mode="iv_aprp", adv_norm_mode="none", center_adv=True, return_rms_critic=True, adaptive_tau=True, num_envs=8, rollout_len=16, num_updates=4),
    ):
        m = train_multi_seed_v2(cfg, [0, 1])
        assert jnp.all(jnp.isfinite(m["mean_true_episode_return"]))
        assert jnp.all(jnp.isfinite(m["frac_ratio_clipped"]))
        assert jnp.all(jnp.isfinite(m["state_offset_ratio"]))


def test_equipo_v2_invariance_coercivity_and_smoke():
    """Verify EQUIPO v2 exact baseline invariance, ratio-hinge coercivity, scale invariance, and smoke."""
    import torch
    import torch.nn.functional as F
    from src.rl.torch_pixel_ppo import (
        TorchPixelConfig,
        bhattacharyya_torch,
        fast_nn_diff_feat_torch,
        policy_objective_torch,
        train_minatar_torch_single_seed,
    )
    from src.experiments.run_dgx_benchmarks import _cont_obj, _gauss_db, _gauss_kl

    # 1. Exact baseline-shift invariance of equipo_v2 (discrete, full expectation on simplex)
    torch.manual_seed(0)
    K = 16
    old_logits = torch.randn(K)
    old_lp = F.log_softmax(old_logits, dim=-1)
    pi_old = torch.exp(old_lp)
    adv_base = torch.randn(K)
    z0 = (old_logits + 0.3 * torch.randn(K)).detach()
    grads = []
    for db in (0.0, 5.0, -5.0):
        z = z0.clone().requires_grad_(True)
        lp = F.log_softmax(z, dim=-1)
        ratio = torch.exp(lp - old_lp)
        db_div = bhattacharyya_torch(old_lp, lp).expand(K)
        obj = policy_objective_torch("equipo_v2", ratio, adv_base + db, 0.2, bhat_div=db_div, beta_tr=0.5, hinge_coef=1.0)
        loss = -torch.sum(pi_old * obj)
        loss.backward()
        grads.append(z.grad.detach().clone())
    for g in grads[1:]:
        cos = float(F.cosine_similarity(grads[0][None], g[None]).item())
        assert cos > 0.999999, f"Expected exact baseline invariance cos=1.0, got {cos}"

    # 2. Ratio-hinge coercivity: as r -> inf, equipo_v2 -> -inf (bounded above), unlike pure D_B
    r_big = torch.tensor([1.0, 2.0, 10.0, 100.0])
    adv_pos = torch.full_like(r_big, 2.0)
    db_small = torch.full_like(r_big, 0.05)
    kl_small = torch.full_like(r_big, 0.05)
    vals_v2 = _cont_obj("equipo_v2", r_big, adv_pos, 0.2, 1.0, 1.0, kl_small, kl_small, db_small, beta_tr=0.1, hinge_coef=1.0)
    assert float(vals_v2[-1]) < -1e4, f"Expected coercive negative objective at r=100, got {vals_v2[-1]}"

    # 3. fast_nn_diff_feat_torch constant-shift invariance and positive-scale equivariance
    feat = torch.randn(64, 32)
    adv = torch.randn(64)
    tids = torch.arange(4).repeat(16)
    s1 = float(fast_nn_diff_feat_torch(feat, adv, traj_ids=tids).item())
    s_shift = float(fast_nn_diff_feat_torch(feat, adv + 99.0, traj_ids=tids).item())
    s_scale = float(fast_nn_diff_feat_torch(feat, 100.0 * adv, traj_ids=tids).item())
    assert abs(s1 - s_shift) < 1e-4, f"Shift mismatch: {s1} vs {s_shift}"
    assert abs(s_scale / s1 - 100.0) < 1e-3, f"Scale mismatch: {s_scale / s1}"

    # 4. MinAtar smoke run with scale_decoupled equipo_v2
    cfg = TorchPixelConfig(
        env_name="breakout", num_actions=9, loss_type="equipo_v2", adv_norm_mode="none",
        center_adv=True, return_rms_critic=True, scale_decoupled=True, hinge_coef=1.0,
        num_envs=8, rollout_len=16, num_updates=4,
    )
    h = train_minatar_torch_single_seed(cfg, seed=0)
    assert np.all(np.isfinite(h["exact_kl"])) and np.all(np.isfinite(h["mean_tau"]))

    # 5. JAX discrete + continuous (shared & separate) equipo_v2 smoke runs
    uenv = UWallGridWorldEnv(num_dummy_actions=12, potential="deceptive_euclidean")
    m_d = train_multi_seed_v2(
        V2TrainConfig(
            env=uenv, loss_type="equipo_v2", mode="gls_bc_aprp", adv_norm_mode="none",
            center_adv=True, return_rms_critic=True, scale_decoupled=True, hinge_coef=1.0,
            shaping_coef=10.0, num_envs=8, rollout_len=16, num_updates=4,
        ),
        [0, 1],
    )
    assert jnp.all(jnp.isfinite(m_d["mean_true_episode_return"]))
    for shared in (True, False):
        m_c = train_continuous_multi_seed(
            ContTrainConfig(
                env=PendulumContinuousJAX(), shared_trunk=shared,
                loss_type="equipo_v2", mode="gls_bc_aprp", adv_norm_mode="none",
                center_adv=True, return_rms_critic=True, scale_decoupled=True, hinge_coef=1.0,
                num_envs=8, rollout_len=16, num_updates=4, hidden_dim=32,
            ),
            [0, 1],
        )
        assert jnp.all(jnp.isfinite(m_c["mean_true_episode_return"]))

    # 6. Verify _compute_gae_stress GLS-BC-APRP recovers exact slope eta* on synthetic rollout
    from src.experiments.run_dgx_stress import _compute_gae_stress
    rng = np.random.default_rng(11)
    T, N = 32, 8
    gamma = 0.99
    phi = rng.normal(size=(T, N)).astype(np.float32)
    phi_last = rng.normal(size=(N,)).astype(np.float32)
    done = np.zeros((T, N), dtype=np.float32)
    valid = np.ones((T, N), dtype=np.float32)
    eta_true, c_true = 3.5, -1.2
    v = rng.normal(size=(T, N)).astype(np.float32)
    v_last = rng.normal(size=(N,)).astype(np.float32)
    v_star = v + eta_true * phi + c_true
    v_star_last = v_last + eta_true * phi_last + c_true
    v_next = np.vstack([v_star[1:], v_star_last[None, :]])
    true_r = (v_star - gamma * v_next).astype(np.float32)
    _, _, eta_hat = _compute_gae_stress(
        true_r, true_r, v, v_last, phi, phi_last, done, gamma, 0.95, use_gls_aprp=True, valid=valid
    )
    assert abs(eta_hat - eta_true) < 1e-3, f"Expected eta_hat={eta_true}, got {eta_hat}"


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())
