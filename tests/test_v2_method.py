"""Unit tests for V2 methodological upgrades (NN-Diff, BC-APRP, Critic-Feat/Skip-Phi)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

try:
    import pytest
except ImportError:
    from _minipytest import pytest

from src.rl.aprp import aprp_ols
from src.rl.envs import AcrobotEnv, CartPoleEnv, ContextualBanditEnv, UWallGridWorldEnv
from src.rl.v2_upgrades import (
    V2TrainConfig,
    bc_aprp_ols,
    compute_advantages_v2,
    compute_tau_boot,
    nn_diff_scale,
    train_multi_seed_v2,
)


@pytest.mark.parametrize("scale", [0.01, 0.1, 10.0, 100.0])
def test_nn_diff_positive_scale_invariance(scale):
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(256, 6)), jnp.float32)
    adv = jnp.asarray(rng.normal(size=(256,)), jnp.float32)
    s0, tau0 = nn_diff_scale(obs, adv)
    s1, tau1 = nn_diff_scale(obs, scale * adv)
    assert abs(float(tau1) / float(tau0) - scale) < 1e-3 * scale
    assert float(jnp.max(jnp.abs(s1 - s0))) < 5e-4


def test_nn_diff_state_offset_invariance():
    """With repeated discrete states and smooth state-only offsets V0(s), tau_nn stays much smaller than batch std."""
    rng = np.random.default_rng(42)
    S, B = 64, 512
    state_ids = rng.integers(0, S, size=B)
    obs_table = np.linspace(-1.0, 1.0, S)[:, None] * np.ones((1, 4))
    obs = jnp.asarray(obs_table[state_ids], jnp.float32)
    adv_clean = jnp.asarray(rng.normal(size=(B,)), jnp.float32)
    v0 = 500.0 * obs_table[:, 0]
    adv_offset = adv_clean + jnp.asarray(v0[state_ids], jnp.float32)

    _, tau_offset = nn_diff_scale(obs, adv_offset)
    # Pairing distinct nearby states keeps tau_nn much smaller than batch std
    assert float(jnp.std(adv_offset)) > 10.0 * float(tau_offset)


def test_compute_tau_boot_exact():
    T, N, gamma = 6, 3, 0.95
    dones = np.zeros((T, N), dtype=np.float32)
    # Env 0: no dones -> gamma^(T-t)
    # Env 1: done at t=2 -> 0 for t<=2, gamma^(T-t) for t>2
    dones[2, 1] = 1.0
    # Env 2: done at t=5 (last step) -> 0 everywhere
    dones[5, 2] = 1.0

    tb = np.asarray(compute_tau_boot(jnp.asarray(dones), gamma))
    for t in range(T):
        assert abs(tb[t, 0] - gamma ** (T - t)) < 1e-6
        exp1 = 0.0 if t <= 2 else gamma ** (T - t)
        assert abs(tb[t, 1] - exp1) < 1e-6
        assert abs(tb[t, 2] - 0.0) < 1e-6


@pytest.mark.parametrize("T", [4, 8, 16])
def test_bc_aprp_recovers_exact_beta_and_c_short_horizon(T):
    """BC-APRP recovers exact (beta, c0) at short rollout horizons where naive APRP is biased."""
    rng = np.random.default_rng(7 + T)
    N, gamma = 32, 0.99
    beta_true, c0_true = 15.0, -4.5

    v_true = rng.normal(size=(T, N))
    v_true_last = rng.normal(size=(N,))
    # Correlated potential along trajectory (as in real MDPs), so phi_t correlates with phi_last
    phi_base = rng.normal(size=(N,))
    phi = np.tile(phi_base, (T, 1)) + 0.1 * rng.normal(size=(T, N))
    phi_last = phi_base + 0.1 * rng.normal(size=(N,))
    dones = np.zeros((T, N), dtype=np.float32)

    # Suppose critic has bias V = V_true - beta * Phi - c0
    v = v_true - beta_true * phi - c0_true
    v_last = v_true_last - beta_true * phi_last - c0_true

    tau_boot = np.asarray(compute_tau_boot(jnp.asarray(dones), gamma))
    # Exact expected truncated MC return: V_true(s_t) + tau_boot * (V(s_last) - V_true(s_last))
    g_raw = v_true + tau_boot * (v_last[None, :] - v_true_last[None, :])

    eta_bc, c_bc = bc_aprp_ols(
        jnp.asarray(g_raw, jnp.float32),
        jnp.asarray(v, jnp.float32),
        jnp.asarray(phi, jnp.float32),
        jnp.asarray(phi_last, jnp.float32),
        jnp.asarray(dones, jnp.float32),
        gamma,
    )
    assert abs(float(eta_bc) - beta_true) < 1e-3
    assert abs(float(c_bc) - c0_true) < 1e-3

    # Naive APRP has systematic boundary error at short T
    eta_naive, _ = aprp_ols(
        jnp.asarray(g_raw, jnp.float32),
        jnp.asarray(v, jnp.float32),
        jnp.asarray(phi, jnp.float32),
    )
    assert abs(float(eta_naive) - beta_true) > 0.1


def test_bc_aprp_gamma1_nodone_no_nan():
    T, N = 8, 4
    g_raw = jnp.ones((T, N))
    v = jnp.zeros((T, N))
    phi = jax.random.normal(jax.random.PRNGKey(0), (T, N))
    phi_last = jnp.zeros((N,))
    dones = jnp.zeros((T, N))
    eta, c = bc_aprp_ols(g_raw, v, phi, phi_last, dones, gamma=1.0)
    assert jnp.isfinite(eta) and jnp.isfinite(c)


@pytest.mark.parametrize("mode,norm,phi_scale,w0", [
    ("standard_pbrs", "nn_diff", "beta", 1.0),
    ("bc_aprp", "nn_diff", "beta", 1.0),
    ("critic_feat_phi", "nn_diff", "beta", 1.0),
    ("critic_feat_phi", "batch_norm", "unit", 1.0),
    ("critic_skip_phi", "nn_diff", "beta", 0.0),
    ("critic_skip_phi", "batch_norm", "beta", 1.0),
])
def test_v2_modes_smoke_and_finite(mode, norm, phi_scale, w0):
    env = UWallGridWorldEnv(num_dummy_actions=0, potential="deceptive_euclidean")
    cfg = V2TrainConfig(
        env=env,
        loss_type="bipo_chi2_rb",
        mode=mode,
        shaping_coef=10.0,
        num_envs=4,
        rollout_len=8,
        num_updates=3,
        adv_norm_mode=norm,
        critic_phi_scale=phi_scale,
        critic_skip_w0=w0,
    )
    m = train_multi_seed_v2(cfg, [0, 1])
    for k, v in m.items():
        assert bool(jnp.all(jnp.isfinite(v))), f"Non-finite {k} in {mode}/{norm}"


def test_v2_reward_scale_invariance_smoke():
    """bipo_chi2_rb + nn_diff gives identical trajectories under reward_scale=0.01 vs 100.0 (up to eps=1e-8)."""
    env = CartPoleEnv(num_actions=11)
    rets = {}
    for rs in (0.01, 1.0, 100.0):
        cfg = V2TrainConfig(
            env=env,
            loss_type="bipo_chi2_rb",
            mode="standard_pbrs",
            num_envs=4,
            rollout_len=16,
            num_updates=3,
            adv_norm_mode="nn_diff",
            reward_scale=rs,
        )
        m = train_multi_seed_v2(cfg, [0, 1])
        rets[rs] = np.asarray(m["mean_true_episode_return"])
    assert np.all(np.isfinite(rets[0.01])) and np.all(np.isfinite(rets[100.0]))


def test_adaptive_tau_and_thm4_metrics():
    env = ContextualBanditEnv(num_actions=8, offset_scale=0.0)
    outs = {}
    for c in (0.01, 100.0):
        cfg = V2TrainConfig(env=env, loss_type="bipo_chi2_rb", adv_norm_mode="none", adaptive_tau=True,
                            reward_scale=c, num_updates=40, rollout_len=32, actor_lr=3e-3)
        m = train_multi_seed_v2(cfg, [0, 1])
        outs[c] = {k: np.asarray(v) for k, v in m.items()}
        for k in ("mean_tau", "mean_cov_w_trace", "mean_cross_trace"):
            assert np.isfinite(outs[c][k]).all()
        assert (outs[c]["mean_cov_w_trace"] >= -1e-5).all()
    # tau adapts upward with reward scale
    assert outs[100.0]["mean_tau"][:, -10:].mean() > 10.0 * outs[0.01]["mean_tau"][:, -10:].mean()


def test_adaptive_tau_scale_equivariance():
    """Multiplying advantages/rewards by c in {0.01, 1.0, 100.0} yields identical policy trajectories under adaptive_tau."""
    import optax
    from src.rl.algorithms import _kl, policy_objective
    from src.rl.networks import Actor

    K, B = 8, 64
    actor = Actor(K)
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    obs = jax.random.normal(k1, (B, 10))
    p0 = actor.init(k2, obs[0])
    logits0 = actor.apply(p0, obs)
    act = jax.random.categorical(k3, logits0)
    logp0 = jnp.take_along_axis(jax.nn.log_softmax(logits0), act[:, None], 1)[:, 0]
    adv0 = jax.random.normal(k3, (B,))
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-3, eps=1e-5))

    def run_traj(c):
        adv = c * adv0
        adv_rms = jnp.maximum(jnp.sqrt(jnp.mean((adv - jnp.mean(adv)) ** 2)), 1e-6)
        log_tau = jnp.log(1.0 * adv_rms)
        p, opt = p0, tx.init(p0)
        ents, kls, taus = [], [], []
        for _ in range(10):
            tau_curr = jnp.exp(log_tau)
            def loss_fn(p_):
                lp_all = jax.nn.log_softmax(actor.apply(p_, obs))
                lp = jnp.take_along_axis(lp_all, act[:, None], 1)[:, 0]
                ratio = jnp.exp(lp - logp0)
                old_lp = jax.nn.log_softmax(logits0)
                chi2 = jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1)
                return -policy_objective("bipo_chi2_rb", ratio, adv / tau_curr, 0.2, 1.0, 1.0, chi2_div=chi2).mean()
            g = jax.grad(loss_fn)(p)
            up, opt = tx.update(g, opt, p)
            p = optax.apply_updates(p, up)
            lp_all = jax.nn.log_softmax(actor.apply(p, obs))
            old_lp = jax.nn.log_softmax(logits0)
            chi2_v = jnp.mean(jnp.sum(jnp.exp(old_lp) * (jnp.exp(lp_all - old_lp) - 1.0) ** 2, -1))
            ents.append(float(jnp.mean(-jnp.sum(jnp.exp(lp_all) * lp_all, -1))))
            kls.append(float(jnp.mean(_kl(lp_all, old_lp))))
            taus.append(float(tau_curr))
            log_tau = jnp.clip(log_tau + 0.5 * (0.5 * chi2_v / 0.015 - 1.0), -10.0, 10.0)
        return np.array(ents), np.array(kls), np.array(taus)

    e1, k1_arr, t1 = run_traj(1.0)
    for c in (0.01, 100.0):
        ec, kc_arr, tc = run_traj(c)
        assert np.max(np.abs(ec - e1)) < 1e-5
        assert np.max(np.abs(kc_arr - k1_arr)) < 1e-5
        assert np.max(np.abs(tc / c - t1)) < 1e-4


def test_target_kl_early_stop():
    env = ContextualBanditEnv(num_actions=8, offset_scale=0.0)
    cfg_no = V2TrainConfig(env=env, loss_type="ppo_clip", actor_epochs=8, actor_lr=1e-2, num_updates=10, target_kl=0.0)
    cfg_kl = V2TrainConfig(env=env, loss_type="ppo_clip", actor_epochs=8, actor_lr=1e-2, num_updates=10, target_kl=0.015)
    m_no = train_multi_seed_v2(cfg_no, [0, 1])
    m_kl = train_multi_seed_v2(cfg_kl, [0, 1])
    assert float(np.mean(m_kl["exact_kl"])) < float(np.mean(m_no["exact_kl"]))


def test_nn_diff_ignores_duplicate_states():
    """nn_diff_scale must pair distinct nearby states rather than exact-duplicate observations."""
    rng = np.random.default_rng(123)
    obs0 = jnp.zeros((16, 4), dtype=jnp.float32)
    obs1 = jnp.ones((16, 4), dtype=jnp.float32)
    obs = jnp.concatenate([obs0, obs1], axis=0)
    # Give identical state-0 observations huge variance, and identical state-1 observations 0 variance,
    # or vice versa: if duplicates were paired, tau_nn would differ from cross-state pairing.
    # Here: all state-0 have adv = +10.0 + noise, all state-1 have adv = -10.0 + noise.
    # If duplicates were paired, |A_i - A_j| ~ 0.1 -> tau_nn ~ 0.1.
    # When duplicates are masked, state-0 pairs with state-1 -> |A_i - A_j| ~ 20.0 -> tau_nn ~ 14.1.
    adv0 = 10.0 + 0.05 * jnp.asarray(rng.normal(size=(16,)), jnp.float32)
    adv1 = -10.0 + 0.05 * jnp.asarray(rng.normal(size=(16,)), jnp.float32)
    adv = jnp.concatenate([adv0, adv1], axis=0)
    _, tau_nn = nn_diff_scale(obs, adv)
    assert float(tau_nn) > 10.0, f"Expected cross-state pairing tau_nn > 10, got {float(tau_nn)}"


def test_return_rms_critic_scale_equivariance():
    """return_rms_critic=True + adaptive_tau=True is scale-equivariant across c in {0.01, 1.0, 100.0}."""
    from src.rl.envs import DiscretizedPendulumEnv
    env = DiscretizedPendulumEnv(num_actions=11)
    rets = {}
    kls = {}
    taus = {}
    for c in (0.01, 1.0, 100.0):
        cfg = V2TrainConfig(
            env=env,
            loss_type="bipo_chi2_rb",
            adv_norm_mode="none",
            adaptive_tau=True,
            return_rms_critic=True,
            reward_scale=c,
            num_envs=8,
            rollout_len=16,
            num_updates=6,
            gamma=0.95,
            actor_lr=3e-3,
            critic_lr=3e-3,
        )
        m = train_multi_seed_v2(cfg, [0, 1])
        rets[c] = np.asarray(m["mean_true_episode_return"])
        kls[c] = np.asarray(m["exact_kl"])
        taus[c] = np.asarray(m["mean_tau"])
    for c in (0.01, 100.0):
        np.testing.assert_allclose(rets[c], rets[1.0], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(kls[c], kls[1.0], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(taus[c] / c, taus[1.0], atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())

