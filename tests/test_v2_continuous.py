"""Tests for continuous-action Diagonal Gaussian Actor-Critics & pure-JAX envs."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np

try:
    import pytest
except ImportError:
    from _minipytest import pytest

from src.rl import envs as E
from src.rl.continuous_gaussian import (
    ContTrainConfig,
    MountainCarContinuousJAX,
    MultiJointSwimmerJAX,
    PendulumContinuousJAX,
    Reacher2DJAX,
    _compiled_continuous,
    compute_continuous_advantages,
    gaussian_chi2,
    gaussian_entropy,
    gaussian_kl,
    gaussian_log_prob,
    nn_diff_scale,
    train_continuous_multi_seed,
)


ALL_CONT_ENVS = [
    PendulumContinuousJAX(potential="upright"),
    MountainCarContinuousJAX(potential="energy"),
    MountainCarContinuousJAX(potential="deceptive_position"),
    Reacher2DJAX(potential="tip_dist"),
    Reacher2DJAX(potential="deceptive_joint"),
    MultiJointSwimmerJAX(num_joints=2),
    MultiJointSwimmerJAX(num_joints=6),
    MultiJointSwimmerJAX(num_joints=12),
]


@pytest.mark.parametrize("env", ALL_CONT_ENVS, ids=lambda e: f"{type(e).__name__}-d{e.action_dim}-{e.potential_name}")
def test_continuous_env_api_rollout(env):
    p = E.EnvParams(0.5, 0.99)
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    assert obs.shape == (env.obs_dim,)

    def body(c, k):
        obs_, st_ = c
        a = jax.random.uniform(k, (env.action_dim,), minval=-1.0, maxval=1.0)
        obs_n, st_n, r, d, info = E.auto_step(env, jax.random.fold_in(k, 1), st_, a, p)
        return (obs_n, st_n), (r, d, info)

    _, (r, d, info) = jax.lax.scan(body, (obs, st), jax.random.split(jax.random.PRNGKey(1), 350))
    for k in ("true_reward", "potential_s", "potential_next_s", "episode_return", "episode_done"):
        assert k in info and np.all(np.isfinite(np.asarray(info[k], np.float32)))
    assert np.isfinite(np.asarray(r)).all()
    assert bool(d.any())
    nd = ~np.asarray(d)
    exp = np.asarray(info["true_reward"]) + 0.5 * (
        0.99 * np.asarray(info["potential_next_s"]) - np.asarray(info["potential_s"])
    )
    np.testing.assert_allclose(np.asarray(r)[nd], exp[nd], atol=1e-4)


def test_mountaincar_continuous_goal_reward():
    mc = MountainCarContinuousJAX()
    _, st = mc.reset(jax.random.PRNGKey(0))
    st["inner"] = jnp.array([0.44, 0.05], dtype=jnp.float32)
    _, _, r, d, info = mc.step(jax.random.PRNGKey(0), st, jnp.array([0.5], dtype=jnp.float32))
    assert bool(d)
    expected = 100.0 - 0.1 * (0.5 ** 2)
    np.testing.assert_allclose(float(r), expected, atol=1e-4)


def test_swimmer_anisotropic_propulsion():
    env = MultiJointSwimmerJAX(num_joints=6)
    _, st = env.reset(jax.random.PRNGKey(0))
    for t in range(80):
        phase = 0.25 * t
        u = jnp.sin(phase - jnp.arange(6, dtype=jnp.float32) * 0.8)
        _, st, r, _, _ = env.step(jax.random.PRNGKey(t), st, u)
    vx = float(st["inner"][1 + 6])
    assert vx > 0.01, f"Expected forward propulsion vx > 0.01, got {vx}"


def test_gaussian_kl_and_chi2_exactness_and_blowup():
    mu0 = jnp.array([0.2, -0.3])
    ls0 = jnp.array([-0.4, -0.2])
    mu1 = jnp.array([0.35, -0.1])
    ls1 = jnp.array([-0.3, -0.15])  # var1 < 2 * var0

    kl_zero = gaussian_kl(mu0, ls0, mu0, ls0)
    np.testing.assert_allclose(float(kl_zero), 0.0, atol=1e-6)
    assert float(gaussian_kl(mu1, ls1, mu0, ls0)) > 0.0

    chi2_exact, blowup = gaussian_chi2(mu1, ls1, mu0, ls0, safe_barrier=False)
    assert not bool(blowup)
    # Monte Carlo verification of chi2(N1 || N0) = E_{N0}[(p1/p0 - 1)^2]
    key = jax.random.PRNGKey(42)
    samples = mu0 + jnp.exp(ls0) * jax.random.normal(key, (100000, 2))
    log_r = gaussian_log_prob(samples, mu1, ls1) - gaussian_log_prob(samples, mu0, ls0)
    chi2_mc = jnp.mean((jnp.exp(log_r) - 1.0) ** 2)
    np.testing.assert_allclose(float(chi2_exact), float(chi2_mc), rtol=0.05)

    # Variance-doubling blow-up boundary: sigma1^2 >= 2 * sigma0^2
    ls_blow = ls0 + 0.5 * math.log(2.1)
    chi2_inf, blowup_true = gaussian_chi2(mu1, ls_blow, mu0, ls0, safe_barrier=False)
    assert bool(blowup_true) and jnp.isinf(chi2_inf)

    chi2_safe, blowup_safe = gaussian_chi2(mu1, ls_blow, mu0, ls0, safe_barrier=True)
    assert bool(blowup_safe) and jnp.isfinite(chi2_safe)


def test_nn_diff_and_bc_aprp():
    rng = np.random.RandomState(0)
    obs = jnp.asarray(rng.uniform(-1, 1, (512, 3)), jnp.float32)
    adv_clean = jnp.asarray(rng.randn(512), jnp.float32)
    state_offset = 10.0 * jnp.sin(obs[:, 0]) + 5.0 * obs[:, 1]
    tau_clean = float(nn_diff_scale(obs, adv_clean))
    tau_biased = float(nn_diff_scale(obs, adv_clean + state_offset))
    # Unlike batch std (which explodes with state_offset), nn_diff_scale stays O(1)
    assert tau_biased < 2.5 * tau_clean
    assert float(jnp.std(adv_clean + state_offset)) > 5.0 * tau_biased

    # BC-APRP scale invariance and zero constant-c leakage
    T, N = 16, 4
    true_r = jnp.asarray(rng.randn(T, N), jnp.float32)
    v = jnp.asarray(rng.randn(T, N), jnp.float32)
    v_last = jnp.asarray(rng.randn(N), jnp.float32)
    phi = jnp.asarray(rng.randn(T, N), jnp.float32)
    phi_last = jnp.asarray(rng.randn(N), jnp.float32)
    dones = jnp.asarray(rng.rand(T, N) < 0.2)
    res1 = compute_continuous_advantages("bc_aprp", true_r, true_r, v, v_last, phi, phi_last, dones, 0.99, 0.95)
    res2 = compute_continuous_advantages("bc_aprp", true_r, true_r, v, v_last, 5.0 * phi, 5.0 * phi_last, dones, 0.99, 0.95)
    np.testing.assert_allclose(np.asarray(res1["adv"]), np.asarray(res2["adv"]), atol=1e-3)


def test_continuous_train_smoke():
    env = PendulumContinuousJAX()
    for shared in (True, False):
        for loss in ("ppo_clip", "spo", "bipo_kl_rb", "bipo_chi2_rb_safe"):
            cfg = ContTrainConfig(
                env=env,
                loss_type=loss,
                shared_trunk=shared,
                adv_norm_mode="nn_diff" if loss == "bipo_kl_rb" else "batch_norm",
                num_envs=4,
                rollout_len=32,
                num_updates=3,
                epochs=2,
                actor_epochs=2,
                critic_epochs=2,
                num_minibatches=2,
            )
            m = train_continuous_multi_seed(cfg, [0, 1])
            assert m["mean_true_episode_return"].shape == (2, 3)
            assert np.isfinite(np.asarray(m["mean_true_episode_return"])).all()
    _compiled_continuous.cache_clear()
    jax.clear_caches()


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())

