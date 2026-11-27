"""Smoke tests for src/rl/deep_benchmarks.py (Atari ALE + Pure-JAX Pixel ConvNet)."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tests._minipytest import pytest, run_all  # noqa: E402
from src.rl import deep_benchmarks as D  # noqa: E402
from src.rl.envs import EnvParams  # noqa: E402


def test_shared_networks_shapes():
    k = jax.random.PRNGKey(0)
    mlp = D.SharedMLPActorCritic(num_actions=18, hidden=256)
    p = mlp.init(k, jnp.zeros((4, 256)))
    logits, val = mlp.apply(p, jnp.zeros((4, 256)))
    assert logits.shape == (4, 18) and val.shape == (4,)

    cnn42 = D.SharedNatureCNNActorCritic(num_actions=18, hidden=256, small_input=True)
    p42 = cnn42.init(k, jnp.zeros((2, 42, 42, 4)))
    l42, v42 = cnn42.apply(p42, jnp.zeros((2, 42, 42, 4)))
    assert l42.shape == (2, 18) and v42.shape == (2,)

    conv = D.SharedConvActorCritic(num_actions=5, hidden=128, critic_feat_phi=True)
    pc = conv.init(k, jnp.zeros((3, 10, 10, 4)), phi=jnp.zeros((3,)))
    lc, vc = conv.apply(pc, jnp.zeros((3, 10, 10, 4)), phi=jnp.ones((3,)))
    assert lc.shape == (3, 5) and vc.shape == (3,)


def test_nn_diff_positive_scale_invariance():
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(64, 16)), jnp.float32)
    adv = jnp.asarray(rng.normal(size=(64,)), jnp.float32) + 5.0 * jnp.sin(obs[:, 0])
    s1, tau1 = D.process_advantages_v2("nn_diff", adv, adv, obs)
    s2, tau2 = D.process_advantages_v2("nn_diff", 100.0 * adv, 100.0 * adv, obs)
    assert np.allclose(np.asarray(tau2) / np.asarray(tau1), 100.0, rtol=1e-4)
    assert np.allclose(np.asarray(s1), np.asarray(s2), atol=1e-4)


def test_bc_aprp_potential_scale_invariance():
    rng = np.random.default_rng(1)
    T, N = 16, 8
    r = jnp.asarray(rng.normal(size=(T, N)), jnp.float32)
    v = jnp.asarray(rng.normal(size=(T, N)), jnp.float32)
    v_last = jnp.asarray(rng.normal(size=(N,)), jnp.float32)
    phi = jnp.asarray(rng.normal(size=(T, N)), jnp.float32)
    phi_last = jnp.asarray(rng.normal(size=(N,)), jnp.float32)
    dones = jnp.zeros((T, N), jnp.float32).at[7, 2].set(1.0)
    res1 = D.bc_aprp_advantages(r, v, v_last, phi, phi_last, dones, 0.99, 0.95)
    res2 = D.bc_aprp_advantages(r, v, v_last, 10.0 * phi, 10.0 * phi_last, dones, 0.99, 0.95)
    assert np.allclose(np.asarray(res1["adv"]), np.asarray(res2["adv"]), atol=1e-4)


def test_pixel_jax_envs_and_conv_train():
    params = EnvParams(0.0, 0.99)
    for env in (D.BreakoutPixelJAX(num_actions=3), D.AsterixPixelJAX(num_actions=5)):
        obs, st = env.reset(jax.random.PRNGKey(0), params)
        assert obs.shape == (10, 10, 4)
        for a in range(env.num_actions):
            nobs, nst, r, done, _ = env.step(jax.random.PRNGKey(a + 1), st, jnp.int32(a), params)
            assert nobs.shape == (10, 10, 4) and jnp.isfinite(r)
            _ = env.potential(nst)

    for mode, adv_mode, loss in [
        ("standard_pbrs", "batch_norm", "ppo_clip"),
        ("standard_pbrs", "nn_diff", "bipo_chi2_rb"),
        ("critic_feat_phi", "batch_norm", "ppo_clip"),
        ("bc_aprp", "batch_norm", "ppo_clip"),
    ]:
        cfg = D.ConvTrainConfig(
            env=D.AsterixPixelJAX(num_actions=5),
            loss_type=loss,
            mode=mode,
            shaping_coef=10.0 if mode != "standard_pbrs" or loss == "ppo_clip" else 0.0,
            num_envs=8,
            rollout_len=16,
            num_updates=3,
            adv_norm_mode=adv_mode,
        )
        out = D.train_convnet_multi_seed(cfg, [0, 1])
        assert out["mean_true_episode_return"].shape == (2, 3)
        assert all(np.isfinite(np.asarray(v)).all() for v in out.values())


def test_atari_ale_smoke():
    for obs_mode in ("ram", "pixel42"):
        cfg = D.AtariConfig(
            env_id="ALE/Boxing-v5",
            obs_mode=obs_mode,
            loss_type="bipo_chi2_rb",
            adv_norm_mode="nn_diff",
            num_envs=4,
            rollout_len=32,
            total_steps=128,
            num_minibatches=2,
        )
        res = D.train_atari_single_seed(cfg, seed=0)
        assert res["num_actions"] == 18
        assert len(res["mean_true_episode_return"]) == 1
        assert np.isfinite(res["critic_residual_std"][0])
        assert np.isfinite(res["tau_nn"][0])


if __name__ == "__main__":
    run_all(globals())
