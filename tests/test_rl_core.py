import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np
try:
    import pytest
except ImportError:  # no pytest in .conda_env: use the tiny stand-in
    from _minipytest import pytest

from src.rl import envs as E
from src.rl.algorithms import LOSSES, TrainConfig, policy_objective, train_multi_seed
from src.rl.aprp import aprp_ols, compute_advantages, gae, mc_returns

ALL_ENVS = [
    E.ContextualBanditEnv(num_actions=16, potential="offset"),
    E.ContextualBanditEnv(num_actions=128),
    E.UWallGridWorldEnv(potential="bfs_optimal", num_dummy_actions=8),
    E.UWallGridWorldEnv(potential="deceptive_euclidean"),
    E.UWallGridWorldEnv(potential="oscillatory"),
    E.CartPoleEnv(2, potential="helpful_angle"),
    E.CartPoleEnv(11, potential="deceptive_pos"),
    E.AcrobotEnv(potential="height"),
    E.MountainCarSparseEnv(3, potential="energy"),
    E.MountainCarSparseEnv(11, potential="deceptive_position"),
    E.DiscretizedPendulumEnv(81, potential="upright"),
]


@pytest.mark.parametrize("env", ALL_ENVS, ids=lambda e: f"{type(e).__name__}-K{e.num_actions}")
def test_env_api_rollout(env):
    p = E.EnvParams(0.5, 0.99)
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    assert obs.shape == (env.obs_dim,)
    def body(c, k):
        obs, st = c
        a = jax.random.randint(k, (), 0, env.num_actions)
        obs, st, r, d, info = E.auto_step(env, jax.random.fold_in(k, 1), st, a, p)
        return (obs, st), (r, d, info)
    _, (r, d, info) = jax.lax.scan(body, (obs, st), jax.random.split(jax.random.PRNGKey(1), 600))
    for k in ("true_reward", "potential_s", "potential_next_s", "episode_return", "episode_done"):
        assert k in info and np.all(np.isfinite(np.asarray(info[k], np.float32)))
    assert np.isfinite(np.asarray(r)).all()
    assert bool(d.any()) or env.horizon > 600
    # shaping identity (non-terminal steps)
    nd = ~np.asarray(d)
    exp = np.asarray(info["true_reward"]) + 0.5 * (0.99 * np.asarray(info["potential_next_s"]) - np.asarray(info["potential_s"]))
    np.testing.assert_allclose(np.asarray(r)[nd], exp[nd], atol=1e-4)


def test_uwall_geometry():
    env = E.UWallGridWorldEnv(potential="bfs_optimal")
    assert env.bfs_start_dist > 3  # must route around the wall (euclid = 3)
    p = E.EnvParams()
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    # moving "up" (y+1) into wall base stays put
    _, st2, r, d, _ = env.step(jax.random.PRNGKey(0), st, jnp.int32(0), p)
    assert tuple(np.asarray(st2["inner"])) == (4, 3)
    # optimal path reaches goal with +1
    path = [1, 1, 3, 3, 0, 0, 0, 0, 0, 2, 2]
    s = st; tot = 0.0
    for a in path:
        _, s, r, d, info = env.step(jax.random.PRNGKey(0), s, jnp.int32(a), p)
        tot += float(r)
    assert tot == 1.0 and bool(d) and tuple(np.asarray(s["inner"])) == (4, 6)
    assert E.UWallGridWorldEnv(potential="bfs_optimal").phi_table.min() >= -1.0


def test_mountaincar_sparse_and_cartpole():
    mc = E.MountainCarSparseEnv(3)
    _, st = mc.reset(jax.random.PRNGKey(0))
    st["inner"] = jnp.array([0.49, 0.07])
    _, _, r, d, _ = mc.step(jax.random.PRNGKey(0), st, jnp.int32(2))
    assert float(r) == 1.0 and bool(d)
    cp = E.CartPoleEnv(2)
    _, st = cp.reset(jax.random.PRNGKey(0))
    for _ in range(100):  # constant push falls over
        _, st, r, d, _ = cp.step(jax.random.PRNGKey(0), st, jnp.int32(1))
        if bool(d): break
    assert bool(d) and int(st["t"]) < 100


def test_aprp_beta_scale_invariance():
    rng = np.random.RandomState(0)
    phi = jnp.asarray(rng.randn(512), jnp.float32)
    g = jnp.asarray(rng.randn(512) + 2.0 * np.asarray(phi) + 1.0, jnp.float32)
    v = jnp.asarray(rng.randn(512) * 0.1, jnp.float32)
    base = None
    for beta in (1.0, 0.1, 7.0, -3.0):
        eta, c = aprp_ols(g, v, beta * phi)
        veff = v + eta * beta * phi + c
        if base is None: base = veff
        np.testing.assert_allclose(np.asarray(veff), np.asarray(base), atol=1e-3)
    eta1, _ = aprp_ols(g, v, phi)
    assert abs(float(eta1) - 2.0) < 0.15
    # end-to-end advantages invariant
    T, N = 16, 4
    r = jnp.asarray(rng.randn(T, N), jnp.float32); vv = jnp.asarray(rng.randn(T, N), jnp.float32)
    ph = jnp.asarray(rng.randn(T, N), jnp.float32); d = jnp.asarray(rng.rand(T, N) < 0.1)
    outs = [compute_advantages("aprp", r, r * 99, vv, vv[0], b * ph, b * ph[0], d, 0.99, 0.95)["adv"] for b in (1.0, 5.0, -2.0)]
    for o in outs[1:]:
        np.testing.assert_allclose(np.asarray(o), np.asarray(outs[0]), atol=1e-3)


def test_gae_matches_reference():
    rng = np.random.RandomState(1)
    T, N = 8, 2
    r, v = rng.randn(T, N), rng.randn(T, N); vl = rng.randn(N)
    d = np.zeros((T, N), bool); d[3, 0] = True
    adv, _ = gae(jnp.asarray(r), jnp.asarray(v), jnp.asarray(vl), jnp.asarray(d), 0.9, 0.8)
    ref = np.zeros((T, N)); a = np.zeros(N)
    for t in reversed(range(T)):
        nv = vl if t == T - 1 else v[t + 1]
        dl = r[t] + 0.9 * (1 - d[t]) * nv - v[t]
        a = dl + 0.9 * 0.8 * (1 - d[t]) * a; ref[t] = a
    np.testing.assert_allclose(np.asarray(adv), ref, atol=1e-5)


@pytest.mark.parametrize("loss", ["bipo_chi2", "bipo_kl"])
def test_bipo_baseline_shift_invariance(loss):
    """Sum over all actions at a state: grad of E_{a~pi_old}[obj(r_a, A_a + b)] is independent of b."""
    K = 7
    key = jax.random.PRNGKey(0)
    old = jax.nn.log_softmax(jax.random.normal(key, (K,)))
    adv = jax.random.normal(jax.random.PRNGKey(1), (K,))
    th = jax.random.normal(jax.random.PRNGKey(2), (K,))
    def f(th, b):
        ratio = jnp.exp(jax.nn.log_softmax(th) - old)
        return jnp.sum(jnp.exp(old) * policy_objective(loss, ratio, adv + b, 0.2, 1.0))
    g0, g1 = jax.grad(f)(th, 0.0), jax.grad(f)(th, 5.0)
    np.testing.assert_allclose(np.asarray(g0), np.asarray(g1), atol=1e-5)
    # PPO-clip is NOT invariant
    def fp(th, b):
        ratio = jnp.exp(jax.nn.log_softmax(th) - old)
        return jnp.sum(jnp.exp(old) * policy_objective("ppo_clip", ratio, adv + b, 0.2))
    th2 = th + 2.0 * jax.random.normal(jax.random.PRNGKey(3), (K,))
    assert float(jnp.abs(jax.grad(fp)(th2, 0.0) - jax.grad(fp)(th2, 5.0)).max()) > 1e-4


def _cfg(env, **kw):
    base = dict(env=env, num_envs=8, rollout_len=16, num_updates=3, num_minibatches=2, critic_epochs=2, actor_epochs=2)
    base.update(kw)
    return TrainConfig(**base)


@pytest.mark.parametrize("loss", LOSSES)
def test_every_loss_smoke(loss):
    env = E.ContextualBanditEnv(num_actions=4)
    m = train_multi_seed(_cfg(env, loss_type=loss), [0, 1])
    for k, v in m.items():
        assert v.shape == (2, 3) and np.isfinite(np.asarray(v)).all(), k
    assert float(m["exact_kl"].min()) >= 0


@pytest.mark.parametrize("mode,norm,scale,center", [("aprp", "td_scale", "td", False), ("aprp", "batch_norm", "td", True),
                                                    ("standard_pbrs", "td_scale", "batch_std", True), ("standard_pbrs", "none", "none", False)])
def test_modes_and_norms(mode, norm, scale, center):
    env = E.UWallGridWorldEnv(potential="oscillatory")
    m = train_multi_seed(_cfg(env, mode=mode, shaping_coef=1.0, adv_norm_mode=norm, scale_mode=scale, center_adv=center,
                              loss_type="bipo_chi2", state_bias_scale=1.0), [0])
    assert all(np.isfinite(np.asarray(v)).all() for v in m.values())


def test_learning_signal_bandit():
    env = E.ContextualBanditEnv(num_actions=4, hetero_noise=False)
    m = train_multi_seed(_cfg(env, loss_type="ppo_clip", num_updates=150, actor_lr=3e-3, rollout_len=32, num_envs=16), [0, 1, 2])
    r = np.asarray(m["mean_true_episode_return"])
    assert r[:, -10:].mean() > r[:, :5].mean() + 2.0
    assert np.asarray(m["policy_entropy"])[:, -1].mean() < np.log(4) - 0.05


def test_vmap_speed():
    env = E.ContextualBanditEnv(num_actions=16)
    cfg = TrainConfig(env=env, loss_type="bipo_chi2", mode="aprp", num_updates=100)
    seeds = list(range(16))
    t0 = time.time(); m = train_multi_seed(cfg, seeds); jax.block_until_ready(m); t1 = time.time()
    m = train_multi_seed(cfg, seeds); jax.block_until_ready(m); t2 = time.time()
    print(f"\n[speed] 16 seeds x 100 updates: first(compile+run)={t1 - t0:.2f}s  cached-run={t2 - t1:.2f}s")
    assert t1 - t0 < 120


def _pen_grad_fn(loss, K=32, seed=0):
    old = jax.nn.log_softmax(jax.random.normal(jax.random.PRNGKey(seed), (K,)))
    th_old = old
    th = old + 0.5 * jax.random.normal(jax.random.PRNGKey(seed + 1), (K,))  # theta != theta_old
    adv = jax.random.normal(jax.random.PRNGKey(seed + 2), (K,))
    from src.rl.algorithms import _kl
    def obj_a(th, a):  # objective for a single sampled action a
        lp = jax.nn.log_softmax(th)
        ratio = jnp.exp(lp[a] - old[a])
        chi2 = jnp.sum(jnp.exp(old) * (jnp.exp(lp - old) - 1) ** 2)
        return policy_objective(loss, ratio, adv[a], 0.2, 1.0, chi2_div=chi2, kl_new_old=_kl(lp, old))
    return old, th, jax.vmap(jax.grad(obj_a), in_axes=(None, 0))(th, jnp.arange(K))  # [K, K]


@pytest.mark.parametrize("pair", [("bipo_chi2", "bipo_chi2_rb"), ("bipo_kl", "bipo_kl_rb")])
def test_rao_blackwell_same_mean_lower_variance(pair):
    plain, rb = pair
    old, th, g_plain = _pen_grad_fn(plain)
    _, _, g_rb = _pen_grad_fn(rb)
    w = jnp.exp(old)[:, None]
    m_plain, m_rb = (w * g_plain).sum(0), (w * g_rb).sum(0)
    np.testing.assert_allclose(np.asarray(m_plain), np.asarray(m_rb), atol=1e-5)
    var = lambda g, m: float((w * (g - m) ** 2).sum())
    assert var(g_rb, m_rb) < var(g_plain, m_plain)


def test_eb_aprp():
    T, N = 16, 4
    z = jnp.zeros((T, N)); ph = jnp.asarray(np.random.RandomState(0).randn(T, N), jnp.float32)
    d = jnp.zeros((T, N), bool)
    out = compute_advantages("eb_aprp", z, z, z, z[0], ph, ph[0], d, 0.99, 0.95, shaping_coef=-3.0, eb_prior_var=1e-2)
    np.testing.assert_allclose(float(out["eta"]), -0.5 / (float(ph.std()) + 1e-6), rtol=1e-4)
    # large residual variance -> OLS
    rng = np.random.RandomState(1)
    v = jnp.asarray(rng.randn(T, N), jnp.float32)
    r = jnp.asarray(rng.randn(T, N) * 30.0, jnp.float32)
    o_eb = compute_advantages("eb_aprp", r, r, v, v[0], ph, ph[0], d, 0.99, 0.95, shaping_coef=2.0, eb_prior_var=1e-2)
    o_ols = compute_advantages("aprp", r, r, v, v[0], ph, ph[0], d, 0.99, 0.95)
    assert abs(float(o_eb["eta"]) - float(o_ols["eta"])) < 1e-2 * (1 + abs(float(o_ols["eta"])))
    m = train_multi_seed(_cfg(E.UWallGridWorldEnv(potential="bfs_optimal"), mode="eb_aprp", shaping_coef=1.0,
                              loss_type="bipo_chi2_rb"), [0, 1])
    assert all(np.isfinite(np.asarray(v_)).all() for v_ in m.values())


if __name__ == "__main__":
    try:
        from _minipytest import run_all
    except ImportError:
        raise SystemExit("run with pytest")
    run_all(globals())
