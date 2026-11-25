"""Adaptive Potential Residual Projection (APRP) + GAE / return utilities."""
import jax
import jax.numpy as jnp

RIDGE = 1e-6


def aprp_ols(g_raw, v, phi, ridge=RIDGE):
    """Closed-form ridge OLS: argmin_{eta,c} mean((g_raw - v - eta*phi - c)^2) + ridge*eta^2.

    Intercept is unpenalised. Returns (eta, c). Scaling phi -> k*phi gives eta -> eta/k
    (so eta*phi is invariant) up to the ridge term.
    """
    res = (g_raw - v).reshape(-1)
    phi = phi.reshape(-1)
    pm, rm = phi.mean(), res.mean()
    pc, rc = phi - pm, res - rm
    eta = jnp.mean(pc * rc) / (jnp.mean(pc ** 2) + ridge)
    c = rm - eta * pm
    return eta, c


def mc_returns(rewards, dones, v_last, gamma):
    """Truncated TD(1) returns. rewards/dones [T,N]; bootstrap with v_last [N] at rollout end."""
    def f(g_next, x):
        r, d = x
        g = r + gamma * (1.0 - d) * g_next
        return g, g
    _, g = jax.lax.scan(f, v_last, (rewards, dones.astype(jnp.float32)), reverse=True)
    return g


def gae(rewards, values, v_last, dones, gamma, lam):
    """Returns (advantages, deltas). values [T,N], v_last [N]."""
    d = dones.astype(jnp.float32)
    vnext = jnp.concatenate([values[1:], v_last[None]], 0)
    delta = rewards + gamma * (1.0 - d) * vnext - values
    def f(a_next, x):
        dl, dn = x
        a = dl + gamma * lam * (1.0 - dn) * a_next
        return a, a
    _, adv = jax.lax.scan(f, jnp.zeros_like(v_last), (delta, d), reverse=True)
    return adv, delta


def compute_advantages(mode, true_r, shaped_r, v, v_last, phi, phi_last, dones, gamma, lam,
                       shaping_coef=0.0, eb_prior_var=1e-2):
    """Returns dict(adv, delta, critic_target, eta).

    standard_pbrs: critic on shaped MC returns; GAE on shaped rewards with V.
    aprp / eb_aprp: critic on raw MC returns; GAE on raw rewards with V_eff = V + eta*phi + c.
    """
    if mode == "standard_pbrs":
        target = mc_returns(shaped_r, dones, v_last, gamma)
        adv, delta = gae(shaped_r, v, v_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=jnp.float32(0.0))
    if mode in ("aprp", "eb_aprp"):
        target = mc_returns(true_r, dones, v_last, gamma)
        eta, c = aprp_ols(target, v, phi)
        if mode == "eb_aprp":
            # Empirical-Bayes cold start: shrink toward a unit-normalised prior direction when the
            # critic residual is small (little signal to identify eta), trust OLS when it is large.
            res_var = jnp.var(target - v)
            w = res_var / (res_var + eb_prior_var)
            eta_prior = jnp.sign(shaping_coef) * 0.5 / (jnp.std(phi) + 1e-6)
            eta = (1.0 - w) * eta_prior + w * eta
            c = jnp.mean(target - v) - eta * jnp.mean(phi)
        veff = v + eta * phi + c
        veff_last = v_last + eta * phi_last + c
        adv, delta = gae(true_r, veff, veff_last, dones, gamma, lam)
        return dict(adv=adv, delta=delta, critic_target=target, eta=eta)
    raise ValueError(mode)
