import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
try:
    import pytest
except ImportError:  # no pytest in .conda_env: use the tiny stand-in
    from _minipytest import pytest

from src.theory import gae_leakage as gl
from src.theory import symbolic_checks as sc
from src.theory.simplex_solvers import (METHODS, numeric_crosscheck, objective, ppo_lp_crosscheck,
                                        solve, tau_of)


def mk(K, seed=0, uniform=True):
    rng = np.random.default_rng(seed)
    p = np.full(K, 1.0 / K) if uniform else rng.dirichlet(np.ones(K))
    A = rng.normal(size=K)
    return p, A - np.sum(p * A)


@pytest.mark.parametrize("K", [3, 8, 128])
@pytest.mark.parametrize("eps", [0.1, 0.2])
def test_regimes_ppo(K, eps):
    p, A = mk(K, K)
    top = np.argmax(A)
    r = solve("ppo_clip", p, A + (-A.max() - 3.0), eps)  # Regime I
    assert abs(r[top] - (1 + (K - 1) * eps)) < 1e-9
    assert abs(np.sum(p * r) - 1) < 1e-12
    r3 = solve("ppo_clip", p, A + (-A.min() + 1.0), eps)  # Regime III
    assert r3[np.argmin(A)] < 1e-12 if K >= 16 else True
    if K == 128 and eps == 0.2:
        assert (r3 < 1e-12).sum() == 21
        assert abs(solve("ppo_clip", p, A - A.max() - 3.0, eps)[top] - 26.4) < 1e-9


def test_regime_ii_suppression():
    p, A = mk(32, 32)
    o = np.argsort(-A)
    db = -(A[o[0]] + A[o[1]]) / 2
    r = solve("ppo_clip", p, A + db, 0.2)
    assert A[o[2]] > 0 and A[o[2]] + db < 0
    assert abs(r[o[2]] - 0.8) < 1e-12


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("db", [-6.0, -0.5, 0.0, 2.0, 8.0])
def test_global_optimality(method, db):
    p, A = mk(5, 3, uniform=False)
    tau = tau_of(p, A)
    v, best = numeric_crosscheck(method, p, A + db, 0.2, tau, n_random=1500)
    assert v >= best - 1e-9


def test_ppo_matches_lp():
    for s in range(5):
        p, A = mk(6, s, uniform=False)
        for db in (-3, -0.2, 0.7, 5):
            r = solve("ppo_clip", p, A + db, 0.2)
            lp, _ = ppo_lp_crosscheck(p, A + db, 0.2)
            assert abs(objective("ppo_clip", r, p, A + db, 0.2) - lp) < 1e-7


def test_spo_zero_advantage():
    p = np.array([0.25] * 4)
    A = np.array([1.0, -1.0, 0.0, 0.0])
    r = solve("spo", p, A, 0.2)
    assert abs(np.sum(p * r) - 1) < 1e-12 and np.all(r >= 0)


@pytest.mark.parametrize("K", [3, 16, 128])
@pytest.mark.parametrize("method", ["bipo_chi2", "bipo_kl"])
def test_invariance(K, method):
    for uni in (True, False):
        p, A = mk(K, K, uniform=uni)
        tau = tau_of(p, A)
        pi0 = p * solve(method, p, A, 0.2, tau)
        worst = max(np.abs(p * solve(method, p, A + db, 0.2, tau) - pi0).sum() for db in np.linspace(-100, 100, 41))
        assert worst < 1e-10


def test_spo_ppo_not_invariant_and_paralysis():
    p, A = mk(128, 128)
    top = np.argmax(A)
    for m in ("spo", "ppo_clip"):
        pi0 = p * solve(m, p, A, 0.2)
        assert np.abs(p * solve(m, p, A - 10, 0.2) - pi0).sum() > 1e-3
    near = solve("spo", p, A + (-A.max() - 1e-9), 0.2)[top]
    assert near > 26.3
    prod = [abs(db) * (solve("spo", p, A + db, 0.2)[top] - 1) for db in (-1e4, -1e6)]
    assert abs(prod[0] - prod[1]) < 1e-3 and solve("spo", p, A - 1e6, 0.2)[top] - 1 < 1e-6


def test_symbolic():
    assert all(sc.pbrs_gae_finite(H) for H in range(1, 9))
    assert sc.pbrs_gae_infinite()
    v = sc.mixed_partial_verdicts()
    assert not v["ppo_clip"]["constant_c1"] and not v["spo"]["constant_c1"]
    assert v["bipo_chi2"]["constant_c1"] and v["bipo_kl"]["constant_c1"]


def test_noise_drift():
    d = sc.noise_drift_sweep(0.2)
    assert d["max_abs_err_vs_quad"] < 1e-8 and d["max_deriv_err"] < 1e-6
    assert all(x["outer_drift_hi"] < 0 < x["outer_drift_lo"] for x in d["drift_A0"])


@pytest.fixture(scope="module")
def mdp():
    return gl.GridMDP()


def test_exact_gradient_fd(mdp):
    rng = np.random.default_rng(1)
    th = rng.normal(size=(mdp.S, 4))
    g = mdp.true_grad(th)
    for _ in range(5):
        s, a = rng.integers(mdp.S), rng.integers(4)
        e = np.zeros_like(th)
        e[s, a] = 1e-6
        fd = (mdp.J_theta(th + e) - mdp.J_theta(th - e)) / 2e-6
        assert abs(fd - g[s, a]) < 1e-8


def test_leakage_identities(mdp):
    d = gl.leakage_identity_check(mdp)
    assert d["lam1_grad_err_random_critic"] < 1e-10
    assert d["exact_shaped_critic_adv_err"] < 1e-10
    assert d["leak_formula_err_centered"] < 1e-10 and d["leak_magnitude_centered"] > 1


def test_aprp_recovers_beta_and_trap(mdp):
    pi = gl.softmax(gl.deceptive_policy(mdp))
    q = mdp.quantities(pi)
    Phi, beta = mdp.phi_euclid, 50.0
    tgt = q["V"] - beta * Phi
    _, coef = mdp.aprp(mdp.ridge_critic(tgt, q["d"]), tgt, Phi, q["d"])
    assert abs(coef[0] + beta) < 1.0
    plain = gl.run_optimisation(mdp, "bipo_chi2", Phi, beta, False, iters=60)
    ap = gl.run_optimisation(mdp, "bipo_chi2", Phi, beta, True, iters=60)
    assert ap["J_final"] > plain["J_final"] + 0.1


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())
