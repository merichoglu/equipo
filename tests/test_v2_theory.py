"""Unit tests for v2 theoretical & methodological extensions."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

try:
    import pytest
except ImportError:
    from _minipytest import pytest

from src.theory import v2_extensions as v2


def test_ppo_logit_grad_symbolic_and_numeric():
    sym = v2.ppo_logit_grad_symbolic(K=4)
    assert sym["partial_active_identity_exact"]
    assert sym["epoch1_full_active_db_invariant_exact"]

    num = v2.ppo_logit_grad_numeric_check(seed=0, K=16, eps=0.2)
    assert num["max_analytic_vs_fd_err"] < 1e-7
    assert num["max_epoch1_db_drift"] < 1e-13


def test_finite_sgd_bridge_behavior():
    res = v2.finite_sgd_bridge_experiment(S=16, K=32, eps=0.2, seed=42)
    rows = res["rows"]

    # Epoch 1 must be invariant to db for all tabular methods
    for opt in ("sgd", "adam_clip"):
        for m in ("ppo_clip", "spo", "bipo_chi2_rb"):
            r1 = [r for r in rows if r["optimizer"] == opt and r["method"] == m and r["E_pi"] == 1]
            assert all(r["l1_shift_from_db0"] < 1e-12 for r in r1)

    # bipo_chi2_rb must be invariant to db across ALL epochs and optimizers
    bipo_rows = [r for r in rows if r["method"] == "bipo_chi2_rb"]
    assert all(r["l1_shift_from_db0"] < 1e-11 for r in bipo_rows)

    # Finite E_pi=4 Adam+clip moderates LP corner (max_ratio < LP bound 7.2, min_prob > 0)
    ppo_e4 = [r for r in rows if r["optimizer"] == "adam_clip" and r["method"] == "ppo_clip" and r["E_pi"] == 4 and r["db"] == -5.0][0]
    ppo_e256 = [r for r in rows if r["optimizer"] == "adam_clip" and r["method"] == "ppo_clip" and r["E_pi"] == 256 and r["db"] == -5.0][0]
    assert 1.5 < ppo_e4["max_ratio"] < ppo_e256["max_ratio"]
    assert ppo_e4["min_prob"] > 1e-4
    assert ppo_e256["l1_shift_from_db0"] > 0.5


def test_nonsmooth_cauchy_characterization():
    res = v2.nonsmooth_cauchy_experiment(seed=7, eps=0.2)["results"]
    for m in ("bipo_chi2", "bipo_kl", "bipo_l1_nonsmooth", "bipo_huber_nonsmooth"):
        assert res[m]["baseline_invariant"]
        assert res[m]["max_simplex_invariance_residual"] < 1e-11
        assert res[m]["fd_quotient_spread"] < 1e-11
        assert res[m]["cauchy_additivity_residual"] < 1e-11

    for m in ("ppo_clip", "spo", "huber_coupled_clip"):
        assert not res[m]["baseline_invariant"]
        assert res[m]["max_simplex_invariance_residual"] > 0.5
        assert res[m]["fd_quotient_spread"] > 0.5


def test_rb_variance_regimes_and_k128_geometry():
    res = v2.rb_variance_regimes_experiment(eps=0.2, seed=11)
    # Exact covariance identity holds to machine precision
    assert all(r["identity_err"] < 1e-10 for r in res["sweep_rows"])
    assert all(r["identity_err"] < 1e-10 for r in res["noiseless_aligned_crossover"])

    # Crossover: both < 1 (noiseless aligned) and > 5 (negative shift / large K) exist
    ratios_noiseless = [r["ratio_sample_over_rb"] for r in res["noiseless_aligned_crossover"]]
    ratios_sweep = [r["ratio_sample_over_rb"] for r in res["sweep_rows"]]
    assert min(ratios_noiseless) < 0.5
    assert max(ratios_sweep) > 5.0

    # K=128 geometry: normalized adv ~ sqrt(K), small KL
    g = res["geometry_k128"]
    assert abs(g["normalized_top_adv"] - np.sqrt(127)) < 1e-10
    assert g["bipo_kl_top_ratio"] > 5.0
    assert g["bipo_kl_div"] < 0.15
    assert g["bipo_chi2_kl_div"] < 0.05


def test_nndiff_scale_estimator():
    res = v2.nndiff_scale_theory_experiment(seed=123)
    assert res["max_equivariance_err"] < 1e-12

    # For d=1, B=2048: tau_nn recovers tau_*=1.0 within < 3% while batch_std is ~70x
    r_d1 = [r for r in res["rows"] if r["d"] == 1 and r["B"] == 2048][0]
    assert r_d1["rel_err_tau_nn"] < 0.03
    assert r_d1["mean_batch_std"] > 50.0

    # Empirical log-log slopes match -2/d
    slopes = res["scaling_slopes"]
    assert abs(slopes["d=1"]["empirical_log_slope"] - (-2.0)) < 0.35
    assert abs(slopes["d=3"]["empirical_log_slope"] - (-2.0 / 3.0)) < 0.2
    assert abs(slopes["d=10"]["empirical_log_slope"] - (-0.2)) < 0.1


def test_bc_aprp_zero_truncation_bias():
    for T in (1, 2, 4, 8):
        assert v2.bc_aprp_symbolic_check(T)["all_t_exact_zero_truncation_bias"]

    res = v2.bc_aprp_numeric_experiment(beta=25.0, seed=0)
    oracle_rows = [r for r in res["rows"] if r["critic"] == "oracle_plus_const"]
    assert all(r["err_bc"] < 1e-9 for r in oracle_rows)
    assert [r for r in oracle_rows if r["T"] == 1][0]["err_naive"] > 5.0

    lag_rows = [r for r in res["rows"] if r["critic"] == "lagging_wrong_critic"]
    for r in lag_rows:
        assert r["err_bc"] < r["err_naive"]


def test_json_artifacts_written():
    out_dir = Path("results/v2_theory")
    written = v2.run_all_v2_theory(out_dir)
    expected = {
        "finite_sgd_bridge.json",
        "nonsmooth_characterization.json",
        "rb_variance_regimes.json",
        "nndiff_scale_theory.json",
        "bc_aprp_theory.json",
    }
    assert set(written.keys()) == expected
    for p in written.values():
        assert p.exists() and p.stat().st_size > 500
        data = json.loads(p.read_text())
        assert isinstance(data, dict)


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())
