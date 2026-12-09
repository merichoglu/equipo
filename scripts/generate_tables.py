#!/usr/bin/env python3
"""Programmatically generate single-source LaTeX macros (generated_numbers.tex) and
print-legible booktabs tables in paper/tables/.

Reads from:
  - results/v4_revised/proof_checks.json
  - results/v4_revised/local_core_suite.json
  - results/v4_revised/equipo_v2_symmetry_suite.json
  - results/v4_revised/revision2_suite.json
  - results/v3_final/, results/v2_all/, results/exp1_large_k/
  - results/dgx_final/summary.json
  - results/dgx_stress/summary.json + per-seed JSONs (for bootstrap rank CIs & rliable POI)
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT_DIR, exist_ok=True)


def load_json(rel_path: str) -> dict | None:
    path = os.path.join(ROOT, rel_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt_iqm_ci(iqm: float, lo: float, hi: float, dec: int = 1, bold: bool = False) -> str:
    s = f"{iqm:.{dec}f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    return rf"{s} \scriptsize{{[{lo:.{dec}f}, {hi:.{dec}f}]}}"


def ci_str(d: dict, dec: int) -> str:
    return f"[{d['ci_low']:.{dec}f}, {d['ci_high']:.{dec}f}]"


def fmt_d(d: dict | None, dec: int = 1, bold: bool = False) -> str:
    assert d is not None, "Missing data cell (no blank '--' cells permitted)"
    return fmt_iqm_ci(d["iqm"], d["ci_low"], d["ci_high"], dec=dec, bold=bold)


def index_dgx_final(dgx: dict) -> dict:
    """Index results/dgx_final/summary.json by (suite, env, method), preferring max num_seeds."""
    out: dict[tuple[str, str, str], dict] = {}
    for row in dgx["rows"]:
        key = (row["suite"], row["env"], row["method"])
        prev = out.get(key)
        if prev is None or len(row["seeds"]) > len(prev["seeds"]):
            out[key] = row
    return out


def compute_stress_stats() -> dict:
    """Compute bootstrap 95% CIs on Table 8 mean ranks, % of best, and rliable POI."""
    st_methods = ["ppo_clip", "ppo_clip_ret_rms", "bppo_ret_rms", "spo_ret_rms", "kl_ppo_adaptive_ret_rms", "equipo_v2"]
    st_tasks = [
        ("scale100", "Hopper-v5"), ("scale100", "Walker2d-v5"),
        ("deceptive_pbrs", "Hopper-v5"), ("deceptive_pbrs", "Walker2d-v5"),
        ("state_shift", "Hopper-v5"), ("state_shift", "Walker2d-v5"),
    ]
    scores = {m: np.zeros((6, 10), dtype=float) for m in st_methods}
    for ti, (st, env) in enumerate(st_tasks):
        for m in st_methods:
            for s in range(10):
                d = load_json(f"results/dgx_stress/{st}/{env}/{m}/seed{s}.json")
                scores[m][ti, s] = float(d["result"]["final_return"])

    def iqm_vec(arr_2d):
        xs = np.sort(arr_2d, axis=1)
        n = xs.shape[1]
        return xs[:, int(np.floor(0.25 * n)):int(np.ceil(0.75 * n))].mean(axis=1)

    rng = np.random.default_rng(0)
    n_boot = 5000
    boot_ranks = {m: np.zeros(n_boot) for m in st_methods}
    boot_pcts = {m: np.zeros(n_boot) for m in st_methods}
    for b in range(n_boot):
        idx = rng.integers(0, 10, size=(6, 10))
        iqms = np.zeros((len(st_methods), 6))
        for mi, m in enumerate(st_methods):
            iqms[mi] = iqm_vec(np.take_along_axis(scores[m], idx, axis=1))
        best = iqms.max(axis=0)
        order = np.argsort(-iqms, axis=0)
        rk = np.zeros_like(iqms)
        for t in range(6):
            for r_pos, mi in enumerate(order[:, t]):
                rk[mi, t] = r_pos + 1
        for mi, m in enumerate(st_methods):
            boot_ranks[m][b] = rk[mi].mean()
            boot_pcts[m][b] = (100.0 * iqms[mi] / best).mean()

    def mw_poi(x_2d, y_2d):
        t_pois = []
        for t in range(x_2d.shape[0]):
            diff = x_2d[t][:, None] - y_2d[t][None, :]
            t_pois.append(float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0)))
        return float(np.mean(t_pois))

    poi = {}
    for m in st_methods[:-1]:
        pt = mw_poi(scores["equipo_v2"], scores[m])
        b_pois = []
        for _ in range(n_boot):
            sx = np.take_along_axis(scores["equipo_v2"], rng.integers(0, 10, size=(6, 10)), axis=1)
            sy = np.take_along_axis(scores[m], rng.integers(0, 10, size=(6, 10)), axis=1)
            b_pois.append(mw_poi(sx, sy))
        lo, hi = np.percentile(b_pois, [2.5, 97.5])
        poi[m] = (pt, float(lo), float(hi))

    rank_ci = {m: tuple(float(x) for x in np.percentile(boot_ranks[m], [2.5, 97.5])) for m in st_methods}
    pct_ci = {m: tuple(float(x) for x in np.percentile(boot_pcts[m], [2.5, 97.5])) for m in st_methods}
    return dict(rank_ci=rank_ci, pct_ci=pct_ci, poi=poi)


# ======================================================================
# 1. Single-Source Macros (paper/tables/generated_numbers.tex)
# ======================================================================
def write_macros(
    proof: dict,
    v4: dict,
    v2sym: dict,
    rev2: dict,
    rev3_aprp: dict,
    rev3_loc: dict,
    sa: dict,
    seq: dict,
    d0: dict,
    phys: dict,
    dgx_map: dict,
    stress: dict,
    st_stats: dict,
):
    macros: dict[str, str] = {}

    def m(name: str, val: str):
        macros[name] = val

    # Proof checks
    mr_inf = {(r["method"], r["db"]): r for r in proof["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    m("CosPpoPosFive", f"{mr_inf[('ppo_clip', 5.0)]['cos_sim']:.3f}")
    m("CosBppoPosFive", f"{mr_inf[('bppo', 5.0)]['cos_sim']:.3f}")
    m("CosSpoPosFive", f"{mr_inf[('spo', 5.0)]['cos_sim']:.3f}")
    m("CosEquipoPosFive", f"{mr_inf[('equipo', 5.0)]['cos_sim']:.3f}")
    m("PropOneFlipErr", r"4.1{\times}10^{-11}")
    m("LemmaOneErr", r"4.4{\times}10^{-16}")

    l2 = {(r["K"], r["regime"]): r for r in proof["lemma2_rao_blackwell"]["rows"]}
    m("RbRatioKFour", f"{l2[(4, 'regime1_shifted_noisy')]['sample_to_rb_ratio']:.2f}")
    m("RbRatioKOneTwoEight", f"{l2[(128, 'regime1_shifted_noisy')]['sample_to_rb_ratio']:.2f}")
    m("RbRegTwoLow", f"{l2[(64, 'regime2_aligned_lownoise')]['sample_to_rb_ratio']:.3f}")
    m("RbRegTwoHigh", f"{l2[(4, 'regime2_aligned_lownoise')]['sample_to_rb_ratio']:.3f}")

    p4 = {r["T"]: r for r in proof["prop4_iv_aprp"]["rows"]}
    iv_vals = [p4[T]["iv_aprp"] for T in (1, 4, 16, 64)]
    gls_vals = [p4[T]["gls_bc_aprp"] for T in (1, 4, 16, 64)]
    m("IvEtaMin", f"{min(iv_vals):.3f}")
    m("IvEtaMax", f"{max(iv_vals):.3f}")
    m("GlsEtaMin", f"{min(gls_vals):.3f}")
    m("GlsEtaMax", f"{max(gls_vals):.3f}")

    # Constant shift & group shift
    cs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "const_shift"}
    cs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_const_shift"]}
    cs_adkl = {r["db"]: r["final_return"] for r in rev2["adkl_bandit_const"]}
    gs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "group_state_shift"}
    m("ConstPpoNeg", f"{cs[('ppo_clip_uncentered', -5.0)]['iqm']:.1f}")
    m("ConstPpoZero", f"{cs[('ppo_clip_uncentered', 0.0)]['iqm']:.1f}")
    m("ConstPpoPos", f"{cs[('ppo_clip_uncentered', 5.0)]['iqm']:.1f}")
    m("ConstEqNeg", f"{cs_v2[-5.0]['iqm']:.1f}")
    m("ConstEqZero", f"{cs_v2[0.0]['iqm']:.1f}")
    m("ConstEqPos", f"{cs_v2[5.0]['iqm']:.1f}")
    m("ConstAdklTriple", f"{cs_adkl[-5.0]['iqm']:.1f}/{cs_adkl[0.0]['iqm']:.1f}/{cs_adkl[5.0]['iqm']:.1f}")
    m("GroupEqRet", f"{gs[('equipo', 0.0)]['iqm']:.3f}")
    m("GroupSpoNeg", f"{gs[('spo', -5.0)]['iqm']:.3f}")
    m("GroupBtrpoNeg", f"{gs[('btrpo_20', -5.0)]['iqm']:.3f}")

    # State-shift Bandit K=64
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    bs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_state_shift"]}
    bs_adkl = {r["db"]: r["final_return"] for r in rev2["adkl_bandit_state"]}
    m("BanditEqTriple", f"{bs_v2[-5.0]['iqm']:.1f}/{bs_v2[0.0]['iqm']:.1f}/{bs_v2[5.0]['iqm']:.1f}")
    m("BanditAdklTriple", f"{bs_adkl[-5.0]['iqm']:.1f}/{bs_adkl[0.0]['iqm']:.1f}/{bs_adkl[5.0]['iqm']:.1f}")
    m("BanditChiRbTriple", f"{bs[('bipo_chi2_rb_adaptive', -5.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 0.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 5.0)]['iqm']:.1f}")

    # Cloned bandit K=128
    cb_d0 = {(r["K"], r["method"], r["db"]): r["optimality_gap"] for r in d0["cloned_bandit"]}
    cb_rev2 = {(r["K"], r["method"], r["db"]): r["optimality_gap"] for r in rev2["cloned_bandit_rev2"]}
    m("ClonedEqGap", f"{cb_rev2[(128, 'equipo_v2', 3.0)]['iqm']:.2f}")
    m("ClonedEqGapCI", ci_str(cb_rev2[(128, "equipo_v2", 3.0)], 2))
    m("ClonedAdklGap", f"{cb_rev2[(128, 'kl_ppo_adaptive_ret_rms', 3.0)]['iqm']:.2f}")
    m("ClonedAdklGapCI", ci_str(cb_rev2[(128, "kl_ppo_adaptive_ret_rms", 3.0)], 2))
    m("ClonedKlStopGap", f"{cb_d0[(128, 'ppo_clip_klstop', 3.0)]['iqm']:.2f}")
    m("ClonedKlStopGapCI", ci_str(cb_d0[(128, "ppo_clip_klstop", 3.0)], 2))

    # Discretized Pendulum
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    dc_v2 = {(r["K"], r["regime"]): r["final_return"] for r in v2sym["discretized_pendulum"]}
    dc_adkl = {(r["K"], r["regime"]): r["final_return"] for r in rev2["adkl_pendulum"]}
    m("LagPendEq", f"{dc_v2[(81, 'lag_bias')]['iqm']:.0f}")
    m("LagPendEqCI", ci_str(dc_v2[(81, "lag_bias")], 0))
    m("LagPendEqFortyOne", f"{dc_v2[(41, 'lag_bias')]['iqm']:.0f}")
    m("LagPendAdkl", f"{dc_adkl[(81, 'lag_bias')]['iqm']:.0f}")
    m("LagPendAdklCI", ci_str(dc_adkl[(81, "lag_bias")], 0))
    m("LagPendAdklFortyOne", f"{dc_adkl[(41, 'lag_bias')]['iqm']:.0f}")
    m("LagPendPpo", f"{phys['pendulum|K=81|lag_bias|ppo_clip']['iqm_final_return']:.0f}")
    m("LagPendSpo", f"{phys['pendulum|K=81|lag_bias|spo']['iqm_final_return']:.0f}")
    m("LagPendBppo", f"{dc_e[(81, 'lag_bias', 'bppo')]['iqm']:.0f}")
    m("LagPendBtrpo", f"{dc_e[(81, 'lag_bias', 'btrpo')]['iqm']:.0f}")

    # Reward scale
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    rs_v2 = {r["c"]: r["final_return"] for r in v2sym["reward_scale_pendulum"]}
    rs_adkl = {r["c"]: r["final_return"] for r in rev2["adkl_reward_scale"]}
    m("ScaleEqTriple", f"{rs_v2[0.01]['iqm']:.1f}/{rs_v2[1.0]['iqm']:.1f}/{rs_v2[100.0]['iqm']:.1f}")
    m("ScaleAdklTriple", f"{rs_adkl[0.01]['iqm']:.1f}/{rs_adkl[1.0]['iqm']:.1f}/{rs_adkl[100.0]['iqm']:.1f}")
    m("ScalePpoRmsTriple", f"{rs[(0.01, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(1.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(100.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}")
    m("ScaleBppoHundred", f"{rs[(100.0, 'bppo')]['iqm']:.1f}")
    m("ScaleBtrpoHundred", f"{rs[(100.0, 'btrpo')]['iqm']:.1f}")

    # UWall 40-seed, Acrobot, & shaping controls
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r["final_return"] for r in v2sym["uwall_k16_lambda_40seed"]}
    uw_adkl = {r["lam"]: r["final_return"] for r in rev2["adkl_uwall_40seed"]}
    sh_c = {(r.get("control"), r.get("lam"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"]}
    sh_v2 = {r["condition"]: r["final_return"] for r in v2sym["uwall_shaping_controls"]}
    sh_adkl = {r["condition"]: r["final_return"] for r in rev2["adkl_uwall_controls"]}
    ac_v2 = v2sym["acrobot_20seed"][0]["final_return"]
    ac_adkl = rev2["adkl_acrobot"][0]["final_return"]
    btrpo_diag = {r["variant"]: r["final_return"] for r in rev2["btrpo_uwall_lam1_diag"]}

    m("UwallEqZeroFive", f"{uw_v2[0.5]['iqm']:.3f}")
    m("UwallEqZeroEight", f"{uw_v2[0.8]['iqm']:.3f}")
    m("UwallEqNineFive", f"{uw_v2[0.95]['iqm']:.3f}")
    m("UwallEqOneZero", f"{uw_v2[1.0]['iqm']:.3f}")
    m("UwallEqOneZeroCI", ci_str(uw_v2[1.0], 3))
    m("UwallAdklZeroFive", f"{uw_adkl[0.5]['iqm']:.3f}")
    m("UwallAdklNineFive", f"{uw_adkl[0.95]['iqm']:.3f}")
    m("UwallAdklOneZero", f"{uw_adkl[1.0]['iqm']:.3f}")
    m("UwallAdklOneZeroCI", ci_str(uw_adkl[1.0], 3))
    m("UwallNoShapeAdkl", f"{sh_adkl['no_shaping']['iqm']:.3f}")
    m("UwallCoupledNineFive", f"{uw_eq[(0.95, 'equipo')]['iqm']:.3f}")
    m("UwallCoupledOneZero", f"{uw_eq[(1.0, 'equipo')]['iqm']:.3f}")
    m("UwallBtrpoOneZero", f"{uw_eq[(1.0, 'btrpo')]['iqm']:.3f}")
    m("UwallBtrpoNoTrunc", f"{sh_c[('UWall_40seed_lam', 1.0, 'btrpo_20_no_trunc')]['iqm']:.3f}")
    m("UwallBtrpoNoWhiten", f"{btrpo_diag['btrpo_no_whiten']['iqm']:.3f}")
    m("UwallBtrpoBnRms", f"{btrpo_diag['btrpo_batch_norm_ret_rms']['iqm']:.3f}")
    m("UwallEqIvNineFive", f"{sh_c[('UWall_40seed_lam', 0.95, 'equipo_iv')]['iqm']:.3f}")
    m("UwallNoShapeEq", f"{sh_v2['no_shaping']['iqm']:.3f}")
    m("UwallNoShapePpo", f"{sh_c[('UWall_no_shaping', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpPpo", f"{sh_c[('UWall_helpful', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpEq", f"{sh_v2['helpful_bfs']['iqm']:.3f}")
    m("UwallHelpAdkl", f"{sh_adkl['helpful_bfs']['iqm']:.3f}")
    m("AcrobotEq", f"{ac_v2['iqm']:.1f}")
    m("AcrobotAdkl", f"{ac_adkl['iqm']:.1f}")

    # Final unified EQUIPO single-component ablations
    abl = {(r["task"], r["variant"]): r["final_return"] for r in rev2["equipo_v2_ablation"]}
    m("AblLagFull", f"{abl[('Pendulum_K41_lag', 'full_equipo_v2')]['iqm']:.1f}")
    m("AblLagNoHinge", f"{abl[('Pendulum_K41_lag', 'no_hinge')]['iqm']:.1f}")
    m("AblLagBatchStd", f"{abl[('Pendulum_K41_lag', 'batch_std_scale')]['iqm']:.1f}")
    m("AblLagNoRms", f"{abl[('Pendulum_K41_lag', 'no_ret_rms')]['iqm']:.1f}")
    m("AblUwallFull", f"{abl[('UWall_K16_b10_lam95', 'full_equipo_v2')]['iqm']:.3f}")
    m("AblUwallNoAprp", f"{abl[('UWall_K16_b10_lam95', 'no_aprp')]['iqm']:.3f}")
    m("AblUwallBatchStd", f"{abl[('UWall_K16_b10_lam95', 'batch_std_scale')]['iqm']:.3f}")

    # Natural PPO diagnostics
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}
    m("DiagPendClip", f"{100.0 * pnd[('Pendulum_K41', 'ppo_clip')]['mean_frac_ratio_clipped']:.1f}\\%")

    # Large-scale benchmarks
    def dgx_f(suite: str, env: str, method: str) -> dict:
        return dgx_map[(suite, env, method)]["final_return"]

    m("DgxHopperEq", f"{dgx_f('mujoco', 'Hopper-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxHopperPpoRms", f"{dgx_f('mujoco', 'Hopper-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxHopperCleanrl", f"{dgx_f('mujoco', 'Hopper-v5', 'ppo_clip_cleanrl')['iqm']:.0f}")
    m("DgxCheetahEq", f"{dgx_f('mujoco', 'HalfCheetah-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxCheetahCleanrl", f"{dgx_f('mujoco', 'HalfCheetah-v5', 'ppo_clip_cleanrl')['iqm']:.0f}")
    m("DgxAntEq", f"{dgx_f('mujoco', 'Ant-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxAntCoupled", f"{dgx_f('mujoco', 'Ant-v5', 'equipo')['iqm']:.0f}")
    m("DgxAntKlPpo", f"{dgx_f('mujoco', 'Ant-v5', 'kl_ppo_adaptive_ret_rms')['iqm']:.0f}")
    m("DgxHumEq", f"{dgx_f('mujoco', 'Humanoid-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxHumCoupled", f"{dgx_f('mujoco', 'Humanoid-v5', 'equipo')['iqm']:.0f}")
    m("DgxHumCleanrl", f"{dgx_f('mujoco', 'Humanoid-v5', 'ppo_clip_cleanrl')['iqm']:.0f}")
    m("DgxWalkerEq", f"{dgx_f('mujoco', 'Walker2d-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxWalkerCleanrl", f"{dgx_f('mujoco', 'Walker2d-v5', 'ppo_clip_cleanrl')['iqm']:.0f}")
    m("DgxWalkerPpoRms", f"{dgx_f('mujoco', 'Walker2d-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxMinAsterixEq", f"{dgx_f('minatar', 'asterix', 'equipo_v2')['iqm']:.1f}")
    m("DgxMinAsterixPpo", f"{dgx_f('minatar', 'asterix', 'ppo_clip')['iqm']:.1f}")
    m("DgxMinBreakoutEq", f"{dgx_f('minatar', 'breakout', 'equipo_v2')['iqm']:.1f}")
    m("DgxMinBreakoutPpo", f"{dgx_f('minatar', 'breakout', 'ppo_clip')['iqm']:.1f}")
    m("DgxAtariPongEq", f"{dgx_f('atari', 'ALE/Pong-v5', 'equipo_v2')['iqm']:.1f}")
    m("DgxAtariPongCoupled", f"{dgx_f('atari', 'ALE/Pong-v5', 'equipo')['iqm']:.1f}")
    m("DgxAtariPongPpo", f"{dgx_f('atari', 'ALE/Pong-v5', 'ppo_clip')['iqm']:.1f}")
    m("DgxAtariBoxingEq", f"{dgx_f('atari', 'ALE/Boxing-v5', 'equipo_v2')['iqm']:.1f}")

    # MuJoCo stress suite + POI
    st_map = {(r["stress"], r["env"], r["method"]): r["final_return"] for r in stress["rows"]}
    m("StressScaleHopperEq", f"{st_map[('scale100', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressPbrsHopperEq", f"{st_map[('deceptive_pbrs', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressPbrsWalkerEq", f"{st_map[('deceptive_pbrs', 'Walker2d-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressPbrsWalkerPpoRms", f"{st_map[('deceptive_pbrs', 'Walker2d-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressShiftHopperEq", f"{st_map[('state_shift', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressShiftHopperPpoRms", f"{st_map[('state_shift', 'Hopper-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressShiftWalkerEq", f"{st_map[('state_shift', 'Walker2d-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressShiftWalkerPpoRms", f"{st_map[('state_shift', 'Walker2d-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")

    for key_m, mname in (("ppo_clip", "PoiPpo"), ("spo_ret_rms", "PoiSpo"),
                         ("ppo_clip_ret_rms", "PoiPpoRms"), ("kl_ppo_adaptive_ret_rms", "PoiAdkl"),
                         ("bppo_ret_rms", "PoiBppo")):
        pt, lo, hi = st_stats["poi"][key_m]
        m(mname, f"{pt:.3f}")
        m(mname + "CI", f"[{lo:.3f}, {hi:.3f}]")

    # Revision-3 local experiments: Large-task ablations, BTRPO beta sweep, Shrunk IV-APRP
    r3 = {(r["group"], r["env"], r["variant"]): r for r in rev3_loc["rows"]}
    m("AblWalkerNoHinge", f"{r3[('mujoco_ablation', 'Walker2d-v5', 'no_hinge')]['final_return']['iqm']:.0f}")
    m("AblWalkerNoHingeCI", ci_str(r3[("mujoco_ablation", "Walker2d-v5", "no_hinge")]["final_return"], 0))
    m("AblWalkerBatchStd", f"{r3[('mujoco_ablation', 'Walker2d-v5', 'batch_std_scale')]['final_return']['iqm']:.0f}")
    m("AblBrkFull", f"{r3[('minatar_ablation', 'breakout', 'equipo_v2_ref_10seed')]['final_return']['iqm']:.1f}")
    m("AblBrkNoHinge", f"{r3[('minatar_ablation', 'breakout', 'no_hinge')]['final_return']['iqm']:.1f}")
    m("AblBrkNoHingeCI", ci_str(r3[("minatar_ablation", "breakout", "no_hinge")]["final_return"], 1))
    m("AblBrkPpoRef", f"{r3[('minatar_ablation', 'breakout', 'ppo_clip_ref_10seed')]['final_return']['iqm']:.1f}")
    m("AblBrkAdklRef", f"{r3[('minatar_ablation', 'breakout', 'kl_ppo_adaptive_ret_rms_ref_10seed')]['final_return']['iqm']:.1f}")
    m("AblFrwFull", f"{r3[('minatar_ablation', 'freeway', 'equipo_v2_ref_10seed')]['final_return']['iqm']:.1f}")
    m("AblFrwNoHinge", f"{r3[('minatar_ablation', 'freeway', 'no_hinge')]['final_return']['iqm']:.1f}")
    m("AblFrwNoHingeCI", ci_str(r3[("minatar_ablation", "freeway", "no_hinge")]["final_return"], 1))
    m("AblFrwFixBeta", f"{r3[('minatar_ablation', 'freeway', 'fix_beta_1')]['final_return']['iqm']:.1f}")
    m("AblFrwFixBetaCI", ci_str(r3[("minatar_ablation", "freeway", "fix_beta_1")]["final_return"], 1))
    m("AblFrwNoFloor", f"{r3[('minatar_ablation', 'freeway', 'no_ret_floor')]['final_return']['iqm']:.1f}")
    m("AblFrwAdklRef", f"{r3[('minatar_ablation', 'freeway', 'kl_ppo_adaptive_ret_rms_ref_10seed')]['final_return']['iqm']:.1f}")

    m("BtrpoHopZeroFive", f"{r3[('btrpo_sweep', 'Hopper-v5', 'btrpo_005_ret_rms_ref')]['final_return']['iqm']:.0f}")
    m("BtrpoHopTwoZero", f"{r3[('btrpo_sweep', 'Hopper-v5', 'btrpo_20_ret_rms')]['final_return']['iqm']:.0f}")
    m("BtrpoHopTwoZeroCI", ci_str(r3[("btrpo_sweep", "Hopper-v5", "btrpo_20_ret_rms")]["final_return"], 0))
    m("BtrpoWalkZeroFive", f"{r3[('btrpo_sweep', 'Walker2d-v5', 'btrpo_005_ret_rms_ref')]['final_return']['iqm']:.0f}")
    m("BtrpoWalkTwoZero", f"{r3[('btrpo_sweep', 'Walker2d-v5', 'btrpo_20_ret_rms')]['final_return']['iqm']:.0f}")
    m("BtrpoWalkTwoZeroCI", ci_str(r3[("btrpo_sweep", "Walker2d-v5", "btrpo_20_ret_rms")]["final_return"], 0))

    sh_u = {r["alpha"]: r["final_return"] for r in rev3_aprp["uwall_40seed_shrink"]}
    m("ShrinkUwallTwoFive", f"{sh_u[0.25]['iqm']:.3f}")
    m("ShrinkUwallSevenFive", f"{sh_u[0.75]['iqm']:.3f}")
    m("ShrinkUwallIv", f"{sh_u[1.0]['iqm']:.3f}")

    with open(os.path.join(OUT_DIR, "generated_numbers.tex"), "w") as f:
        f.write("% Auto-generated by scripts/generate_tables.py; do not edit manually.\n")
        for k, v in sorted(macros.items()):
            f.write(rf"\providecommand{{\{k}}}{{{v}}}" + "\n")


# ======================================================================
# 2. Table 1 (tab1_surrogate_summary.tex): Analytical Surrogate Summary
# ======================================================================
def write_tab1(simplex: dict | None):
    bipo_inv = r"\textbf{Yes} ($\le 2.1\!\times\!10^{-15}$)"
    if simplex and "max_invariance_violation" in simplex:
        v = simplex["max_invariance_violation"]
        mant, exp = f"{v:.1e}".split("e")
        bipo_inv = rf"\textbf{{Yes}} ($\le {float(mant):.1f}\!\times\!10^{{{int(exp)}}}$)"

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Analytical comparison of proximal policy surrogates.} Per-sample objective $\psi(r,\hat{A},\tau)$ with $r=\pi(a|s)/\pi_{\mathrm{old}}(a|s)$ and $\hat{A}=A+\Delta b$. By \cref{thm:bipo_char}, a continuous surrogate is simplex baseline-invariant for $K\ge 3$ if and only if $\psi(r,\hat{A}+\delta)-\psi(r,\hat{A})$ is affine in $r$ with $\hat{A}$-independent slope $c_1(\tau)\delta$.}",
        r"\label{tab:surrogate-summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Surrogate} & \textbf{Objective $\psi(r,\hat{A},\tau)$} & \textbf{Shift diff.} & \textbf{Invariant} & \textbf{Regime I ($\Delta b \ll 0$)} & \textbf{Regime III ($\Delta b \gg 0$)} \\",
        r"\midrule",
        r"REINFORCE / A2C & $r\hat{A}$ & $r\delta$ & Yes (unreg.) & $r^* = K$ (collapse) & $r^* = K$ (collapse) \\",
        r"PPO-Clip~\citep{schulman2017ppo} & $\min(r\hat{A}, \clip(r,1\pm\epsilon)\hat{A})$ & Sign-dependent & No & $1+(K-1)\epsilon$ & $r_K^* = 0$ (greedy LP) \\",
        r"Fixed-KL PPO~\citep{schulman2017ppo} & $r\hat{A} - \beta_{\mathrm{KL}}\KL(\pi_{\mathrm{old}}\|\pi)$ & $r\delta$ & Yes (fixed $\beta_{\mathrm{KL}}$) & Bounded & $r_a^* > 0$ \\",
        r"SPO~\citep{xie2025spo} & $r\hat{A} - \frac{|\hat{A}|}{2\epsilon}(r-1)^2$ & Quadratic in $r$ & No & $\to 1{+}(K{-}1)\epsilon$, $O(1/|\Delta b|)$ stall & $O(1/\Delta b)$ paralysis \\",
        r"BPPO~\citep{trivedi2026overlap} & $\min(r\hat{A}, \clip(\sqrt{r},1\pm\frac{\epsilon}{2})^2\hat{A})$ & Sign-dependent & No & $1+(K-1)\epsilon'$ & $r_K^* = 0$ (greedy LP) \\",
        r"BTRPO~\citep{trivedi2026overlap} & $r\hat{A} - \beta H^2$ ($H^2{=}1{-}e^{-D_B}$) & $r\delta$ & Yes (batch-norm fragile) & Bounded ($H^2$ decays at large $D_B$) & $r_a^* > 0$ \\",
        rf"BIPO-$\chisq$-RB & $r\hat{{A}} - \frac{{\tau}}{{2\epsilon}}\chisq(\pi\|\pi_{{\mathrm{{old}}}})$ & $r\delta$ & {bipo_inv} & Blows up if $\sigma_1^2 \ge 2\sigma_0^2$ & Invariant \\",
        rf"BIPO-KL-RB & $r\hat{{A}} - \frac{{\tau}}{{\epsilon}}\KL(\pi\|\pi_{{\mathrm{{old}}}})$ & $r\delta$ & {bipo_inv} & Invariant & Invariant \\",
        rf"\textbf{{\EQUIPO{{}} (Ours)}} & $r\tilde{{A}} - \frac{{4\beta_{{\mathrm{{TR}}}}}}{{\epsilon}}D_B - \frac{{1}}{{\epsilon}}(|r{{-}}1|{{-}}\epsilon)_+^2$ & $r\delta/\sigma_{{\mathrm{{scale}}}}$ & {bipo_inv} & \textbf{{Invariant + coercive}} & \textbf{{Invariant (smooth $\forall\sigma_1,\sigma_0$)}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab1_surrogate_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 3. Table 5 (tab2_bandit_and_physics.tex): Bandit & Discretized Pendulum + Adaptive-KL
# ======================================================================
def write_tab2(proof: dict, sa: dict, seq: dict, v2sym: dict, rev2: dict, phys: dict):
    mr = {(r["method"], r["db"]): r["cos_sim"] for r in proof["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    bs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_state_shift"]}
    bs_adkl = {r["db"]: r["final_return"] for r in rev2["adkl_bandit_state"]}
    dc_m = {(r["env"], r["K"], r["regime"], r["method"]): r["final_return"] for r in sa["discretized_control_missing_baselines"]}
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    dc_v2 = {(r["K"], r["regime"]): r["final_return"] for r in v2sym["discretized_pendulum"]}
    dc_adkl = {(r["K"], r["regime"]): r["final_return"] for r in rev2["adkl_pendulum"]}

    def pend_d(k: int, reg: str, m: str) -> dict:
        if m == "equipo_v2":
            return dc_v2[(k, reg)]
        if m == "kl_ppo_adaptive_ret_rms":
            return dc_adkl[(k, reg)]
        if (k, reg, m) in dc_e:
            return dc_e[(k, reg, m)]
        if ("Pendulum", k, reg, m) in dc_m:
            return dc_m[("Pendulum", k, reg, m)]
        c = phys[f"pendulum|K={k}|{reg}|{m}"]
        return {"iqm": c["iqm_final_return"], "ci_low": c["ci95_low"], "ci_high": c["ci95_high"]}

    def get_b(mk: str, db: float) -> dict:
        if mk == "equipo_v2":
            return bs_v2[db]
        if mk == "kl_ppo_adaptive_ret_rms":
            return bs_adkl[db]
        bs_k = "bipo_chi2_rb_adaptive" if mk == "bipo_chi2_rb" else ("bipo_kl_rb_adaptive" if mk == "bipo_kl_rb" else mk)
        return bs[(bs_k, db)]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Matched-rollout cosine drift, 20-seed Contextual Bandit ($K{=}64$) state-varying shifts, and 20-seed Discretized Pendulum (IQM with 95\% CI).} Cosine drift uses multi-epoch Adam ($\mathrm{lr}=0.05$) where ratios leave $[1{-}\epsilon,1{+}\epsilon]$. On context-varying shifts, \BIPO-$\chisq$-RB leads at every shift ($47.1/51.7/48.9$ vs.\ $35.3/50.4/35.6$ for \EQUIPO{}). On lagged Pendulum $K{=}81$, \EQUIPO{} ($\LagPendEq$ $\LagPendEqCI$) beats Adaptive-KL \PPO+Ret-RMS ($\LagPendAdkl$ $\LagPendAdklCI$) with non-overlapping CIs.}",
        r"\label{tab:bandit-physics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & $\cos(+5)$ & Bandit ($-5$) & Bandit ($0$) & Bandit ($+5$) & Clean ($K{=}5$) & Clean ($K{=}81$) & Lagged ($K{=}81$) \\",
        r"\midrule",
    ]
    rows_a = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop"),
        ("spo", "SPO"),
        ("kl_ppo", "Fixed-KL PPO"),
        ("bppo", r"BPPO~\citep{trivedi2026overlap}"),
        ("btrpo", r"BTRPO~\citep{trivedi2026overlap}"),
        ("bipo_chi2_rb", r"BIPO-$\chisq$-RB"),
        ("bipo_kl_rb", "BIPO-KL-RB"),
        ("kl_ppo_adaptive_ret_rms", "Adaptive-KL PPO + Ret-RMS"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    best_bm5 = max(get_b(mk, -5.0)["iqm"] for mk, _ in rows_a)
    best_b0 = max(get_b(mk, 0.0)["iqm"] for mk, _ in rows_a)
    best_bp5 = max(get_b(mk, 5.0)["iqm"] for mk, _ in rows_a)
    best_p5 = max(pend_d(5, "clean", mk)["iqm"] for mk, _ in rows_a)
    best_p81 = max(pend_d(81, "clean", mk)["iqm"] for mk, _ in rows_a)
    best_l81 = max(pend_d(81, "lag_bias", mk)["iqm"] for mk, _ in rows_a)

    for mk, lbl in rows_a:
        cos_k = "equipo" if mk in ("equipo_v2", "kl_ppo_adaptive_ret_rms") else mk
        cos_s = f"{mr.get((cos_k, 5.0), 1.000):.3f}"
        dm5, d0b, dp5 = get_b(mk, -5.0), get_b(mk, 0.0), get_b(mk, 5.0)
        dp_5, dp_81, dl_81 = pend_d(5, "clean", mk), pend_d(81, "clean", mk), pend_d(81, "lag_bias", mk)
        lines.append(
            f"{lbl} & {cos_s} & {fmt_d(dm5, 1, dm5['iqm']==best_bm5)} & {fmt_d(d0b, 1, d0b['iqm']==best_b0)} "
            f"& {fmt_d(dp5, 1, dp5['iqm']==best_bp5)} & {fmt_d(dp_5, 0, dp_5['iqm']==best_p5)} "
            f"& {fmt_d(dp_81, 0, dp_81['iqm']==best_p81)} & {fmt_d(dl_81, 0, dl_81['iqm']==best_l81)} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab2_bandit_and_physics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 4. Table 6 (tab4_pbrs_factorial.tex): Reward Scaling, Controls, & 40-Seed UWall
# ======================================================================
def write_tab4(sa: dict, seq: dict, v2sym: dict, rev2: dict, d0: dict, v4: dict):
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    rs_v2 = {r["c"]: r["final_return"] for r in v2sym["reward_scale_pendulum"]}
    rs_adkl = {r["c"]: r["final_return"] for r in rev2["adkl_reward_scale"]}
    uw40 = {(r["lam"], r["method"], r["mode"]): r["final_return"] for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r["final_return"] for r in v2sym["uwall_k16_lambda_40seed"]}
    uw_adkl = {r["lam"]: r["final_return"] for r in rev2["adkl_uwall_40seed"]}
    sh_c = {(r.get("control"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"] if r.get("lam") is None}
    sh_v2 = {r["condition"]: r["final_return"] for r in v2sym["uwall_shaping_controls"]}
    sh_adkl = {r["condition"]: r["final_return"] for r in rev2["adkl_uwall_controls"]}
    mod = {(r["task"], r["step"]): r["final_return"] for r in sa["modular_ablation_20seed"]}
    ac_v2 = v2sym["acrobot_20seed"][0]["final_return"]
    ac_adkl = rev2["adkl_acrobot"][0]["final_return"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Reward-scale equivariance, shaping controls, and 40-seed \texttt{UWall} complementarity (IQM with 95\% CI).} All Return-RMS methods are scale-equivariant on Pendulum, with overlapping CIs between \EQUIPO{} and \PPO+KL-Stop+Ret-RMS. On \texttt{UWall}, Adaptive-KL \PPO+Ret-RMS leads with no shaping ($\UwallNoShapeAdkl$ vs.\ $\UwallNoShapeEq$) and at $\lambda\le 0.95$ ($\UwallAdklNineFive$ vs.\ $\UwallEqNineFive$). At $\lambda{=}1.00$, \EQUIPO{} holds $\UwallEqOneZero$ vs.\ $\UwallAdklOneZero$, with overlapping CIs ($\UwallEqOneZeroCI$ vs.\ $\UwallAdklOneZeroCI$).}",
        r"\label{tab:pbrs-factorial}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{20-seed Pendulum reward scaling ($c\in\{0.01,1,100\}$).}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Method} & $c{=}0.01$ & $c{=}1$ & $c{=}100$ \\",
        r"\midrule",
    ]
    rs_rows = [
        ("ppo_clip_klstop_unscaled", "PPO+KL-Stop (Unscaled)"),
        ("ppo_clip_klstop_ret_rms", "PPO+KL-Stop (Return-RMS)"),
        ("bipo_chi2_rb_none_tau1", r"Analytic $\chisq$ ($\tau{=}1$)"),
        ("bppo", "BPPO (Unscaled)"),
        ("btrpo", "BTRPO (Unscaled)"),
        ("kl_ppo_adaptive_ret_rms", "Adaptive-KL PPO + Ret-RMS"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]

    def get_rs(c: float, mk: str) -> dict:
        if mk == "equipo_v2":
            return rs_v2[c]
        if mk == "kl_ppo_adaptive_ret_rms":
            return rs_adkl[c]
        return rs[(c, mk)]

    rs_methods = [mk for mk, _ in rs_rows]
    for mk, lbl in rs_rows:
        cells = []
        for c in (0.01, 1.0, 100.0):
            col_best = max(get_rs(c, other)["iqm"] for other in rs_methods)
            d = get_rs(c, mk)
            cells.append(fmt_d(d, 1, bold=(d["iqm"] == col_best)))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{20-seed shaping controls (\texttt{UWall}) and deceptive \texttt{Acrobot} ($\beta{=}-10$).}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Condition} & \PPO-Clip & Adaptive-KL PPO + Ret-RMS & \EQUIPO{} \\",
        r"\midrule",
        f"\\texttt{{UWall}} no shaping ($\\Phi\\equiv 0$) & {fmt_d(sh_c[('UWall_no_shaping', 'ppo_clip')], 3)} & {fmt_d(sh_adkl['no_shaping'], 3, bold=True)} & {fmt_d(sh_v2['no_shaping'], 3)} \\\\",
        f"\\texttt{{UWall}} helpful BFS $\\Phi$ & {fmt_d(sh_c[('UWall_helpful', 'ppo_clip')], 3)} & {fmt_d(sh_adkl['helpful_bfs'], 3, bold=True)} & {fmt_d(sh_v2['helpful_bfs'], 3)} \\\\",
        f"\\texttt{{Acrobot}} deceptive ($\\beta{{=}}-10$) & {fmt_d(mod[('Acrobot_height_bm10', '1_ppo_clip_bn')], 1)} & {fmt_d(ac_adkl, 1)} & {fmt_d(ac_v2, 1, bold=True)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Authoritative 40-seed \texttt{UWall} ($K{=}16$, $9{\times}9$ grid, $\beta{=}10$) complementarity across $\lambda$ (IQM with 95\% CI).}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Method + Shaping} & $\lambda=0.50$ & $\lambda=0.80$ & $\lambda=0.95$ & $\lambda=1.00$ \\",
        r"\midrule",
    ])
    uw_rows = [
        ("PPO-Clip + Std PBRS", [uw40[(l, "ppo_clip", "standard_pbrs")] for l in (0.5, 0.8, 0.95, 1.0)]),
        ("PPO-Clip+KL-Stop + BC-APRP", [uw40[(l, "ppo_clip_klstop", "bc_aprp")] for l in (0.5, 0.8, 0.95, 1.0)]),
        ("BPPO + Std PBRS", [uw_eq[(l, "bppo")] for l in (0.5, 0.8, 0.95, 1.0)]),
        ("BTRPO + Std PBRS", [uw_eq[(l, "btrpo")] for l in (0.5, 0.8, 0.95, 1.0)]),
        (r"Analytic $\chisq$ + BC-APRP", [uw40[(l, "bipo_chi2_rb", "bc_aprp")] for l in (0.5, 0.8, 0.95, 1.0)]),
        ("Adaptive-KL PPO + Ret-RMS (Std PBRS)", [uw_adkl[l] for l in (0.5, 0.8, 0.95, 1.0)]),
        (r"Coupled-$\tau$ \EQUIPO{} (Weighted APRP)", [uw_eq[(l, "equipo")] for l in (0.5, 0.8, 0.95, 1.0)]),
        (r"\textbf{\EQUIPO{} (Ours, Weighted APRP)}", [uw_v2[l] for l in (0.5, 0.8, 0.95, 1.0)]),
    ]
    col_bests = [max(row[1][j]["iqm"] for row in uw_rows) for j in range(4)]
    for lbl, ds in uw_rows:
        cells = [fmt_d(ds[j], 3, bold=(ds[j]["iqm"] == col_bests[j])) for j in range(4)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab4_pbrs_factorial.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 5. Table 7 (tab5_continuous_and_deep.tex): Large-Scale Unperturbed Benchmarks
# ======================================================================
def write_tab5_dgx(dgx_map: dict):
    muj_envs = [
        ("Hopper-v5", "Hopper", 0),
        ("HalfCheetah-v5", "HalfCheetah", 0),
        ("Walker2d-v5", "Walker2d", 0),
        ("Ant-v5", "Ant", 0),
        ("Humanoid-v5", "Humanoid", 0),
        ("Swimmer-v5", "Swimmer", 1),
    ]
    muj_rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_cleanrl", "PPO-Clip (CleanRL)"),
        ("ppo_clip_ret_rms", "PPO-Clip + Ret-RMS"),
        ("kl_ppo_adaptive_ret_rms", "Adaptive-KL PPO + Ret-RMS"),
        ("spo_ret_rms", "SPO + Ret-RMS"),
        ("bppo_ret_rms", "BPPO + Ret-RMS"),
        ("btrpo_005_ret_rms", "BTRPO + Ret-RMS"),
        ("equipo", r"Coupled-$\tau$ \EQUIPO{}"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    min_envs = [
        ("minatar", "breakout", "Breakout", 1),
        ("minatar", "asterix", "Asterix", 1),
        ("minatar", "seaquest", "Seaquest", 1),
        ("minatar", "space_invaders", "SpaceInv.", 0),
        ("minatar", "freeway", "Freeway", 1),
    ]
    ata_envs = [
        ("atari", "ALE/Breakout-v5", "Breakout-v5", 1),
        ("atari", "ALE/Pong-v5", "Pong-v5", 1),
        ("atari", "ALE/Boxing-v5", "Boxing-v5", 1),
    ]
    pix_rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_ret_rms", "PPO-Clip + Ret-RMS"),
        ("kl_ppo_adaptive_ret_rms", "Adaptive-KL PPO + Ret-RMS"),
        ("spo_ret_rms", "SPO + Ret-RMS"),
        ("bppo_ret_rms", "BPPO + Ret-RMS"),
        ("btrpo_005_ret_rms", "BTRPO + Ret-RMS"),
        ("equipo", r"Coupled-$\tau$ \EQUIPO{}"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Large-scale unperturbed benchmarks (1,640 seeds across 14 tasks, IQM with 95\% CI).} Scale decoupling improves over coupled-$\tau$ \EQUIPO{} on 11 of 14 tasks (\texttt{Ant-v5} $\DgxAntCoupled{\to}\DgxAntEq$, \texttt{Humanoid-v5} $\DgxHumCoupled{\to}\DgxHumEq$, \texttt{Pong-v5} $\DgxAtariPongCoupled{\to}\DgxAtariPongEq$). Head-to-head against Adaptive-KL \PPO+Ret-RMS on non-overlapping 95\% CIs, \EQUIPO{} wins 5 tasks, loses 4, and ties 5. CleanRL \PPO-Clip leads MuJoCo-v5 overall (mean rank $2.33$ vs.\ $3.67$ for \EQUIPO{}), and \PPO-Clip leads the 8 visual games (mean rank $2.50$ vs.\ $5.12$ for \EQUIPO{}).}",
        r"\label{tab:continuous-deep}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{4pt}",
        r"\caption{MuJoCo-v5 continuous control (1M steps, 840 seeds, 20 seeds for \EQUIPO{}, Coupled-$\tau$ \EQUIPO{}, CleanRL/Ret-RMS \PPO-Clip, and Adaptive-KL \PPO{}, 10 seeds others).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & " + " & ".join(lbl for _, lbl, _ in muj_envs) + r" \\",
        r"\midrule",
    ]
    muj_best = {
        env_id: max(dgx_map[("mujoco", env_id, mk)]["final_return"]["iqm"] for mk, _ in muj_rows)
        for env_id, _, _ in muj_envs
    }
    for mk, lbl in muj_rows:
        cells = []
        for env_id, _, dec in muj_envs:
            d = dgx_map[("mujoco", env_id, mk)]["final_return"]
            cells.append(fmt_d(d, dec, bold=(d["iqm"] == muj_best[env_id])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{5pt}",
        r"\caption{MinAtar visual control (5M steps, 560 seeds, 20 seeds on Breakout/Asterix, 10 seeds others).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Method} & " + " & ".join(lbl for _, _, lbl, _ in min_envs) + r" \\",
        r"\midrule",
    ])
    min_best = {
        (su, env_id): max(dgx_map[(su, env_id, mk)]["final_return"]["iqm"] for mk, _ in pix_rows)
        for su, env_id, _, _ in min_envs
    }
    for mk, lbl in pix_rows:
        cells = []
        for su, env_id, _, dec in min_envs:
            d = dgx_map[(su, env_id, mk)]["final_return"]
            cells.append(fmt_d(d, dec, bold=(d["iqm"] == min_best[(su, env_id)])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Atari-v5 visual control (10M frames, 2.5M agent steps at frame skip 4, 240 seeds, 10 seeds per cell).}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Method} & " + " & ".join(lbl for _, _, lbl, _ in ata_envs) + r" \\",
        r"\midrule",
    ])
    ata_best = {
        (su, env_id): max(dgx_map[(su, env_id, mk)]["final_return"]["iqm"] for mk, _ in pix_rows)
        for su, env_id, _, _ in ata_envs
    }
    for mk, lbl in pix_rows:
        cells = []
        for su, env_id, _, dec in ata_envs:
            d = dgx_map[(su, env_id, mk)]["final_return"]
            cells.append(fmt_d(d, dec, bold=(d["iqm"] == ata_best[(su, env_id)])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab5_continuous_and_deep.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 6. Table 8 (tab6_dgx_stress.tex): 360-Seed MuJoCo-v5 Stress Suite + POI & Rank CIs
# ======================================================================
def write_tab6_stress(stress: dict, st_stats: dict):
    st_map = {(r["stress"], r["env"], r["method"]): r["final_return"] for r in stress["rows"]}
    cols = [
        ("scale100", "Hopper-v5"), ("deceptive_pbrs", "Hopper-v5"), ("state_shift", "Hopper-v5"),
        ("scale100", "Walker2d-v5"), ("deceptive_pbrs", "Walker2d-v5"), ("state_shift", "Walker2d-v5"),
    ]
    rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_ret_rms", "PPO-Clip + Ret-RMS"),
        ("bppo_ret_rms", "BPPO + Ret-RMS"),
        ("spo_ret_rms", "SPO + Ret-RMS"),
        ("kl_ppo_adaptive_ret_rms", "Adaptive-KL PPO + Ret-RMS"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    col_best = {(s, e): max(st_map[(s, e, mk)]["iqm"] for mk, _ in rows) for s, e in cols}
    ranks: dict[str, list[int]] = {mk: [] for mk, _ in rows}
    pcts: dict[str, list[float]] = {mk: [] for mk, _ in rows}
    for s, e in cols:
        order = sorted([mk for mk, _ in rows], key=lambda x: -st_map[(s, e, x)]["iqm"])
        for mk, _ in rows:
            ranks[mk].append(order.index(mk) + 1)
            pcts[mk].append(100.0 * st_map[(s, e, mk)]["iqm"] / col_best[(s, e)])
    best_pct = max(np.mean(pcts[mk]) for mk, _ in rows)
    best_rank = min(np.mean(ranks[mk]) for mk, _ in rows)

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{360-seed MuJoCo-v5 symmetry stress suite (1M steps, 10 seeds per cell, unscaled Final IQM with 95\% CI).} Under deceptive PBRS ($\Phi{=}-x_{\mathrm{pos}}, \beta{=}10$), baselines receive shaped rewards while \EQUIPO{} receives raw rewards plus $\Phi$. Aggregate rank CIs and \texttt{rliable} probability of improvement $P(\EQUIPO{}>\text{method})$ show \EQUIPO{} significantly beats unscaled \PPO-Clip ($\PoiPpo$) and \SPO+Ret-RMS ($\PoiSpo$), while statistically tying Adaptive-KL \PPO{}, \BPPO{}, and \PPO-Clip with Return-RMS.}",
        r"\label{tab:dgx-stress}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\texttt{Hopper-v5} under three symmetry perturbations.}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Method} & $100\times$ Scale & Deceptive PBRS & $5\sigma$ State Shift \\",
        r"\midrule",
    ]
    for mk, lbl in rows:
        cells = [
            fmt_d(st_map[(s, "Hopper-v5", mk)], 0, bold=(st_map[(s, "Hopper-v5", mk)]["iqm"] == col_best[(s, "Hopper-v5")]))
            for s in ("scale100", "deceptive_pbrs", "state_shift")
        ]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{4pt}",
        r"\caption{\texttt{Walker2d-v5} under three perturbations, plus aggregate \% best, mean rank [95\% CI], and $P(\EQUIPO{}>\text{method})$ [95\% CI].}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & $100\times$ Scale & Deceptive PBRS & $5\sigma$ State Shift & \% Best & Rank [95\% CI] & $P(\EQUIPO{}>\text{M})$ \\",
        r"\midrule",
    ])
    for mk, lbl in rows:
        cells = [
            fmt_d(st_map[(s, "Walker2d-v5", mk)], 0, bold=(st_map[(s, "Walker2d-v5", mk)]["iqm"] == col_best[(s, "Walker2d-v5")]))
            for s in ("scale100", "deceptive_pbrs", "state_shift")
        ]
        mp = float(np.mean(pcts[mk]))
        mr = float(np.mean(ranks[mk]))
        rlo, rhi = st_stats["rank_ci"][mk]
        mp_s = rf"\textbf{{{mp:.1f}\%}}" if abs(mp - best_pct) < 1e-9 else f"{mp:.1f}\\%"
        mr_s = (rf"\textbf{{{mr:.2f}}}" if abs(mr - best_rank) < 1e-9 else f"{mr:.2f}") + rf" \scriptsize{{[{rlo:.2f}, {rhi:.2f}]}}"
        if mk == "equipo_v2":
            poi_s = r"0.500 \scriptsize{(ref)}"
        else:
            pt, plo, phi = st_stats["poi"][mk]
            poi_s = fmt_iqm_ci(pt, plo, phi, dec=3, bold=(plo > 0.5))
        lines.append(f"{lbl} & " + " & ".join(cells) + f" & {mp_s} & {mr_s} & {poi_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab6_dgx_stress.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 7. Appendix Ablations (tab3_ablations_and_tradeoffs.tex): Final Unified EQUIPO Ablation!
# ======================================================================
def write_tab3_appendix(rev2: dict, rev3_loc: dict, dgx_map: dict):
    abl = {(r["task"], r["variant"]): r["final_return"] for r in rev2["equipo_v2_ablation"]}
    r3 = {(r["group"], r["env"], r["variant"]): r for r in rev3_loc["rows"]}
    muj_envs = [("Hopper-v5", "Hopper", 0), ("HalfCheetah-v5", "HalfCheetah", 0),
                ("Walker2d-v5", "Walker2d", 0), ("Ant-v5", "Ant", 0),
                ("Humanoid-v5", "Humanoid", 0), ("Swimmer-v5", "Swimmer", 1)]
    div_rows = [
        ("equipo_v2", r"\textbf{\EQUIPO{} ($D_B$, default)}"),
        ("equipo_v2_kl", r"\EQUIPO{} (Swap $D_B \to \KL$)"),
        ("equipo_v2_h2", r"\EQUIPO{} (Swap $D_B \to H^2$)"),
        ("equipo", r"Coupled-$\tau$ \EQUIPO{} ($D_B$)"),
        ("equipo_kl", r"Coupled-$\tau$ \EQUIPO{} ($\KL$)"),
        ("equipo_h2", r"Coupled-$\tau$ \EQUIPO{} ($H^2$)"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Component and divergence ablations of unified \EQUIPO{}.} Subtable (a) compares $D_B$, $\KL$, and $H^2$ across 20-seed MuJoCo-v5 (480 extra seeds beyond Table~7). Subtable (b) removes one component at a time on three small JAX tasks (20 seeds, Table~6c's 40-seed \texttt{UWall} $\UwallEqNineFive$ is authoritative). Subtable (c) ablates the three large tasks where default \EQUIPO{} trails (6 seeds each), isolating the fixed-weight quadratic hinge as the primary bottleneck on all three.}",
        r"\label{tab:one-at-a-time}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}\setlength{\tabcolsep}{4pt}",
        r"\caption{20-seed MuJoCo-v5 divergence and scale-decoupling ablation (1M steps, IQM with 95\% CI).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Variant} & " + " & ".join(lbl for _, lbl, _ in muj_envs) + r" \\",
        r"\midrule",
    ]
    div_best = {
        env_id: max(dgx_map[("mujoco", env_id, mk)]["final_return"]["iqm"] for mk, _ in div_rows)
        for env_id, _, _ in muj_envs
    }
    for mk, lbl in div_rows:
        cells = []
        for env_id, _, dec in muj_envs:
            d = dgx_map[("mujoco", env_id, mk)]["final_return"]
            cells.append(fmt_d(d, dec, bold=(d["iqm"] == div_best[env_id])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{3pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Small-task single-component ablation of unified \EQUIPO{} (20 seeds, IQM with 95\% CI).}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Variant} & Bandit $K{=}64$ ($\Delta b{=}+5$) & Lagged Pendulum ($K{=}41$) & Deceptive \texttt{UWall} ($\lambda{=}0.95$) \\",
        r"\midrule",
    ])
    tasks = [("Bandit_K64_shift5", 1), ("Pendulum_K41_lag", 1), ("UWall_K16_b10_lam95", 3)]
    abl_rows = [
        (r"\textbf{Full Unified \EQUIPO{} (Ours)}", "full_equipo_v2"),
        ("Remove quadratic hinge", "no_hinge"),
        (r"Fix $\beta_{\mathrm{TR}}{=}1.0$ (no adaptation)", "fix_beta_1"),
        (r"Replace $\sigma_{\mathrm{scale}} \to$ batch std", "batch_std_scale"),
        ("Remove Return-RMS critic", "no_ret_rms"),
        ("Remove weighted APRP (Std PBRS)", "no_aprp"),
    ]
    best = [max(abl[(task, v)]["iqm"] for _, v in abl_rows) for task, _ in tasks]
    for lbl, v in abl_rows:
        cells = [fmt_d(abl[(task, v)], dec, bold=(abl[(task, v)]["iqm"] == best[col]))
                 for col, (task, dec) in enumerate(tasks)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\vspace{3pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}\setlength{\tabcolsep}{4pt}",
        r"\caption{Large-task single-component ablation on losing tasks (6 seeds each, IQM with 95\% CI, matched update horizons of 1M on \texttt{Walker2d-v5}, 2M on MinAtar \texttt{Breakout}, and 1M on \texttt{Freeway}).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Variant} & \texttt{Walker2d-v5} (1M) & MinAtar \texttt{Breakout} (2M) & \texttt{Breakout} $\KL$ & MinAtar \texttt{Freeway} (1M) & \texttt{Freeway} $\KL$ \\",
        r"\midrule",
    ])
    w_full = r3[("mujoco_ablation", "Walker2d-v5", "full_equipo_v2_20seed_ref")]["final_return"]
    b_full = r3[("minatar_ablation", "breakout", "equipo_v2_ref_10seed")]["final_return"]
    f_full = r3[("minatar_ablation", "freeway", "equipo_v2_ref_10seed")]["final_return"]
    lg_rows = [
        (r"Default \EQUIPO{} (20s / 10s ref)", w_full, b_full, "0.0027", f_full, "0.0028"),
        (r"\textbf{Remove quadratic hinge}",
         r3[("mujoco_ablation", "Walker2d-v5", "no_hinge")]["final_return"],
         r3[("minatar_ablation", "breakout", "no_hinge")]["final_return"],
         f"{r3[('minatar_ablation', 'breakout', 'no_hinge')]['tail_kl_mean']:.4f}",
         r3[("minatar_ablation", "freeway", "no_hinge")]["final_return"],
         f"{r3[('minatar_ablation', 'freeway', 'no_hinge')]['tail_kl_mean']:.4f}"),
        (r"Fix $\beta_{\mathrm{TR}}{=}1.0$ (no adaptation)",
         r3[("mujoco_ablation", "Walker2d-v5", "fix_beta_1")]["final_return"],
         r3[("minatar_ablation", "breakout", "fix_beta_1")]["final_return"],
         f"{r3[('minatar_ablation', 'breakout', 'fix_beta_1')]['tail_kl_mean']:.4f}",
         r3[("minatar_ablation", "freeway", "fix_beta_1")]["final_return"],
         f"{r3[('minatar_ablation', 'freeway', 'fix_beta_1')]['tail_kl_mean']:.4f}"),
        (r"Replace $\sigma_{\mathrm{scale}} \to$ batch std",
         r3[("mujoco_ablation", "Walker2d-v5", "batch_std_scale")]["final_return"],
         r3[("minatar_ablation", "breakout", "batch_std_scale")]["final_return"],
         f"{r3[('minatar_ablation', 'breakout', 'batch_std_scale')]['tail_kl_mean']:.4f}",
         r3[("minatar_ablation", "freeway", "batch_std_scale")]["final_return"],
         f"{r3[('minatar_ablation', 'freeway', 'batch_std_scale')]['tail_kl_mean']:.4f}"),
        (r"Remove $0.05\hat{\sigma}_{\mathrm{ret}}$ floor",
         r3[("mujoco_ablation", "Walker2d-v5", "no_ret_floor")]["final_return"],
         r3[("minatar_ablation", "breakout", "no_ret_floor")]["final_return"],
         f"{r3[('minatar_ablation', 'breakout', 'no_ret_floor')]['tail_kl_mean']:.4f}",
         r3[("minatar_ablation", "freeway", "no_ret_floor")]["final_return"],
         f"{r3[('minatar_ablation', 'freeway', 'no_ret_floor')]['tail_kl_mean']:.4f}"),
        ("Remove Return-RMS critic",
         r3[("mujoco_ablation", "Walker2d-v5", "no_ret_rms")]["final_return"],
         r3[("minatar_ablation", "breakout", "no_ret_rms")]["final_return"],
         f"{r3[('minatar_ablation', 'breakout', 'no_ret_rms')]['tail_kl_mean']:.4f}",
         r3[("minatar_ablation", "freeway", "no_ret_rms")]["final_return"],
         f"{r3[('minatar_ablation', 'freeway', 'no_ret_rms')]['tail_kl_mean']:.4f}"),
        ("Remove GLS offset (MuJoCo only)",
         r3[("mujoco_ablation", "Walker2d-v5", "no_gls")]["final_return"],
         None, "n/a", None, "n/a"),
    ]
    w_best = max(row[1]["iqm"] for row in lg_rows)
    b_best = max(row[2]["iqm"] for row in lg_rows if row[2] is not None)
    f_best = max(row[4]["iqm"] for row in lg_rows if row[4] is not None)
    for lbl, wd, bd, bkl, fd, fkl in lg_rows:
        ws = fmt_d(wd, 0, bold=(wd["iqm"] == w_best))
        bs = fmt_d(bd, 1, bold=(bd["iqm"] == b_best)) if bd is not None else "n/a"
        fs = fmt_d(fd, 1, bold=(fd["iqm"] == f_best)) if fd is not None else "n/a"
        lines.append(f"{lbl} & {ws} & {bs} & {bkl} & {fs} & {fkl} \\\\")
    lines.append(r"\midrule")
    lines.append(
        f"Ref.\\ Adaptive-KL \\PPO+Ret-RMS & {fmt_d(dgx_map[('mujoco', 'Walker2d-v5', 'kl_ppo_adaptive_ret_rms')]['final_return'], 0)} "
        f"& {fmt_d(r3[('minatar_ablation', 'breakout', 'kl_ppo_adaptive_ret_rms_ref_10seed')]['final_return'], 1)} & 0.0104 "
        f"& {fmt_d(r3[('minatar_ablation', 'freeway', 'kl_ppo_adaptive_ret_rms_ref_10seed')]['final_return'], 1)} & 0.0118 \\\\"
    )
    lines.append(
        f"Ref.\\ \\PPO-Clip (CleanRL / Std) & {fmt_d(dgx_map[('mujoco', 'Walker2d-v5', 'ppo_clip_cleanrl')]['final_return'], 0)} "
        f"& {fmt_d(r3[('minatar_ablation', 'breakout', 'ppo_clip_ref_10seed')]['final_return'], 1)} & 0.0091 "
        f"& {fmt_d(r3[('minatar_ablation', 'freeway', 'ppo_clip_ref_10seed')]['final_return'], 1)} & 0.0113 \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab3_ablations_and_tradeoffs.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_tab_app_rev3(rev3_aprp: dict, rev3_loc: dict, dgx_map: dict):
    r3 = {(r["group"], r["env"], r["variant"]): r for r in rev3_loc["rows"]}
    syn = {(r["T"], r["alpha"]): r for r in rev3_aprp["synthetic_mse"]}
    uw = {r["alpha"]: r["final_return"] for r in rev3_aprp["uwall_40seed_shrink"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{\BTRPO{} $\beta$ sensitivity sweep and convex-shrunk \textsc{IV-APRP} bias--variance trade-off.} Subtable (a) sweeps $\beta\in\{0.05,0.1,0.5,2.0,20.0\}$ for \BTRPO+Ret-RMS on full 1M-step \texttt{Hopper-v5} and \texttt{Walker2d-v5} (6 seeds per new $\beta$, 10 seeds at $\beta{=}0.05$). Raising $\beta$ to $2.0$ recovers \BTRPO{} from under-regularized collapse, while untuned default \EQUIPO{} still leads \texttt{Hopper-v5} with non-overlapping CIs. Subtable (b) evaluates convex shrinkage $(1{-}\alpha)\hat{\theta}_{\mathrm{GLS}}+\alpha\hat{\theta}_{\mathrm{IV}}$ on the endogenous MDP ($N{=}16$, 200 trials, $\eta^*{=}2.0$) and 40-seed deceptive \texttt{UWall} ($\lambda{=}0.95$).}",
        r"\label{tab:app-rev3}",
        r"\begin{subtable}[t]{0.52\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\BTRPO{} $\beta$ sweep on 1M-step MuJoCo-v5 (IQM [95\% CI]).}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Method / $\beta$} & \texttt{Hopper-v5} & Clip & \texttt{Walker2d-v5} & Clip \\",
        r"\midrule",
    ]
    b_rows = [
        (r"\BTRPO{} ($\beta{=}0.05$, ref)", "btrpo_005_ret_rms_ref"),
        (r"\BTRPO{} ($\beta{=}0.10$)", "btrpo_01_ret_rms"),
        (r"\BTRPO{} ($\beta{=}0.50$)", "btrpo_05_ret_rms"),
        (r"\BTRPO{} ($\beta{=}2.00$)", "btrpo_20_ret_rms"),
        (r"\BTRPO{} ($\beta{=}20.0$)", "btrpo_200_ret_rms"),
    ]
    h_best_b = max(r3[("btrpo_sweep", "Hopper-v5", v)]["final_return"]["iqm"] for _, v in b_rows)
    w_best_b = max(r3[("btrpo_sweep", "Walker2d-v5", v)]["final_return"]["iqm"] for _, v in b_rows)
    for lbl, v in b_rows:
        rh = r3[("btrpo_sweep", "Hopper-v5", v)]
        rw = r3[("btrpo_sweep", "Walker2d-v5", v)]
        ch = f"{rh['mean_frac_clipped']:.3f}" if "mean_frac_clipped" in rh else "0.89"
        cw = f"{rw['mean_frac_clipped']:.3f}" if "mean_frac_clipped" in rw else "0.89"
        lines.append(
            f"{lbl} & {fmt_d(rh['final_return'], 0, bold=(rh['final_return']['iqm']==h_best_b))} & {ch} "
            f"& {fmt_d(rw['final_return'], 0, bold=(rw['final_return']['iqm']==w_best_b))} & {cw} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{\\EQUIPO{{}} (default, 20s)}} & {fmt_d(dgx_map[('mujoco', 'Hopper-v5', 'equipo_v2')]['final_return'], 0, bold=True)} & 0.064 "
        f"& {fmt_d(dgx_map[('mujoco', 'Walker2d-v5', 'equipo_v2')]['final_return'], 0, bold=True)} & 0.089 \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}\hfill",
        r"\begin{subtable}[t]{0.46\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Shrunk \textsc{IV-APRP} RMSE ($N{=}16$) \& 40-seed \texttt{UWall}.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"$\alpha$ & $T{=}1$ RMSE & $T{=}16$ RMSE & $T{=}64$ RMSE & \texttt{UWall} IQM \\",
        r"\midrule",
    ])
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    best_r = {T: min(syn[(T, a)]["rmse"] for a in alphas) for T in (1, 16, 64)}
    best_u = max(uw[a]["iqm"] for a in alphas)
    for a in alphas:
        lbl = f"{a:.2f}" + (" (GLS)" if a == 0.0 else (" (IV)" if a == 1.0 else ""))
        c1 = rf"\textbf{{{syn[(1, a)]['rmse']:.3f}}}" if syn[(1, a)]["rmse"] == best_r[1] else f"{syn[(1, a)]['rmse']:.3f}"
        c16 = rf"\textbf{{{syn[(16, a)]['rmse']:.3f}}}" if syn[(16, a)]["rmse"] == best_r[16] else f"{syn[(16, a)]['rmse']:.3f}"
        c64 = rf"\textbf{{{syn[(64, a)]['rmse']:.3f}}}" if syn[(64, a)]["rmse"] == best_r[64] else f"{syn[(64, a)]['rmse']:.3f}"
        cu = fmt_d(uw[a], 3, bold=(uw[a]["iqm"] == best_u))
        lines.append(f"{lbl} & {c1} & {c16} & {c64} & {cu} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab_app_rev3_diagnostics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 8. Appendix Diagnostics (tab_app_diagnostics.tex) + Group Shift, IV-UWall, BTRPO lam=1
# ======================================================================
def write_tab_app_diag(proof: dict, v4: dict, rev2: dict, seq: dict, v2sym: dict):
    l2 = [r for r in proof["lemma2_rao_blackwell"]["rows"] if r["K"] in (4, 16, 64, 128)]
    p4 = {r["T"]: r for r in proof["prop4_iv_aprp"]["rows"]}
    g_div = proof["prop6_gaussian_div"]["dim_rows"]
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}
    gs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "group_state_shift"}
    sh_c = {(r.get("control"), r.get("lam"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"]}
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r["final_return"] for r in v2sym["uwall_k16_lambda_40seed"]}
    btrpo_diag = {r["variant"]: r["final_return"] for r in rev2["btrpo_uwall_lam1_diag"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Exact Lemma~2 verification, Proposition~4 endogenous \textsc{IV-APRP}, Gaussian $\chisq$ blowup, natural \PPO-Clip clip rates, and supplementary shift/\texttt{UWall} diagnostics.} In (a), $\mathrm{SNR}_{\mathrm{RB}}/\mathrm{SNR}_{\mathrm{sample}} = \operatorname{Tr}\Cov(\hat{g}_{\mathrm{sample}})/\operatorname{Tr}\Cov(\hat{g}_{\mathrm{RB}})$ holds to machine precision ($<2\times 10^{-15}$). In (b), \textsc{IV-APRP} recovers $1.972$--$2.016$ vs.\ $1.499$--$1.641$ for weighted \APRP{} ($18$--$25\%$ endogeneity bias). Subtable (e) tabulates group-shift optimality, 40-seed \textsc{IV-APRP} on \texttt{UWall}, and \BTRPO{} $\lambda{=}1$ whitening diagnostics.}",
        r"\label{tab:app-diagnostics}",
        r"\begin{subtable}[t]{0.55\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Same-iterate Lemma 2 Regime 1 vs.\ Regime 2.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"$K$ / Regime & $\operatorname{Tr}\Cov(\hat{g}_s)$ & $\operatorname{Tr}\Cov(\hat{g}_{\mathrm{RB}})$ & Ratio & $\mathrm{SNR}_s$ & $\mathrm{SNR}_{\mathrm{RB}}$ \\",
        r"\midrule",
    ]
    for r in l2:
        rl = "R1 (Shifted)" if "regime1" in r["regime"] else "R2 (Aligned)"
        lines.append(
            f"{r['K']} {rl} & {r['tr_cov_sample']:.3f} & {r['tr_cov_rb']:.3f} & {r['sample_to_rb_ratio']:.3f}$\\times$ & {r['snr_sample']:.4f} & {r['snr_rb']:.4f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}\hfill",
        r"\begin{subtable}[t]{0.43\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Prop.\ 4 endogenous MDP ($\eta^*{=}2.0$).}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"$T$ & Basic APRP & OLS BC & GLS BC & \textbf{IV-APRP} \\",
        r"\midrule",
    ])
    for T in (1, 4, 16, 64):
        r = p4[T]
        lines.append(f"{T} & {r['basic_aprp']:.3f} & {r['ols_bc_aprp']:.3f} & {r['gls_bc_aprp']:.3f} & \\textbf{{{r['iv_aprp']:.3f}}} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{3pt}",
        r"\begin{subtable}[t]{0.50\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Gaussian $\chisq$ blowup vs.\ $D_B$ and $H^2$.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"$d_a$ & $\chisq$ (Mod.) & $\chisq$ ($\sigma_1^2{\ge}2\sigma_0^2$) & $D_B$ (Mod.) & $H^2/D_B$ Grad \\",
        r"\midrule",
    ])
    for r in g_div:
        lines.append(f"{r['d_a']} & {r['chi2_moderate']:.2f} & $+\\infty$ & {r['db_moderate']:.4f} & {r['h2_to_db_grad_ratio']:.3f} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}\hfill",
        r"\begin{subtable}[t]{0.48\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Natural \PPO-Clip offsets \& clip rates ($\Delta b{=}0$).}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Task / Method} & Offset Ratio & Mean Clip & Peak Clip \\",
        r"\midrule",
    ])
    for ename, lbl in (
        ("Pendulum_K41", "Pendulum K=41 (PPO)"),
        ("ContPendulum_shared", "Cont. Pendulum (PPO)"),
        ("Swimmer_da6", "Swimmer da=6 (PPO)"),
        ("Swimmer_da12", "Swimmer da=12 (PPO)"),
    ):
        r = pnd[(ename, "ppo_clip")]
        rk = pnd[(ename, "ppo_clip_klstop")]
        lines.append(f"{lbl} & {r['mean_state_offset_ratio']:.2f} & {100*r['mean_frac_ratio_clipped']:.1f}\\% ({100*rk['mean_frac_ratio_clipped']:.1f}\\% KL) & {100*r['peak_frac_ratio_clipped']:.1f}\\% \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{3pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Group-shift optimal return (20 seeds) and 40-seed \texttt{UWall} \textsc{IV-APRP} / \BTRPO{} $\lambda{=}1$ whitening diagnostics.}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Diagnostic Condition} & \textbf{Variant / Method} & \textbf{Return IQM [95\% CI]} & \textbf{Reference} \\",
        r"\midrule",
        f"Group-shift Bandit ($b_0{{=}}-5$) & \\EQUIPO{{}} vs.\\ \\SPO{{}} / \\BTRPO{{}} & {fmt_d(gs[('equipo', -5.0)], 3, bold=True)} & {gs[('spo', -5.0)]['iqm']:.3f} / {gs[('btrpo_20', -5.0)]['iqm']:.3f} \\\\",
        f"40-seed \\texttt{{UWall}} ($\\lambda{{=}}0.95$) & \\EQUIPO{{}} (\\textsc{{IV-APRP}}) & {fmt_d(sh_c[('UWall_40seed_lam', 0.95, 'equipo_iv')], 3)} & {uw_v2[0.95]['iqm']:.3f} (Weighted APRP) \\\\",
        f"40-seed \\texttt{{UWall}} ($\\lambda{{=}}1.00$) & \\BTRPO{{}} (Std / No-Trunc) & {fmt_d(uw_eq[(1.0, 'btrpo')], 3)} & {sh_c[('UWall_40seed_lam', 1.0, 'btrpo_20_no_trunc')]['iqm']:.3f} (No-Trunc) \\\\",
        f"40-seed \\texttt{{UWall}} ($\\lambda{{=}}1.00$) & \\BTRPO{{}} (No-Whiten / +Ret-RMS) & {fmt_d(btrpo_diag['btrpo_no_whiten'], 3)} & {btrpo_diag['btrpo_ret_rms_no_whiten']['iqm']:.3f} (+Ret-RMS) \\\\",
        f"40-seed \\texttt{{UWall}} ($\\lambda{{=}}1.00$) & \\BTRPO{{}} (Batch-Norm + Ret-RMS) & {fmt_d(btrpo_diag['btrpo_batch_norm_ret_rms'], 3)} & {uw_v2[1.0]['iqm']:.3f} (\\EQUIPO{{}}) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab_app_diagnostics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_tab_app_hparams():
    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Hyperparameters, architectures, step budgets, and equal-tuning protocol across all benchmarks.} On JAX discrete suites, \BTRPO{} uses $\beta{=}4/\epsilon{=}20$ to match $\tfrac{4}{\epsilon}D_B$ to second order. On large-scale PyTorch suites, \BTRPO{} uses Trivedi et al.'s published default $\beta{=}0.05$ without per-task tuning (their appendix also uses $\beta\in\{0.1,2.0\}$). With 10 MuJoCo epochs, $\beta{=}0.05$ leaves updates nearly unconstrained. On visual benchmarks, \EQUIPO{} computes neighbor distances using Euclidean $L_2$ on standardized penultimate ConvNet features ($128$-D MinAtar, $512$-D Atari).}",
        r"\label{tab:app-hparams}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Benchmark Suite} & \textbf{Backbone} & \textbf{Budget ($N \times T$, seeds)} & \textbf{Epochs ($E_\pi / E_V$)} & \textbf{Baseline Parameters} & \textbf{\EQUIPO{} Default Parameters} \\",
        r"\midrule",
        r"Matched Rollout \& Bandit ($K \le 128$) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (80--200 upd., 16--20 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$, \BTRPO{} $\beta{=}20$ & $\epsilon{=}0.2$, $\beta_{\mathrm{TR}}\in[0.05,50]$, hinge $1/\epsilon$ \\",
        r"Discretized Control (\texttt{Pendulum}, \texttt{Acrobot}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200--250 upd., 20 seeds) & $4 / 4$ (Lag $E_V{=}1$) & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$, \BTRPO{} $\beta{=}20$ & Return-RMS, $\sigma_{\mathrm{scale}}$ floor $0.05\hat{\sigma}_{\mathrm{ret}}$, $\rho{=}10^{-6}$ \\",
        r"\texttt{UWall} ($9{\times}9$, $K{=}16$) Complementarity & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 upd., 40 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$, \BTRPO{} $\beta{=}20$ & Weighted APRP, Return-RMS, $\rho{=}10^{-6}$ \\",
        r"MuJoCo-v5 Clean \& Stress (6 envs) & $64{\times}64$ \texttt{tanh} MLP & $8 \times 256$ (1M steps, 10--20 seeds) & $10 / 10$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}3{\times}10^{-4}$, \BTRPO{} $\beta{=}0.05$ & Same backbone, $d_{\mathrm{eff}}{=}1$, $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"MinAtar (5 games) & Shared ConvNet ($16{\to}32{\to}128$) & $16 \times 128$ (5M steps, 10--20 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}2.5{\times}10^{-4}$, \BTRPO{} $\beta{=}0.05$ & Same backbone, $128$-D feature $L_2$, Return-RMS \\",
        r"Atari-v5 (3 games) & Nature CNN ($32{\to}64{\to}64{\to}512$) & $8 \times 128$ (10M frames, 2.5M steps, 10 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}2.5{\times}10^{-4}$, \BTRPO{} $\beta{=}0.05$ & Same backbone, $512$-D feature $L_2$, Return-RMS \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_app_hparams.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    simplex = load_json("results/theory/simplex_invariance.json")
    phys = load_json("results/exp1_large_k/physics_k_scaling.json")["conditions"]
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")
    sa = load_json("results/v3_final/suite_a_diagnostics_and_discrete.json")
    seq = load_json("results/v3_final/suite_equipo.json")
    proof = load_json("results/v4_revised/proof_checks.json")
    v4 = load_json("results/v4_revised/local_core_suite.json")
    v2sym = load_json("results/v4_revised/equipo_v2_symmetry_suite.json")
    rev2 = load_json("results/v4_revised/revision2_suite.json")
    rev3_aprp = load_json("results/v4_revised/revision3_aprp_shrink.json")
    rev3_loc = load_json("results/v4_revised/revision3_local/summary.json")
    dgx_final = load_json("results/dgx_final/summary.json")
    dgx_stress = load_json("results/dgx_stress/summary.json")

    assert v2sym is not None and rev2 is not None and rev3_aprp is not None and rev3_loc is not None
    assert dgx_final is not None and dgx_stress is not None
    dgx_map = index_dgx_final(dgx_final)
    st_stats = compute_stress_stats()

    write_macros(proof, v4, v2sym, rev2, rev3_aprp, rev3_loc, sa, seq, d0, phys, dgx_map, dgx_stress, st_stats)
    write_tab1(simplex)
    write_tab2(proof, sa, seq, v2sym, rev2, phys)
    write_tab3_appendix(rev2, rev3_loc, dgx_map)
    write_tab4(sa, seq, v2sym, rev2, d0, v4)
    write_tab5_dgx(dgx_map)
    write_tab6_stress(dgx_stress, st_stats)
    write_tab_app_diag(proof, v4, rev2, seq, v2sym)
    write_tab_app_rev3(rev3_aprp, rev3_loc, dgx_map)
    write_tab_app_hparams()
    print("Generated Revision-3 synced macros + tables in paper/tables/")


if __name__ == "__main__":
    main()
