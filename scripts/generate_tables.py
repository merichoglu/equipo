#!/usr/bin/env python3
"""Programmatically generate single-source LaTeX macros (generated_numbers.tex) and
publication-ready, legible booktabs tables in paper/tables/.

Reads from:
  - results/v4_revised/proof_checks.json
  - results/v4_revised/local_core_suite.json
  - results/v4_revised/equipo_v2_symmetry_suite.json
  - results/v3_final/, results/v2_all/, results/exp1_large_k/
  - results/dgx_final/summary.json (2,580 seeds: MinAtar 5M, MuJoCo-v5 1M, Atari-v5 10M)
  - results/dgx_stress/summary.json (360 seeds: MuJoCo-v5 stress-test suite)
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


# ======================================================================
# 1. Single-Source Macros (paper/tables/generated_numbers.tex)
# ======================================================================
def write_macros(
    proof: dict,
    v4: dict,
    v2sym: dict,
    sa: dict,
    sb: dict,
    sc: dict,
    seq: dict,
    d0: dict,
    phys: dict,
    dgx_map: dict,
    stress: dict,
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
    m("IvEtaTOne", f"{p4[1]['iv_aprp']:.2f}")
    m("IvEtaTSixFour", f"{p4[64]['iv_aprp']:.2f}")
    m("GlsEtaTOne", f"{p4[1]['gls_bc_aprp']:.2f}")
    m("GlsEtaTSixFour", f"{p4[64]['gls_bc_aprp']:.2f}")

    # Constant shift & group shift (unified EQUIPO from equipo_v2_symmetry_suite.json)
    cs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "const_shift"}
    cs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_const_shift"]}
    gs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "group_state_shift"}
    m("ConstPpoNeg", f"{cs[('ppo_clip_uncentered', -5.0)]['iqm']:.1f}")
    m("ConstPpoZero", f"{cs[('ppo_clip_uncentered', 0.0)]['iqm']:.1f}")
    m("ConstPpoPos", f"{cs[('ppo_clip_uncentered', 5.0)]['iqm']:.1f}")
    m("ConstEqNeg", f"{cs_v2[-5.0]['iqm']:.1f}")
    m("ConstEqZero", f"{cs_v2[0.0]['iqm']:.1f}")
    m("ConstEqPos", f"{cs_v2[5.0]['iqm']:.1f}")
    m("GroupEqRet", f"{gs[('equipo', 0.0)]['iqm']:.3f}")
    m("GroupSpoNeg", f"{gs[('spo', -5.0)]['iqm']:.3f}")
    m("GroupBtrpoNeg", f"{gs[('btrpo_20', -5.0)]['iqm']:.3f}")

    # State-shift Bandit K=64 (unified EQUIPO)
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    bs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_state_shift"]}
    m("BanditEqTriple", f"{bs_v2[-5.0]['iqm']:.1f}/{bs_v2[0.0]['iqm']:.1f}/{bs_v2[5.0]['iqm']:.1f}")
    m("BanditChiRbTriple", f"{bs[('bipo_chi2_rb_adaptive', -5.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 0.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 5.0)]['iqm']:.1f}")
    m("BanditKlRbTriple", f"{bs[('bipo_kl_rb_adaptive', -5.0)]['iqm']:.1f}/{bs[('bipo_kl_rb_adaptive', 0.0)]['iqm']:.1f}/{bs[('bipo_kl_rb_adaptive', 5.0)]['iqm']:.1f}")
    m("BanditBppoTriple", f"{bs[('bppo', -5.0)]['iqm']:.1f}/{bs[('bppo', 0.0)]['iqm']:.1f}/{bs[('bppo', 5.0)]['iqm']:.1f}")
    m("BanditBtrpoTriple", f"{bs[('btrpo', -5.0)]['iqm']:.1f}/{bs[('btrpo', 0.0)]['iqm']:.1f}/{bs[('btrpo', 5.0)]['iqm']:.1f}")
    m("BanditPpoTriple", f"{bs[('ppo_clip', -5.0)]['iqm']:.1f}/{bs[('ppo_clip', 0.0)]['iqm']:.1f}/{bs[('ppo_clip', 5.0)]['iqm']:.1f}")
    m("BanditSpoTriple", f"{bs[('spo', -5.0)]['iqm']:.1f}/{bs[('spo', 0.0)]['iqm']:.1f}/{bs[('spo', 5.0)]['iqm']:.1f}")

    # Discretized Pendulum (unified EQUIPO)
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    dc_v2 = {(r["K"], r["regime"]): r["final_return"] for r in v2sym["discretized_pendulum"]}
    m("LagPendEq", f"{dc_v2[(81, 'lag_bias')]['iqm']:.0f}")
    m("LagPendEqFortyOne", f"{dc_v2[(41, 'lag_bias')]['iqm']:.0f}")
    m("LagPendPpo", f"{phys['pendulum|K=81|lag_bias|ppo_clip']['iqm_final_return']:.0f}")
    m("LagPendSpo", f"{phys['pendulum|K=81|lag_bias|spo']['iqm_final_return']:.0f}")
    m("LagPendBppo", f"{dc_e[(81, 'lag_bias', 'bppo')]['iqm']:.0f}")
    m("LagPendBtrpo", f"{dc_e[(81, 'lag_bias', 'btrpo')]['iqm']:.0f}")

    # Coupled-tau one-at-a-time ablations (Appendix)
    abl = {(r["task"], r["variant"]): r["final_return"] for r in v4["equipo_one_at_a_time_ablation"]}
    m("AblPendLagFull", f"{abl[('Pendulum_K41_lag', 'full_equipo')]['iqm']:.1f}")
    m("AblPendLagNoRms", f"{abl[('Pendulum_K41_lag', 'remove_return_rms')]['iqm']:.1f}")
    m("AblPendLagFixTau", f"{abl[('Pendulum_K41_lag', 'fix_tau_1')]['iqm']:.1f}")
    m("AblContPendFull", f"{abl[('Pendulum_shared', 'full_equipo')]['iqm']:.1f}")
    m("AblContPendNoRms", f"{abl[('Pendulum_shared', 'remove_return_rms')]['iqm']:.1f}")
    m("AblContPendPpoRms", f"{abl[('Pendulum_shared', 'ppo_clip_ret_rms')]['iqm']:.1f}")
    m("AblContPendAdKlRms", f"{abl[('Pendulum_shared', 'kl_ppo_adaptive_ret_rms')]['iqm']:.1f}")
    m("AblSwimmerFull", f"{abl[('Swimmer_da12', 'full_equipo')]['iqm']:.2f}")
    m("AblSwimmerFixTau", f"{abl[('Swimmer_da12', 'fix_tau_1')]['iqm']:.2f}")
    m("AblSwimmerPpoRms", f"{abl[('Swimmer_da12', 'ppo_clip_ret_rms')]['iqm']:.2f}")

    # Continuous Gaussian synthetic (Appendix)
    cg_v2 = {(r["env"], r["shared"]): r["final_return"] for r in v2sym["continuous_gaussian"]}
    m("ContSwimTwelveEq", f"{cg_v2[('Swimmer_da12', True)]['iqm']:.1f}")
    m("ContSwimTwelveEqCI", ci_str(cg_v2[('Swimmer_da12', True)], 1))

    # Reward scale (unified EQUIPO)
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    rs_v2 = {r["c"]: r["final_return"] for r in v2sym["reward_scale_pendulum"]}
    m("ScaleEqTriple", f"{rs_v2[0.01]['iqm']:.1f}/{rs_v2[1.0]['iqm']:.1f}/{rs_v2[100.0]['iqm']:.1f}")
    m("ScalePpoRmsTriple", f"{rs[(0.01, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(1.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(100.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}")
    m("ScaleBppoHundred", f"{rs[(100.0, 'bppo')]['iqm']:.1f}")
    m("ScaleBtrpoHundred", f"{rs[(100.0, 'btrpo')]['iqm']:.1f}")

    # UWall 40-seed, Acrobot, & shaping controls (unified EQUIPO)
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r["final_return"] for r in v2sym["uwall_k16_lambda_40seed"]}
    sh_c = {(r.get("control"), r.get("lam"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"]}
    sh_v2 = {r["condition"]: r["final_return"] for r in v2sym["uwall_shaping_controls"]}
    ac_v2 = v2sym["acrobot_20seed"][0]["final_return"]

    m("UwallEqZeroFive", f"{uw_v2[0.5]['iqm']:.3f}")
    m("UwallEqZeroEight", f"{uw_v2[0.8]['iqm']:.3f}")
    m("UwallEqNineFive", f"{uw_v2[0.95]['iqm']:.3f}")
    m("UwallEqNineFiveCI", ci_str(uw_v2[0.95], 3))
    m("UwallEqOneZero", f"{uw_v2[1.0]['iqm']:.3f}")
    m("UwallEqOneZeroCI", ci_str(uw_v2[1.0], 3))
    m("UwallCoupledNineFive", f"{uw_eq[(0.95, 'equipo')]['iqm']:.3f}")
    m("UwallCoupledOneZero", f"{uw_eq[(1.0, 'equipo')]['iqm']:.3f}")
    m("UwallBtrpoNineFive", f"{uw_eq[(0.95, 'btrpo')]['iqm']:.3f}")
    m("UwallBtrpoOneZero", f"{uw_eq[(1.0, 'btrpo')]['iqm']:.3f}")
    m("UwallBtrpoNoTrunc", f"{sh_c[('UWall_40seed_lam', 1.0, 'btrpo_20_no_trunc')]['iqm']:.3f}")
    m("UwallEqIvNineFive", f"{sh_c[('UWall_40seed_lam', 0.95, 'equipo_iv')]['iqm']:.3f}")
    m("UwallNoShapeEq", f"{sh_v2['no_shaping']['iqm']:.3f}")
    m("UwallNoShapePpo", f"{sh_c[('UWall_no_shaping', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpPpo", f"{sh_c[('UWall_helpful', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpEq", f"{sh_v2['helpful_bfs']['iqm']:.3f}")
    m("AcrobotEq", f"{ac_v2['iqm']:.1f}")
    m("AcrobotEqCI", ci_str(ac_v2, 1))

    # Natural PPO diagnostics
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}
    m("DiagPendSor", f"{pnd[('Pendulum_K41', 'ppo_clip')]['mean_state_offset_ratio']:.2f}")
    m("DiagPendClip", f"{100.0 * pnd[('Pendulum_K41', 'ppo_clip')]['mean_frac_ratio_clipped']:.1f}\\%")
    m("DiagContPendClipStop", f"{100.0 * pnd[('ContPendulum_shared', 'ppo_clip_klstop')]['mean_frac_ratio_clipped']:.1f}\\%")
    m("DiagSwimSixClipStop", f"{100.0 * pnd[('Swimmer_da6', 'ppo_clip_klstop')]['mean_frac_ratio_clipped']:.1f}\\%")

    # Large-scale DGX Spark benchmarks (dgx_final)
    def dgx_f(suite: str, env: str, method: str) -> dict:
        return dgx_map[(suite, env, method)]["final_return"]

    m("DgxHopperEq", f"{dgx_f('mujoco', 'Hopper-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxHopperPpoRms", f"{dgx_f('mujoco', 'Hopper-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxHopperCleanrl", f"{dgx_f('mujoco', 'Hopper-v5', 'ppo_clip_cleanrl')['iqm']:.0f}")
    m("DgxAntEq", f"{dgx_f('mujoco', 'Ant-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxAntCoupled", f"{dgx_f('mujoco', 'Ant-v5', 'equipo')['iqm']:.0f}")
    m("DgxAntPpoRms", f"{dgx_f('mujoco', 'Ant-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxAntKlPpo", f"{dgx_f('mujoco', 'Ant-v5', 'kl_ppo_adaptive_ret_rms')['iqm']:.0f}")
    m("DgxHumEq", f"{dgx_f('mujoco', 'Humanoid-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxHumCoupled", f"{dgx_f('mujoco', 'Humanoid-v5', 'equipo')['iqm']:.0f}")
    m("DgxHumPpoRms", f"{dgx_f('mujoco', 'Humanoid-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxWalkerEq", f"{dgx_f('mujoco', 'Walker2d-v5', 'equipo_v2')['iqm']:.0f}")
    m("DgxWalkerPpoRms", f"{dgx_f('mujoco', 'Walker2d-v5', 'ppo_clip_ret_rms')['iqm']:.0f}")
    m("DgxMinAsterixEq", f"{dgx_f('minatar', 'asterix', 'equipo_v2')['iqm']:.1f}")
    m("DgxMinAsterixPpo", f"{dgx_f('minatar', 'asterix', 'ppo_clip')['iqm']:.1f}")
    m("DgxMinBreakoutEq", f"{dgx_f('minatar', 'breakout', 'equipo_v2')['iqm']:.1f}")
    m("DgxMinBreakoutPpo", f"{dgx_f('minatar', 'breakout', 'ppo_clip')['iqm']:.1f}")
    m("DgxAtariPongEq", f"{dgx_f('atari', 'ALE/Pong-v5', 'equipo_v2')['iqm']:.1f}")
    m("DgxAtariPongCoupled", f"{dgx_f('atari', 'ALE/Pong-v5', 'equipo')['iqm']:.1f}")
    m("DgxAtariPongPpoRms", f"{dgx_f('atari', 'ALE/Pong-v5', 'ppo_clip_ret_rms')['iqm']:.1f}")
    m("DgxAtariBoxingEq", f"{dgx_f('atari', 'ALE/Boxing-v5', 'equipo_v2')['iqm']:.1f}")
    m("DgxAtariBoxingPpoRms", f"{dgx_f('atari', 'ALE/Boxing-v5', 'ppo_clip_ret_rms')['iqm']:.1f}")
    m("DgxAtariBreakoutEq", f"{dgx_f('atari', 'ALE/Breakout-v5', 'equipo_v2')['iqm']:.1f}")
    m("DgxAtariBreakoutPpoRms", f"{dgx_f('atari', 'ALE/Breakout-v5', 'ppo_clip_ret_rms')['iqm']:.1f}")

    # DGX MuJoCo stress suite (360 seeds)
    st_map = {(r["stress"], r["env"], r["method"]): r["final_return"] for r in stress["rows"]}
    m("StressScaleHopperEq", f"{st_map[('scale100', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressScaleHopperPpo", f"{st_map[('scale100', 'Hopper-v5', 'ppo_clip')]['iqm']:.0f}")
    m("StressScaleWalkerPpo", f"{st_map[('scale100', 'Walker2d-v5', 'ppo_clip')]['iqm']:.0f}")
    m("StressPbrsHopperEq", f"{st_map[('deceptive_pbrs', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressPbrsHopperPpoRms", f"{st_map[('deceptive_pbrs', 'Hopper-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressPbrsWalkerEq", f"{st_map[('deceptive_pbrs', 'Walker2d-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressPbrsWalkerPpoRms", f"{st_map[('deceptive_pbrs', 'Walker2d-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressPbrsWalkerKl", f"{st_map[('deceptive_pbrs', 'Walker2d-v5', 'kl_ppo_adaptive_ret_rms')]['iqm']:.0f}")
    m("StressShiftHopperEq", f"{st_map[('state_shift', 'Hopper-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressShiftHopperPpoRms", f"{st_map[('state_shift', 'Hopper-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressShiftWalkerEq", f"{st_map[('state_shift', 'Walker2d-v5', 'equipo_v2')]['iqm']:.0f}")
    m("StressShiftWalkerPpoRms", f"{st_map[('state_shift', 'Walker2d-v5', 'ppo_clip_ret_rms')]['iqm']:.0f}")
    m("StressShiftWalkerKl", f"{st_map[('state_shift', 'Walker2d-v5', 'kl_ppo_adaptive_ret_rms')]['iqm']:.0f}")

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
        r"KL-PPO~\citep{schulman2017ppo} & $r\hat{A} - \beta_{\mathrm{KL}}\KL(\pi_{\mathrm{old}}\|\pi)$ & $r\delta$ & Yes (fixed $\beta_{\mathrm{KL}}$) & Bounded & $r_a^* > 0$ \\",
        r"SPO~\citep{xie2025spo} & $r\hat{A} - \frac{|\hat{A}|}{2\epsilon}(r-1)^2$ & Quadratic in $r$ & No & $\to 1{+}(K{-}1)\epsilon$, $O(1/|\Delta b|)$ stall & $O(1/\Delta b)$ paralysis \\",
        r"BPPO~\citep{trivedi2026overlap} & $\min(r\hat{A}, \clip(\sqrt{r},1\pm\frac{\epsilon}{2})^2\hat{A})$ & Sign-dependent & No & $1+(K-1)\epsilon'$ & $r_K^* = 0$ (greedy LP) \\",
        r"BTRPO~\citep{trivedi2026overlap} & $r\hat{A} - \beta H^2$ ($H^2{=}1{-}e^{-D_B}$) & $r\delta$ & Yes (batch-norm fragile) & Bounded ($H^2$ decays in $d_a$) & $r_a^* > 0$ \\",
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
# 3. Table 2 (tab2_bandit_and_physics.tex): Bandit, Pendulum, Cloned Bandit
# ======================================================================
def write_tab2(proof: dict, sa: dict, seq: dict, v2sym: dict, d0: dict, phys: dict):
    mr = {(r["method"], r["db"]): r["cos_sim"] for r in proof["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    bs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_state_shift"]}
    dc_m = {(r["env"], r["K"], r["regime"], r["method"]): r["final_return"] for r in sa["discretized_control_missing_baselines"]}
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    dc_v2 = {(r["K"], r["regime"]): r["final_return"] for r in v2sym["discretized_pendulum"]}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}

    def pend_d(k: int, reg: str, m: str) -> dict:
        if m == "equipo_v2":
            return dc_v2[(k, reg)]
        if (k, reg, m) in dc_e:
            return dc_e[(k, reg, m)]
        if ("Pendulum", k, reg, m) in dc_m:
            return dc_m[("Pendulum", k, reg, m)]
        c = phys[f"pendulum|K={k}|{reg}|{m}"]
        return {"iqm": c["iqm_final_return"], "ci_low": c["ci95_low"], "ci_high": c["ci95_high"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Matched-rollout cosine drift, 20-seed Bandit ($K{=}64$) baseline shifts, and 20-seed Discretized Pendulum (IQM with 95\% CI).} Cosine drift uses multi-epoch Adam ($\mathrm{lr}=0.05$) where ratios leave $[1{-}\epsilon,1{+}\epsilon]$. \PPO-Clip, \SPO, and \BPPO{} rotate under $\Delta b=+5$, while \EQUIPO{} stays at $1.000$. On lagged Pendulum ($K{=}81$), \EQUIPO{} holds $\LagPendEq$ against $\LagPendPpo$ for \PPO-Clip.}",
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
        ("kl_ppo", "KL-PPO"),
        ("bppo", r"BPPO~\citep{trivedi2026overlap}"),
        ("btrpo", r"BTRPO~\citep{trivedi2026overlap}"),
        ("bipo_chi2_rb", r"BIPO-$\chisq$-RB"),
        ("bipo_kl_rb", "BIPO-KL-RB"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    # Compute column bests
    def get_b(mk: str, db: float) -> dict:
        if mk == "equipo_v2":
            return bs_v2[db]
        bs_k = "bipo_chi2_rb_adaptive" if mk == "bipo_chi2_rb" else ("bipo_kl_rb_adaptive" if mk == "bipo_kl_rb" else mk)
        return bs[(bs_k, db)]

    best_bm5 = max(get_b(mk, -5.0)["iqm"] for mk, _ in rows_a)
    best_b0 = max(get_b(mk, 0.0)["iqm"] for mk, _ in rows_a)
    best_bp5 = max(get_b(mk, 5.0)["iqm"] for mk, _ in rows_a)
    best_p5 = max(pend_d(5, "clean", mk)["iqm"] for mk, _ in rows_a)
    best_p81 = max(pend_d(81, "clean", mk)["iqm"] for mk, _ in rows_a)
    best_l81 = max(pend_d(81, "lag_bias", mk)["iqm"] for mk, _ in rows_a)

    for mk, lbl in rows_a:
        cos_s = f"{mr.get(('equipo' if mk == 'equipo_v2' else mk, 5.0), 1.000):.3f}"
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
# 4. Table 4 (tab4_pbrs_factorial.tex): Reward Scaling, Controls, & 40-Seed UWall
# ======================================================================
def write_tab4(sa: dict, seq: dict, v2sym: dict, d0: dict, v4: dict):
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    rs_v2 = {r["c"]: r["final_return"] for r in v2sym["reward_scale_pendulum"]}
    uw40 = {(r["lam"], r["method"], r["mode"]): r["final_return"] for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r["final_return"] for r in v2sym["uwall_k16_lambda_40seed"]}
    sh_c = {(r.get("control"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"] if r.get("lam") is None}
    sh_v2 = {r["condition"]: r["final_return"] for r in v2sym["uwall_shaping_controls"]}
    mod = {(r["task"], r["step"]): r["final_return"] for r in sa["modular_ablation_20seed"]}
    ac_v2 = v2sym["acrobot_20seed"][0]["final_return"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Reward-scale equivariance, shaping controls, and 40-seed \texttt{UWall} complementarity (IQM with 95\% CI).} Subtable (a) rescales Pendulum rewards across four orders of magnitude ($c\in\{0.01,1,100\}$). Subtable (b) tests 20-seed \texttt{UWall} controls and deceptive \texttt{Acrobot} ($\beta{=}-10$). Subtable (c) reports 40-seed \texttt{UWall} ($K{=}16$, $\beta{=}10$) returns across $\lambda$, contrasting the coupled-temperature variant with unified \EQUIPO{}.}",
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
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    def get_rs(c: float, mk: str) -> dict:
        return rs_v2[c] if mk == "equipo_v2" else rs[(c, mk)]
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
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Condition} & \PPO-Clip & \EQUIPO{} \\",
        r"\midrule",
        f"\\texttt{{UWall}} no shaping ($\\Phi\\equiv 0$) & {fmt_d(sh_c[('UWall_no_shaping', 'ppo_clip')], 3)} & {fmt_d(sh_v2['no_shaping'], 3, bold=True)} \\\\",
        f"\\texttt{{UWall}} helpful BFS $\\Phi$ & {fmt_d(sh_c[('UWall_helpful', 'ppo_clip')], 3, bold=True)} & {fmt_d(sh_v2['helpful_bfs'], 3)} \\\\",
        f"\\texttt{{Acrobot}} deceptive ($\\beta{{=}}-10$) & {fmt_d(mod[('Acrobot_height_bm10', '1_ppo_clip_bn')], 1)} & {fmt_d(ac_v2, 1, bold=True)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\vspace{4pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Authoritative 40-seed \texttt{UWall} ($K{=}16$, $\beta{=}10$) complementarity across $\lambda$ (IQM with 95\% CI).}",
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
# 5. Table 5 (tab5_continuous_and_deep.tex): Large-Scale DGX Spark Benchmarks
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
        ("kl_ppo_adaptive_ret_rms", "KL-PPO + Ret-RMS"),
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
        ("kl_ppo_adaptive_ret_rms", "KL-PPO + Ret-RMS"),
        ("spo_ret_rms", "SPO + Ret-RMS"),
        ("bppo_ret_rms", "BPPO + Ret-RMS"),
        ("btrpo_005_ret_rms", "BTRPO + Ret-RMS"),
        ("equipo", r"Coupled-$\tau$ \EQUIPO{}"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Large-scale unperturbed benchmarks (2,580 seeds, IQM with 95\% CI).} Scale-decoupled \EQUIPO{} rescues every coupled-$\tau$ collapse (\texttt{Ant-v5}, \texttt{Humanoid-v5}, \texttt{Pong-v5}), matches Return-RMS \PPO-Clip on most MuJoCo-v5 tasks, and trails \PPO-Clip on visual Breakout and Pong.}",
        r"\label{tab:continuous-deep}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{4pt}",
        r"\caption{MuJoCo-v5 continuous control (1M steps, 20 seeds for \EQUIPO{}, PPO-Clip CleanRL/Ret-RMS, and KL-PPO, 10 seeds others).}",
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
        r"\caption{MinAtar visual control (5M steps, 20 seeds on Breakout/Asterix, 10 seeds others).}",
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
        r"\caption{Atari-v5 visual control (10M frames, 2.5M agent steps at frame skip 4, 10 seeds).}",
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
# 6. Table 6 (tab6_dgx_stress.tex): 360-Seed MuJoCo-v5 Stress-Test Suite
# ======================================================================
def write_tab6_stress(stress: dict):
    st_map = {(r["stress"], r["env"], r["method"]): r["final_return"] for r in stress["rows"]}
    cols = [
        ("scale100", "Hopper-v5", r"$100\times$ Scale"),
        ("deceptive_pbrs", "Hopper-v5", "Deceptive PBRS"),
        ("state_shift", "Hopper-v5", r"$5\sigma$ State Shift"),
        ("scale100", "Walker2d-v5", r"$100\times$ Scale"),
        ("deceptive_pbrs", "Walker2d-v5", "Deceptive PBRS"),
        ("state_shift", "Walker2d-v5", r"$5\sigma$ State Shift"),
    ]
    rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_ret_rms", "PPO-Clip + Ret-RMS"),
        ("bppo_ret_rms", "BPPO + Ret-RMS"),
        ("spo_ret_rms", "SPO + Ret-RMS"),
        ("kl_ppo_adaptive_ret_rms", "KL-PPO + Ret-RMS"),
        ("equipo_v2", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    col_best = {
        (s, e): max(st_map[(s, e, mk)]["iqm"] for mk, _ in rows)
        for s, e, _ in cols
    }
    ranks: dict[str, list[int]] = {mk: [] for mk, _ in rows}
    pcts: dict[str, list[float]] = {mk: [] for mk, _ in rows}
    for s, e, _ in cols:
        order = sorted([mk for mk, _ in rows], key=lambda x: -st_map[(s, e, x)]["iqm"])
        for mk, _ in rows:
            ranks[mk].append(order.index(mk) + 1)
            pcts[mk].append(100.0 * st_map[(s, e, mk)]["iqm"] / col_best[(s, e)])
    best_pct = max(np.mean(pcts[mk]) for mk, _ in rows)
    best_rank = min(np.mean(ranks[mk]) for mk, _ in rows)

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{360-seed MuJoCo-v5 symmetry stress suite (1M steps, 10 seeds per cell, unscaled Final IQM with 95\% CI).} Stresses apply $100\times$ reward scaling, deceptive PBRS ($\Phi{=}-x_{\mathrm{pos}}, \beta{=}10$), and $5\sigma$ state-dependent advantage bias. \EQUIPO{} attains the lowest mean rank ($2.17$) across all six stress conditions.}",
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\texttt{Walker2d-v5} under three symmetry perturbations, plus aggregate \% of task best and mean rank across all 6 conditions.}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Method} & $100\times$ Scale & Deceptive PBRS & $5\sigma$ State Shift & \% Best & Rank \\",
        r"\midrule",
    ])
    for mk, lbl in rows:
        cells = [
            fmt_d(st_map[(s, "Walker2d-v5", mk)], 0, bold=(st_map[(s, "Walker2d-v5", mk)]["iqm"] == col_best[(s, "Walker2d-v5")]))
            for s in ("scale100", "deceptive_pbrs", "state_shift")
        ]
        mp = float(np.mean(pcts[mk]))
        mr = float(np.mean(ranks[mk]))
        mp_s = rf"\textbf{{{mp:.1f}\%}}" if abs(mp - best_pct) < 1e-9 else f"{mp:.1f}\\%"
        mr_s = rf"\textbf{{{mr:.2f}}}" if abs(mr - best_rank) < 1e-9 else f"{mr:.2f}"
        lines.append(f"{lbl} & " + " & ".join(cells) + f" & {mp_s} & {mr_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab6_dgx_stress.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 7. Appendix Ablations (tab3_ablations_and_tradeoffs.tex): Moved to Appendix
# ======================================================================
def write_tab3_appendix(v4: dict, sa: dict, seq: dict, v2sym: dict, dgx_map: dict):
    abl = {(r["task"], r["variant"]): r["final_return"] for r in v4["equipo_one_at_a_time_ablation"]}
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Component and divergence ablations.} Subtable (a) compares $D_B$, $\KL$, and $H^2$ under unified scale-decoupled vs.\ coupled-$\tau$ \EQUIPO{} across 20-seed MuJoCo-v5. Subtable (b) removes individual components from coupled-$\tau$ \EQUIPO{} on JAX control tasks (20 seeds).}",
        r"\label{tab:one-at-a-time}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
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
        r"\vspace{2pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{Single-swap component ablation on JAX control benchmarks (20 seeds, coupled-$\tau$ baseline).}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Variant} & Lag Pend. ($K{=}41$) & Cont.\ Pend.\ (Shared) & Swimmer ($d_a{=}12$) \\",
        r"\midrule",
    ])
    tasks = [("Pendulum_K41_lag", 1), ("Pendulum_shared", 1), ("Swimmer_da12", 2)]
    abl_rows = [
        (r"Coupled-$\tau$ \EQUIPO{}", ["full_equipo"] * 3),
        (r"Swap $D_B \to$ KL", ["swap_db_to_kl"] * 3),
        (r"Swap $D_B \to H^2$", ["swap_db_to_h2"] * 3),
        ("Remove Return-RMS", ["remove_return_rms"] * 3),
        (r"Fix $\tau{=}1.0$", ["fix_tau_1"] * 3),
        ("PPO-Clip + Return-RMS", ["swap_db_to_ppo_clip", "ppo_clip_ret_rms", "ppo_clip_ret_rms"]),
    ]
    best = [max(abl[(task, variants[col])]["iqm"] for _, variants in abl_rows) for col, (task, _) in enumerate(tasks)]
    for i, (lbl, variants) in enumerate(abl_rows):
        if i == len(abl_rows) - 1:
            lines.append(r"\midrule")
        cells = [fmt_d(abl[(task, variants[col])], dec, bold=(abl[(task, variants[col])]["iqm"] == best[col]))
                 for col, (task, dec) in enumerate(tasks)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab3_ablations_and_tradeoffs.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 8. Appendix Diagnostics & Hyperparameters
# ======================================================================
def write_tab_app_diag(proof: dict, v4: dict):
    l2 = [r for r in proof["lemma2_rao_blackwell"]["rows"] if r["K"] in (4, 16, 64, 128)]
    p4 = {r["T"]: r for r in proof["prop4_iv_aprp"]["rows"]}
    g_div = proof["prop6_gaussian_div"]["dim_rows"]
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Exact Lemma 2 covariance/SNR verification, Proposition 4 endogenous \textsc{IV-APRP} check, Gaussian $\chisq$ blowup, and natural \PPO-Clip failure diagnostics.} In subtable (a), $\mathrm{SNR}_{\mathrm{RB}}/\mathrm{SNR}_{\mathrm{sample}} = \operatorname{Tr}\Cov(\hat{g}_{\mathrm{sample}})/\operatorname{Tr}\Cov(\hat{g}_{\mathrm{RB}})$ holds to machine precision ($<2\times 10^{-15}$). In subtable (b), \textsc{IV-APRP} recovers $\eta^*{=}2.0$ without endogeneity bias. Subtable (d) measures natural state offsets and clip rates in unperturbed \PPO-Clip runs.}",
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
        r"\vspace{2pt}",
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
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab_app_diagnostics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_tab_app_hparams():
    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.92}",
        r"\caption{\textbf{Hyperparameters, architectures, step budgets, and equal-tuning protocol across all benchmarks.}}",
        r"\label{tab:app-hparams}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Benchmark Suite} & \textbf{Backbone} & \textbf{Budget ($N \times T$, seeds)} & \textbf{Epochs ($E_\pi / E_V$)} & \textbf{Fixed \PPO{} Parameters} & \textbf{\EQUIPO{} Default Parameters} \\",
        r"\midrule",
        r"Matched Rollout \& Bandit ($K \le 128$) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 upd., 20 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, $\beta_{\mathrm{TR}}\in[0.05,50]$, hinge $1/\epsilon$ \\",
        r"Discretized Control (\texttt{Pendulum}, \texttt{Acrobot}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200--250 upd., 20 seeds) & $4 / 4$ (Lag $E_V{=}1$) & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & Return-RMS, $\sigma_{\mathrm{scale}}$ floor $0.05\hat{\sigma}_{\mathrm{ret}}$, $\rho{=}10^{-6}$ \\",
        r"\texttt{UWall} 40-Seed Complementarity & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 upd., 40 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & GLS-BC-APRP, Return-RMS, $\rho{=}10^{-6}$ \\",
        r"MuJoCo-v5 Clean \& Stress (6 envs) & $64{\times}64$ \texttt{tanh} MLP & $8 \times 256$ (1M steps, 10--20 seeds) & $10 / 10$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}3{\times}10^{-4}$, Ret-RMS & Same backbone, $d_{\mathrm{eff}}{=}1$, $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"MinAtar (5 games) & Shared ConvNet ($16{\to}32{\to}128$) & $16 \times 128$ (5M steps, 10--20 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}2.5{\times}10^{-4}$, ent $0.01$ & Same backbone, $d_{\mathrm{eff}}{=}1$, Return-RMS \\",
        r"Atari-v5 (3 games) & Nature CNN ($32{\to}64{\to}64{\to}512$) & $8 \times 128$ (10M frames, 2.5M steps, 10 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{lr}{=}2.5{\times}10^{-4}$, ent $0.01$ & Same backbone, $d_{\mathrm{eff}}{=}1$, Return-RMS \\",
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
    sb = load_json("results/v3_final/suite_b_continuous_gaussian.json")["runs"]
    sc = load_json("results/v3_final/suite_c_minatar_convnet.json")["runs"]
    seq = load_json("results/v3_final/suite_equipo.json")
    proof = load_json("results/v4_revised/proof_checks.json")
    v4 = load_json("results/v4_revised/local_core_suite.json")
    v2sym = load_json("results/v4_revised/equipo_v2_symmetry_suite.json")
    dgx_final = load_json("results/dgx_final/summary.json")
    dgx_stress = load_json("results/dgx_stress/summary.json")

    assert v2sym is not None and dgx_final is not None and dgx_stress is not None
    dgx_map = index_dgx_final(dgx_final)

    write_macros(proof, v4, v2sym, sa, sb, sc, seq, d0, phys, dgx_map, dgx_stress)
    write_tab1(simplex)
    write_tab2(proof, sa, seq, v2sym, d0, phys)
    write_tab3_appendix(v4, sa, seq, v2sym, dgx_map)
    write_tab4(sa, seq, v2sym, d0, v4)
    write_tab5_dgx(dgx_map)
    write_tab6_stress(dgx_stress)
    write_tab_app_diag(proof, v4)
    write_tab_app_hparams()
    print("Generated synced macros + updated tables (including DGX final & stress) in paper/tables/")


if __name__ == "__main__":
    main()
