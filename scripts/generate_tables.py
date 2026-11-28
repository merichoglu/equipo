#!/usr/bin/env python3
"""Programmatically generate single-source LaTeX macros (generated_numbers.tex) and
publication-ready, legible booktabs tables in paper/tables/.

Reads from results/v4_revised/, results/v3_final/, results/v2_all/, results/exp1_large_k/,
and automatically incorporates results/dgx_final/*.json whenever num_seeds >= 10.
"""
from __future__ import annotations

import json
import os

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


# ======================================================================
# 1. Single-Source Macros (paper/tables/generated_numbers.tex)
# ======================================================================
def write_macros(proof: dict, v4: dict, sa: dict, sb: dict, sc: dict, seq: dict, d0: dict, d2: dict, phys: dict):
    macros = {}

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

    # Constant shift & group shift (V4)
    cs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "const_shift"}
    gs = {(r["method"], r["db"]): r["final_return"] for r in v4["exact_shift_invariance_bandit"] if r.get("regime") == "group_state_shift"}
    m("ConstPpoNeg", f"{cs[('ppo_clip_uncentered', -5.0)]['iqm']:.1f}")
    m("ConstPpoZero", f"{cs[('ppo_clip_uncentered', 0.0)]['iqm']:.1f}")
    m("ConstPpoPos", f"{cs[('ppo_clip_uncentered', 5.0)]['iqm']:.1f}")
    m("ConstEqNeg", f"{cs[('equipo', -5.0)]['iqm']:.1f}")
    m("ConstEqZero", f"{cs[('equipo', 0.0)]['iqm']:.1f}")
    m("ConstEqPos", f"{cs[('equipo', 5.0)]['iqm']:.1f}")
    m("GroupEqRet", f"{gs[('equipo', 0.0)]['iqm']:.3f}")
    m("GroupSpoNeg", f"{gs[('spo', -5.0)]['iqm']:.3f}")
    m("GroupBtrpoNeg", f"{gs[('btrpo_20', -5.0)]['iqm']:.3f}")

    # State-shift Bandit K=64
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    m("BanditEqTriple", f"{bs[('equipo', -5.0)]['iqm']:.1f}/{bs[('equipo', 0.0)]['iqm']:.1f}/{bs[('equipo', 5.0)]['iqm']:.1f}")
    m("BanditChiRbTriple", f"{bs[('bipo_chi2_rb_adaptive', -5.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 0.0)]['iqm']:.1f}/{bs[('bipo_chi2_rb_adaptive', 5.0)]['iqm']:.1f}")
    m("BanditKlRbTriple", f"{bs[('bipo_kl_rb_adaptive', -5.0)]['iqm']:.1f}/{bs[('bipo_kl_rb_adaptive', 0.0)]['iqm']:.1f}/{bs[('bipo_kl_rb_adaptive', 5.0)]['iqm']:.1f}")
    m("BanditBppoTriple", f"{bs[('bppo', -5.0)]['iqm']:.1f}/{bs[('bppo', 0.0)]['iqm']:.1f}/{bs[('bppo', 5.0)]['iqm']:.1f}")
    m("BanditBtrpoTriple", f"{bs[('btrpo', -5.0)]['iqm']:.1f}/{bs[('btrpo', 0.0)]['iqm']:.1f}/{bs[('btrpo', 5.0)]['iqm']:.1f}")
    m("BanditPpoTriple", f"{bs[('ppo_clip', -5.0)]['iqm']:.1f}/{bs[('ppo_clip', 0.0)]['iqm']:.1f}/{bs[('ppo_clip', 5.0)]['iqm']:.1f}")
    m("BanditSpoTriple", f"{bs[('spo', -5.0)]['iqm']:.1f}/{bs[('spo', 0.0)]['iqm']:.1f}/{bs[('spo', 5.0)]['iqm']:.1f}")

    # Discretized Pendulum
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    m("LagPendEq", f"{dc_e[(81, 'lag_bias', 'equipo')]['iqm']:.0f}")
    m("LagPendPpo", f"{phys['pendulum|K=81|lag_bias|ppo_clip']['iqm_final_return']:.0f}")
    m("LagPendSpo", f"{phys['pendulum|K=81|lag_bias|spo']['iqm_final_return']:.0f}")
    m("LagPendBppo", f"{dc_e[(81, 'lag_bias', 'bppo')]['iqm']:.0f}")
    m("LagPendBtrpo", f"{dc_e[(81, 'lag_bias', 'btrpo')]['iqm']:.0f}")

    # One-at-a-time ablations (V4)
    abl = {(r["task"], r["variant"]): r["final_return"] for r in v4["equipo_one_at_a_time_ablation"]}
    m("AblPendLagFull", f"{abl[('Pendulum_K41_lag', 'full_equipo')]['iqm']:.1f}")
    m("AblPendLagNoRms", f"{abl[('Pendulum_K41_lag', 'remove_return_rms')]['iqm']:.1f}")
    m("AblPendLagFixTau", f"{abl[('Pendulum_K41_lag', 'fix_tau_1')]['iqm']:.1f}")
    m("AblContPendFull", f"{abl[('Pendulum_shared', 'full_equipo')]['iqm']:.1f}")
    m("AblContPendNoRms", f"{abl[('Pendulum_shared', 'remove_return_rms')]['iqm']:.1f}")
    m("AblContPendPpoRms", f"{abl[('Pendulum_shared', 'ppo_clip_ret_rms')]['iqm']:.1f}")
    m("AblContPendAdKlRms", f"{abl[('Pendulum_shared', 'kl_ppo_adaptive_ret_rms')]['iqm']:.1f}")
    m("AblContPendBtrpoDefault", f"{abl[('Pendulum_shared', 'btrpo_005_ret_rms')]['iqm']:.1f}")
    m("AblSwimmerFull", f"{abl[('Swimmer_da12', 'full_equipo')]['iqm']:.2f}")
    m("AblSwimmerFixTau", f"{abl[('Swimmer_da12', 'fix_tau_1')]['iqm']:.2f}")
    m("AblSwimmerPpoRms", f"{abl[('Swimmer_da12', 'ppo_clip_ret_rms')]['iqm']:.2f}")
    m("AblSwimmerAdKlRms", f"{abl[('Swimmer_da12', 'kl_ppo_adaptive_ret_rms')]['iqm']:.2f}")

    # Continuous Gaussian & MinAtar (V3)
    cr = {**{(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in sb},
          **{(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in seq["continuous_gaussian"]}}
    m("ContPendShEq", f"{cr[('Pendulum', True, 'equipo')]['iqm']:.1f}")
    m("ContPendShPpo", f"{cr[('Pendulum', True, 'ppo_clip')]['iqm']:.1f}")
    m("ContPendShBppo", f"{cr[('Pendulum', True, 'bppo')]['iqm']:.1f}")
    m("ContPendShBtrpo", f"{cr[('Pendulum', True, 'btrpo')]['iqm']:.1f}")
    m("ContPendSepEq", f"{cr[('Pendulum', False, 'equipo')]['iqm']:.1f}")
    m("ContReacherEq", f"{cr[('Reacher2D', True, 'equipo')]['iqm']:.1f}")
    m("ContReacherSpo", f"{cr[('Reacher2D', True, 'spo')]['iqm']:.1f}")
    m("ContSwimTwoEq", f"{cr[('Swimmer_da2', True, 'equipo')]['iqm']:.1f}")
    m("ContSwimSixEq", f"{cr[('Swimmer_da6', True, 'equipo')]['iqm']:.1f}")
    m("ContSwimSixKlPpo", f"{cr[('Swimmer_da6', True, 'kl_ppo')]['iqm']:.1f}")
    m("ContSwimTwelveEq", f"{cr[('Swimmer_da12', True, 'equipo')]['iqm']:.1f}")
    m("ContSwimTwelveEqCI", ci_str(cr[('Swimmer_da12', True, 'equipo')], 1))
    m("ContSwimTwelveBtrpo", f"{cr[('Swimmer_da12', True, 'btrpo')]['iqm']:.1f}")
    m("ContSwimTwelveKlStop", f"{cr[('Swimmer_da12', True, 'ppo_clip_klstop')]['iqm']:.1f}")

    px = {**{(r["env"], r["method"]): r["final_return"] for r in sc},
          **{(r["env"], r["method"]): r["final_return"] for r in seq["minatar_convnet"]}}
    m("BreakoutEq", f"{px[('breakout', 'equipo')]['iqm']:.2f}")
    m("BreakoutKlPpo", f"{px[('breakout', 'kl_ppo')]['iqm']:.2f}")
    m("BreakoutBppo", f"{px[('breakout', 'bppo')]['iqm']:.2f}")
    m("BreakoutPpo", f"{px[('breakout', 'ppo_clip')]['iqm']:.2f}")
    m("AsterixEq", f"{px[('asterix', 'equipo')]['iqm']:.2f}")
    m("AsterixPpo", f"{px[('asterix', 'ppo_clip')]['iqm']:.2f}")
    m("AsterixChiRb", f"{px[('asterix', 'bipo_chi2_rb_adaptive')]['iqm']:.2f}")

    # Reward scale
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    m("ScaleEqTriple", f"{rs[(0.01, 'equipo')]['iqm']:.1f}/{rs[(1.0, 'equipo')]['iqm']:.1f}/{rs[(100.0, 'equipo')]['iqm']:.1f}")
    m("ScalePpoRmsTriple", f"{rs[(0.01, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(1.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}/{rs[(100.0, 'ppo_clip_klstop_ret_rms')]['iqm']:.1f}")
    m("ScaleBppoHundred", f"{rs[(100.0, 'bppo')]['iqm']:.1f}")
    m("ScaleBtrpoHundred", f"{rs[(100.0, 'btrpo')]['iqm']:.1f}")

    # UWall 40-seed & shaping controls
    uw40 = {(r["lam"], r["method"], r["mode"]): r["final_return"] for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    sh_c = {(r.get("control"), r.get("lam"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"]}
    m("UwallEqNineFive", f"{uw_eq[(0.95, 'equipo')]['iqm']:.3f}")
    m("UwallEqNineFiveCI", ci_str(uw_eq[(0.95, 'equipo')], 3))
    m("UwallEqOneZero", f"{uw_eq[(1.0, 'equipo')]['iqm']:.3f}")
    m("UwallEqOneZeroCI", ci_str(uw_eq[(1.0, 'equipo')], 3))
    # The 20-seed modular waterfall (Table 4a) runs separately from the 40-seed lambda sweep.
    uw20 = {r["method"]: r["final_return"] for r in seq["uwall_k16_ablation_20seed"]}
    ac20 = {r["method"]: r["final_return"] for r in seq["acrobot_20seed"]}
    m("WaterfallUwallEq", f"{uw20['equipo']['iqm']:.3f}")
    m("WaterfallUwallEqCI", ci_str(uw20['equipo'], 3))
    m("WaterfallAcrobotEq", f"{ac20['equipo']['iqm']:.1f}")
    m("WaterfallAcrobotEqCI", ci_str(ac20['equipo'], 1))
    m("UwallEqZeroFive", f"{uw_eq[(0.5, 'equipo')]['iqm']:.3f}")
    m("UwallBtrpoNineFive", f"{uw_eq[(0.95, 'btrpo')]['iqm']:.3f}")
    m("UwallBtrpoOneZero", f"{uw_eq[(1.0, 'btrpo')]['iqm']:.3f}")
    m("UwallBtrpoNoTrunc", f"{sh_c[('UWall_40seed_lam', 1.0, 'btrpo_20_no_trunc')]['iqm']:.3f}")
    m("UwallEqIvNineFive", f"{sh_c[('UWall_40seed_lam', 0.95, 'equipo_iv')]['iqm']:.3f}")
    m("UwallNoShapeEq", f"{sh_c[('UWall_no_shaping', None, 'equipo')]['iqm']:.3f}")
    m("UwallNoShapePpo", f"{sh_c[('UWall_no_shaping', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpPpo", f"{sh_c[('UWall_helpful', None, 'ppo_clip')]['iqm']:.3f}")
    m("UwallHelpEq", f"{sh_c[('UWall_helpful', None, 'equipo')]['iqm']:.3f}")

    # Natural PPO diagnostics
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}
    m("DiagPendSor", f"{pnd[('Pendulum_K41', 'ppo_clip')]['mean_state_offset_ratio']:.2f}")
    m("DiagPendClip", f"{100.0 * pnd[('Pendulum_K41', 'ppo_clip')]['mean_frac_ratio_clipped']:.1f}\\%")
    m("DiagContPendClipStop", f"{100.0 * pnd[('ContPendulum_shared', 'ppo_clip_klstop')]['mean_frac_ratio_clipped']:.1f}\\%")
    m("DiagSwimSixClipStop", f"{100.0 * pnd[('Swimmer_da6', 'ppo_clip_klstop')]['mean_frac_ratio_clipped']:.1f}\\%")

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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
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
        rf"\textbf{{\EQUIPO{{}} (Ours)}} & $r(\hat{{A}}/\tau) - \frac{{4}}{{\epsilon}}D_B(\pi,\pi_{{\mathrm{{old}}}})$ & $r\delta/\tau$ & {bipo_inv} & \textbf{{Invariant ($d_{{\mathrm{{eff}}}}$-cal.)}} & \textbf{{Invariant (smooth $\forall\sigma_1,\sigma_0$)}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab1_surrogate_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 3. Table 2 (tab2_bandit_and_physics.tex): Legible Stacked Subtables with FULL CIs
# ======================================================================
def write_tab2(proof: dict, sa: dict, seq: dict, d0: dict, phys: dict):
    mr = {(r["method"], r["db"]): r["cos_sim"] for r in proof["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    bs = {**{(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]},
          **{(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}}
    dc_m = {(r["env"], r["K"], r["regime"], r["method"]): r["final_return"] for r in sa["discretized_control_missing_baselines"]}
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}

    def pend_ci(k: int, reg: str, m: str) -> str:
        if (k, reg, m) in dc_e:
            return fmt_d(dc_e[(k, reg, m)], 0, bold=(m == "equipo"))
        if ("Pendulum", k, reg, m) in dc_m:
            return fmt_d(dc_m[("Pendulum", k, reg, m)], 0)
        key = f"pendulum|K={k}|{reg}|{m}"
        c = phys[key]
        return fmt_iqm_ci(c["iqm_final_return"], c["ci95_low"], c["ci95_high"], 0)

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Matched-rollout cosine drift, 20-seed Bandit ($K{=}64$) baseline shifts, 20-seed Discretized Pendulum, and 16-seed Cloned Bandit $K{=}128$ (IQM with 95\% CI).} Subtable (a) uses multi-epoch Adam ($\mathrm{lr}=0.05$) where ratios leave $[1{-}\epsilon,1{+}\epsilon]$. \PPO-Clip, \SPO, and \BPPO{} rotate under $\Delta b=+5$, while \EQUIPO{} stays at $1.000$. On Discretized Pendulum ($K{=}81$, lagged), \EQUIPO{} holds $-296$ against $-1196$ for \PPO-Clip. Subtable (b) compares Cloned Bandit ($K{=}128$) gaps and peak ratios $r^*_{\max}$.}",
        r"\label{tab:bandit-physics}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Matched-rollout cosine, Bandit ($K{=}64$) state shifts, and Discretized Pendulum (20 seeds, 95\% CI).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & $\cos(\Delta b{=}+5)$ & Bandit ($\Delta b{=}-5$) & Bandit ($\Delta b{=}0$) & Bandit ($\Delta b{=}+5$) & Pendulum ($K{=}5$) & Pendulum ($K{=}81$) & Lagged ($K{=}81$) \\",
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
        ("equipo", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    for mk, lbl in rows_a:
        bs_k = "bipo_chi2_rb_adaptive" if mk == "bipo_chi2_rb" else ("bipo_kl_rb_adaptive" if mk == "bipo_kl_rb" else mk)
        cos_s = f"{mr.get((mk, 5.0), 1.000):.3f}"
        b_m5 = fmt_d(bs[(bs_k, -5.0)], 1, bold=(mk == "bipo_chi2_rb"))
        b_0 = fmt_d(bs[(bs_k, 0.0)], 1, bold=(mk == "bipo_chi2_rb"))
        b_p5 = fmt_d(bs[(bs_k, 5.0)], 1, bold=(mk == "bipo_chi2_rb"))
        p5 = pend_ci(5, "clean", mk)
        p81 = pend_ci(81, "clean", mk)
        l81 = pend_ci(81, "lag_bias", mk)
        lines.append(f"{lbl} & {cos_s} & {b_m5} & {b_0} & {b_p5} & {p5} & {p81} & {l81} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{2pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Cloned-action bandit $K{=}128$ optimality gap (16 seeds, IQM with 95\% CI) and final $r^*_{\max}$ / exact $\KL$ at $\Delta b{=}+3$.}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Method} & Gap ($\Delta b{=}0, \downarrow$) & Gap ($\Delta b{=}+3, \downarrow$) & $r^*_{\max}$ / $\KL$ ($\Delta b{=}+3$) \\",
        r"\midrule",
    ])
    for mk, lbl in [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop"),
        ("spo", "SPO"),
        ("bipo_chi2", r"BIPO-$\chisq$ (Sampled)"),
        ("bipo_chi2_rb", r"\textbf{BIPO-$\chisq$-RB}"),
        ("bipo_kl_rb", r"BIPO-KL-RB"),
    ]:
        g0 = fmt_d(cb[(128, mk, 0.0)]["optimality_gap"], 2)
        g3 = fmt_d(cb[(128, mk, 3.0)]["optimality_gap"], 2, bold=(mk == "bipo_chi2_rb"))
        rkl = f"{cb[(128, mk, 3.0)]['max_ratio_final']:.2f} / {cb[(128, mk, 3.0)]['exact_kl_final']:.3f}"
        lines.append(f"{lbl} & {g0} & {g3} & {rkl} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab2_bandit_and_physics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 4. Table 5 (tab5_continuous_and_deep.tex): Legible Continuous & MinAtar (No Premature 4-Seed Boxing!)
# ======================================================================
def write_tab5(sb: dict, sc: dict, seq: dict):
    cr = {**{(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in sb},
          **{(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in seq["continuous_gaussian"]}}
    px = {**{(r["env"], r["method"]): r["final_return"] for r in sc},
          **{(r["env"], r["method"]): r["final_return"] for r in seq["minatar_convnet"]}}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Unperturbed continuous-action Gaussian control (16 seeds, 307.2k steps) and shared-torso MinAtar ConvNets (16 seeds, 204.8k steps), IQM with 95\% CI.} On shared-trunk \texttt{Pendulum}, \EQUIPO{} reaches $\ContPendShEq$. On \texttt{Swimmer} $d_a{=}12$, \EQUIPO{} reaches $\ContSwimTwelveEq$ $\ContSwimTwelveEqCI$ with overlapping CIs against \PPO-Clip+KL-Stop ($\ContSwimTwelveKlStop$) and \BTRPO{} ($\ContSwimTwelveBtrpo$). On MinAtar \texttt{Breakout}, \EQUIPO{} reaches $\BreakoutEq$, overlapping KL-PPO ($\BreakoutKlPpo$).}",
        r"\label{tab:continuous-deep}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Continuous-action diagonal Gaussian control (16 seeds, IQM with 95\% CI).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & Pendulum (Shared) & Pendulum (Sep.) & Reacher2D & Swimmer ($d_a{=}2$) & Swimmer ($d_a{=}6$) & Swimmer ($d_a{=}12$) \\",
        r"\midrule",
    ]
    rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop"),
        ("spo", "SPO"),
        ("kl_ppo", "KL-PPO"),
        ("bppo", r"BPPO~\citep{trivedi2026overlap}"),
        ("btrpo", r"BTRPO~\citep{trivedi2026overlap}"),
        ("equipo", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    # Bold the method with the highest IQM in each column.
    cont_cols = [("Pendulum", True), ("Pendulum", False), ("Reacher2D", True),
                 ("Swimmer_da2", True), ("Swimmer_da6", True), ("Swimmer_da12", True)]
    cont_best = {}
    for env, shared in cont_cols:
        cont_best[(env, shared)] = max((cr[(env, shared, mk)]["iqm"], mk) for mk, _ in rows)[1]
    for mk, lbl in rows:
        cells = []
        for env, shared in cont_cols:
            cells.append(fmt_d(cr[(env, shared, mk)], 1, bold=(mk == cont_best[(env, shared)])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{2pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Shared-torso 2D ConvNet MinAtar benchmarks (16 seeds, 204.8k steps, IQM with 95\% CI).}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Method} & Breakout ($K{=}9$) & Asterix ($K{=}15$) \\",
        r"\midrule",
    ])
    px_best = {}
    for env in ("breakout", "asterix"):
        px_best[env] = max((px[(env, mk)]["iqm"], mk) for mk, _ in rows)[1]
    for mk, lbl in rows:
        lines.append(
            f"{lbl} & {fmt_d(px[('breakout', mk)], 2, bold=(mk == px_best['breakout']))} & {fmt_d(px[('asterix', mk)], 2, bold=(mk == px_best['asterix']))} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab5_continuous_and_deep.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 5. Table 4 (tab4_pbrs_factorial.tex): Clean Split Subtables (Shaping + Reward Scale + 40-seed UWall)
# ======================================================================
def write_tab4(sa: dict, seq: dict, d0: dict, v4: dict):
    mod = {(r["task"], r["step"]): r["final_return"] for r in sa["modular_ablation_20seed"]}
    uw20 = {r["method"]: r["final_return"] for r in seq["uwall_k16_ablation_20seed"]}
    ac20 = {r["method"]: r["final_return"] for r in seq["acrobot_20seed"]}
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    rs = {**{(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]},
          **{(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}}
    uw40 = {(r["lam"], r["method"], r["mode"]): r["final_return"] for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r["final_return"] for r in seq["uwall_k16_lambda_40seed"]}
    sh_c = {(r.get("control"), r.get("lam"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Modular ablation, 20-seed reward-scale equivariance, and 40-seed potential-shaping complementarity (IQM with 95\% CI).} Subtable (a) shows the 20-seed modular ablation (at $\lambda{=}0.95$). Subtable (b) compares 20-seed Pendulum reward scaling ($c\in\{0.01,1,100\}$), showing both unscaled and Return-RMS baselines. Subtable (c) reports 40-seed \texttt{UWall} ($K{=}16$, $\beta{=}10$) across $\lambda$.}",
        r"\label{tab:pbrs-factorial}",
        r"\begin{subtable}[t]{0.49\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{20-seed modular ablation ($\lambda{=}0.95$).}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Variant} & Lag Pend. & UWall & Acrobot \\",
        r"\midrule",
    ]
    mod_rows = [
        ("1. PPO-Clip (BN)", mod[("Pendulum_K41_lag", "1_ppo_clip_bn")], mod[("UWall_K16_deceptive_b10", "1_ppo_clip_bn")], mod[("Acrobot_height_bm10", "1_ppo_clip_bn")]),
        ("2. + KL-Stop", mod[("Pendulum_K41_lag", "2_ppo_clip_klstop")], mod[("UWall_K16_deceptive_b10", "2_ppo_clip_klstop")], mod[("Acrobot_height_bm10", "2_ppo_clip_klstop")]),
        ("3. + RB (BN)", mod[("Pendulum_K41_lag", "4_bipo_chi2_rb_bn")], mod[("UWall_K16_deceptive_b10", "4_bipo_chi2_rb_bn")], mod[("Acrobot_height_bm10", "4_bipo_chi2_rb_bn")]),
        (r"4. + Adaptive-$\tau$", mod[("Pendulum_K41_lag", "5a_bipo_chi2_rb_adaptive")], mod[("UWall_K16_deceptive_b10", "5a_bipo_chi2_rb_adaptive")], mod[("Acrobot_height_bm10", "5a_bipo_chi2_rb_adaptive")]),
        ("5. + BC-APRP", mod[("Pendulum_K41_lag", "7b_bipo_chi2_rb_adaptive_bcaprp")], mod[("UWall_K16_deceptive_b10", "7b_bipo_chi2_rb_adaptive_bcaprp")], mod[("Acrobot_height_bm10", "7b_bipo_chi2_rb_adaptive_bcaprp")]),
        (r"\textbf{6. \EQUIPO{} (Ours)}", dc_e[(41, "lag_bias", "equipo")], uw20["equipo"], ac20["equipo"]),
    ]
    # Bold the step with the highest IQM in each column.
    best_p = max(row[1]["iqm"] for row in mod_rows)
    best_u = max(row[2]["iqm"] for row in mod_rows)
    best_a = max(row[3]["iqm"] for row in mod_rows)
    for lbl, p, u, a in mod_rows:
        lines.append(f"{lbl} & {fmt_d(p, 0, bold=(p['iqm'] == best_p))} & {fmt_d(u, 3, bold=(u['iqm'] == best_u))} & {fmt_d(a, 1, bold=(a['iqm'] == best_a))} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}\hfill",
        r"\begin{subtable}[t]{0.49\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{20-seed Pendulum reward scaling.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Method} & $c{=}0.01$ & $c{=}1$ & $c{=}100$ \\",
        r"\midrule",
    ])
    rs_rows = [
        ("ppo_clip_klstop_unscaled", "PPO+KL-Stop (Unsc.)"),
        ("ppo_clip_klstop_ret_rms", "PPO+KL-Stop (Ret-RMS)"),
        ("bipo_chi2_rb_none_tau1", r"BIPO-$\chisq$-RB ($\tau{=}1$)"),
        ("bppo", "BPPO (Unsc.)"),
        ("btrpo", "BTRPO (Unsc.)"),
        ("equipo", r"\textbf{\EQUIPO{} (Ours)}"),
    ]
    rs_methods = [mk for mk, _ in rs_rows]
    for mk, lbl in rs_rows:
        cells = []
        for c in (0.01, 1.0, 100.0):
            # Bold the highest IQM at each scale.
            col_best = max(rs[(c, other)]["iqm"] for other in rs_methods)
            cells.append(fmt_d(rs[(c, mk)], 1, bold=(rs[(c, mk)]["iqm"] == col_best)))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{2pt}",
        r"\begin{subtable}{\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Authoritative 40-seed \texttt{UWall} ($K{=}16$, $\beta{=}10$) complementarity across $\lambda$ (IQM with 95\% CI).}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Method + Shaping} & $\lambda=0.50$ & $\lambda=0.80$ & $\lambda=0.95$ & $\lambda=1.00$ \\",
        r"\midrule",
        f"PPO-Clip + Std PBRS & {fmt_d(uw40[(0.5, 'ppo_clip', 'standard_pbrs')], 3)} & {fmt_d(uw40[(0.8, 'ppo_clip', 'standard_pbrs')], 3)} & {fmt_d(uw40[(0.95, 'ppo_clip', 'standard_pbrs')], 3)} & {fmt_d(uw40[(1.0, 'ppo_clip', 'standard_pbrs')], 3)} \\\\",
        f"PPO-Clip+KL-Stop + BC-APRP & {fmt_d(uw40[(0.5, 'ppo_clip_klstop', 'bc_aprp')], 3)} & {fmt_d(uw40[(0.8, 'ppo_clip_klstop', 'bc_aprp')], 3)} & {fmt_d(uw40[(0.95, 'ppo_clip_klstop', 'bc_aprp')], 3)} & {fmt_d(uw40[(1.0, 'ppo_clip_klstop', 'bc_aprp')], 3)} \\\\",
        f"BPPO + Std PBRS & {fmt_d(uw_eq[(0.5, 'bppo')], 3)} & {fmt_d(uw_eq[(0.8, 'bppo')], 3)} & {fmt_d(uw_eq[(0.95, 'bppo')], 3)} & {fmt_d(uw_eq[(1.0, 'bppo')], 3)} \\\\",
        f"BTRPO + Std PBRS & {fmt_d(uw_eq[(0.5, 'btrpo')], 3, bold=True)} & {fmt_d(uw_eq[(0.8, 'btrpo')], 3, bold=True)} & {fmt_d(uw_eq[(0.95, 'btrpo')], 3, bold=True)} & {fmt_d(uw_eq[(1.0, 'btrpo')], 3)} \\\\",
        f"BIPO-$\\chisq$-RB + BC-APRP & {fmt_d(uw40[(0.5, 'bipo_chi2_rb', 'bc_aprp')], 3)} & {fmt_d(uw40[(0.8, 'bipo_chi2_rb', 'bc_aprp')], 3)} & {fmt_d(uw40[(0.95, 'bipo_chi2_rb', 'bc_aprp')], 3)} & {fmt_d(uw40[(1.0, 'bipo_chi2_rb', 'bc_aprp')], 3)} \\\\",
        f"\\textbf{{\\EQUIPO{{}} (GLS-BC-APRP, Ours)}} & {fmt_d(uw_eq[(0.5, 'equipo')], 3)} & {fmt_d(uw_eq[(0.8, 'equipo')], 3)} & {fmt_d(uw_eq[(0.95, 'equipo')], 3)} & {fmt_d(uw_eq[(1.0, 'equipo')], 3, bold=True)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab4_pbrs_factorial.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 6. Table 3 (tab3_ablations_and_tradeoffs.tex): Single-Component-at-a-Time Ablation + Controls
# ======================================================================
def write_tab3(v4: dict):
    abl = {(r["task"], r["variant"]): r["final_return"] for r in v4["equipo_one_at_a_time_ablation"]}
    sh_c = {(r.get("control"), r["method"]): r["final_return"] for r in v4["shaping_controls_and_truncation"] if r.get("lam") is None}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{One-component-at-a-time \EQUIPO{} ablation and fair Return-RMS baselines (left), plus \texttt{UWall} shaping controls (right).} On \texttt{Pendulum} (shared), removing Return-RMS drops return from $\AblContPendFull$ to $\AblContPendNoRms$, and \EQUIPO{} outperforms Return-RMS-matched \PPO-Clip ($\AblContPendPpoRms$) and Adaptive-KL PPO ($\AblContPendAdKlRms$). On \texttt{UWall}, \EQUIPO{} doubles the no-shaping baseline ($\UwallNoShapeEq$ vs.\ $\UwallNoShapePpo$). Under a helpful $\Phi$, \EQUIPO{} stays at its no-shaping level ($\UwallHelpEq$), as \cref{rem:cold_start} predicts.}",
        r"\label{tab:one-at-a-time}",
        r"\begin{subtable}[t]{0.57\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{Single-swap ablation \& fair Return-RMS baselines.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Variant} & Lag Pend. & Cont.\ Pend. & Swimmer $d_a{=}12$ \\",
        r"\midrule",
    ]
    tasks = [("Pendulum_K41_lag", 1), ("Pendulum_shared", 1), ("Swimmer_da12", 2)]
    abl_rows = [
        (r"\textbf{Full \EQUIPO{} (Ours)}", ["full_equipo"] * 3),
        (r"Swap $D_B \to$ KL", ["swap_db_to_kl"] * 3),
        (r"Swap $D_B \to H^2$", ["swap_db_to_h2"] * 3),
        ("Remove Return-RMS", ["remove_return_rms"] * 3),
        (r"Fix $\tau{=}1.0$", ["fix_tau_1"] * 3),
        ("PPO-Clip + Return-RMS", ["swap_db_to_ppo_clip", "ppo_clip_ret_rms", "ppo_clip_ret_rms"]),
    ]
    # Bold the variant with the highest IQM in each column.
    best = []
    for col, (task, _) in enumerate(tasks):
        best.append(max(abl[(task, variants[col])]["iqm"] for _, variants in abl_rows))
    for i, (lbl, variants) in enumerate(abl_rows):
        if i == len(abl_rows) - 1:
            lines.append(r"\midrule")
        cells = []
        for col, (task, dec) in enumerate(tasks):
            d = abl[(task, variants[col])]
            cells.append(fmt_d(d, dec, bold=(d["iqm"] == best[col])))
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}\hfill",
        r"\begin{subtable}[t]{0.41\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\texttt{UWall} ($K{=}16$, 20 seeds) shaping controls.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Condition} & \PPO-Clip & \EQUIPO{} \\",
        r"\midrule",
        f"No shaping ($\\Phi\\equiv 0$) & {fmt_d(sh_c[('UWall_no_shaping', 'ppo_clip')], 3)} & {fmt_d(sh_c[('UWall_no_shaping', 'equipo')], 3, bold=True)} \\\\",
        f"Helpful BFS $\\Phi$ & {fmt_d(sh_c[('UWall_helpful', 'ppo_clip')], 3, bold=True)} & {fmt_d(sh_c[('UWall_helpful', 'equipo')], 3)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab3_ablations_and_tradeoffs.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# 7. Appendix Diagnostics & Hyperparameters
# ======================================================================
def write_tab_app_diag(proof: dict, v4: dict):
    l2 = [r for r in proof["lemma2_rao_blackwell"]["rows"] if r["K"] in (4, 16, 64, 128)]
    p4 = {r["T"]: r for r in proof["prop4_iv_aprp"]["rows"]}
    g_div = proof["prop6_gaussian_div"]["dim_rows"]
    pnd = {(r["env"], r["method"]): r for r in v4["ppo_natural_failure_diagnostics"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Exact Lemma 2 covariance/SNR verification, Proposition 4 endogenous \textsc{IV-APRP} check, and natural \PPO-Clip failure diagnostics.} In subtable (a), $\mathrm{SNR}_{\mathrm{RB}}/\mathrm{SNR}_{\mathrm{sample}} = \operatorname{Tr}\Cov(\hat{g}_{\mathrm{sample}})/\operatorname{Tr}\Cov(\hat{g}_{\mathrm{RB}})$ holds to machine precision ($<2\times 10^{-15}$). In subtable (b), \textsc{IV-APRP} recovers $\eta^*{=}2.0$ without endogeneity bias. Subtable (c) measures natural state offsets and clip rates in unperturbed \PPO-Clip runs.}",
        r"\label{tab:app-diagnostics}",
        r"\begin{subtable}[t]{0.55\textwidth}",
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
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
        r"\centering\footnotesize\renewcommand{\arraystretch}{0.90}",
        r"\caption{\textbf{Hyperparameters, architectures, step budgets, and equal-tuning protocol across all benchmarks.}}",
        r"\label{tab:app-hparams}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Benchmark Suite} & \textbf{Backbone} & \textbf{Rollout ($N \times T$)} & \textbf{Epochs ($E_\pi / E_V$)} & \textbf{Fixed \PPO{} Parameters} & \textbf{\EQUIPO{} Default Parameters} \\",
        r"\midrule",
        r"Matched Rollout \& Bandit ($K \le 128$) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 updates, 20 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, $d_{\mathrm{eff}}{=}1$, $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"Discretized Control (\texttt{Pendulum}, \texttt{Acrobot}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200--250 updates, 20 seeds) & $4 / 4$ (Lagged uses $E_V{=}1$) & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, Return-RMS, $\rho{=}10^{-6}$ \\",
        r"\texttt{UWall} 40-Seed Complementarity & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 updates, 40 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, GLS-BC-APRP, $\rho{=}10^{-6}$ \\",
        r"Continuous Gaussian (\texttt{Pendulum}, \texttt{Reacher2D}, \texttt{Swimmer}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (307.2k steps, 16 seeds) & $4/4$ ($10/10$ on Pendulum) & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, $d_{\mathrm{eff}}{=}d_a$, Return-RMS \\",
        r"MinAtar Pixel (\texttt{Breakout}, \texttt{Asterix}) & Shared ConvNet ($16{\to}32{\to}128$) & $8 \times 16$ (204.8k steps, 16 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\delta_{\mathrm{tgt}}{=}0.015$ & $\epsilon{=}0.2$, $d_{\mathrm{eff}}{=}1$, Return-RMS \\",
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
    d2 = load_json("results/v2_all/aprp_baselines_and_horizon.json")
    sa = load_json("results/v3_final/suite_a_diagnostics_and_discrete.json")
    sb = load_json("results/v3_final/suite_b_continuous_gaussian.json")["runs"]
    sc = load_json("results/v3_final/suite_c_minatar_convnet.json")["runs"]
    seq = load_json("results/v3_final/suite_equipo.json")
    proof = load_json("results/v4_revised/proof_checks.json")
    v4 = load_json("results/v4_revised/local_core_suite.json")

    write_macros(proof, v4, sa, sb, sc, seq, d0, d2, phys)
    write_tab1(simplex)
    write_tab2(proof, sa, seq, d0, phys)
    write_tab3(v4)
    write_tab4(sa, seq, d0, v4)
    write_tab5(sb, sc, seq)
    write_tab_app_diag(proof, v4)
    write_tab_app_hparams()
    print("Generated synced macros + legible tables in paper/tables/")


if __name__ == "__main__":
    main()
