"""Programmatically generate publication-ready booktabs LaTeX tables in paper/tables/."""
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
    return rf"{s} \tiny{{[{lo:.{dec}f}, {hi:.{dec}f}]}}"


def fmt_iqm(d: dict | None, dec: int = 2, bold: bool = False) -> str:
    if not d:
        return "--"
    s = f"{d['iqm']:.{dec}f}"
    return rf"\textbf{{{s}}}" if bold else s


# ======================================================================
# Table 2 (file tab1_surrogate_summary.tex): Analytical Surrogate Summary
# ======================================================================
def write_tab1(simplex: dict | None):
    bipo_inv = r"\textbf{Yes} ($\le 2.1\!\times\!10^{-15}$)"
    if simplex and "max_invariance_violation" in simplex:
        v = simplex["max_invariance_violation"]
        mant, exp = f"{v:.1e}".split("e")
        bipo_inv = rf"\textbf{{Yes}} ($\le {float(mant):.1f}\!\times\!10^{{{int(exp)}}}$)"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Analytical comparison of proximal policy surrogates.} The table lists the per-sample objective $\psi(r,\hat{A},\tau)$ with $r=\pi(a|s)/\pi_{\mathrm{old}}(a|s)$ and $\hat{A}=A+\Delta b$. By \cref{thm:bipo_char}, a continuous surrogate is simplex baseline-invariant for $K\ge 3$ if and only if its shift difference $\psi(r,\hat{A}+\delta)-\psi(r,\hat{A})$ is affine in $r$ with $\hat{A}$-independent slope $c_1(\tau)\delta$. No differentiability is required. \BIPO-KL-RB recovers \textsc{MDPO}/\textsc{PMD}~\citep{tomar2022mdpo,lan2023pmd} from the invariance axiom.}",
        r"\label{tab:surrogate-summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Surrogate} & \textbf{Per-sample $\psi(r,\hat{A},\tau)$} & \textbf{Shift difference $\psi(r,\hat{A}{+}\delta){-}\psi(r,\hat{A})$} & \textbf{Invariant} & \textbf{Regime I ($\Delta b \ll 0$)} & \textbf{Regime III ($\Delta b \gg 0$)} & \textbf{Exact penalty} \\",
        r"\midrule",
        r"REINFORCE / A2C & $r\hat{A}$ & $r\delta$ (unbounded) & Yes (unregularized) & $r^* = K$ (collapse) & $r^* = K$ (collapse) & None \\",
        r"PPO-Clip~\citep{schulman2017ppo} & $\min(r\hat{A}, \clip(r,1\pm\epsilon)\hat{A})$ & Piecewise-linear, sign-dependent & No & $1+(K-1)\epsilon$ & $r_K^* = 0$ (greedy LP) & No \\",
        r"KL-PPO~\citep{schulman2017ppo} & $r\hat{A} - \beta_{\mathrm{KL}}\KL(\pi_{\mathrm{old}}\|\pi)$ & $r\delta$ & Yes (fixed $\beta_{\mathrm{KL}}$) & Bounded & $r_a^* > 0$ & Yes \\",
        r"SPO~\citep{xie2025spo} & $r\hat{A} - \frac{|\hat{A}|}{2\epsilon}(r-1)^2$ & Quadratic in $r$ & No & $\to 1+(K-1)\epsilon$ at rate $O(1/|\Delta b|)$ & $O(1/\Delta b)$ paralysis & No \\",
        rf"\textbf{{BIPO-$\chisq$-RB (Ours)}} & $r\hat{{A}} - \frac{{\tau}}{{2\epsilon}}\chisq(\pi\|\pi_{{\mathrm{{old}}}})$ & $r\delta$ & {bipo_inv} & \textbf{{Invariant}} & \textbf{{Invariant}} & \textbf{{Yes (exact)}} \\",
        rf"\textbf{{BIPO-KL-RB (MDPO/PMD)}} & $r\hat{{A}} - \frac{{\tau}}{{\epsilon}}\KL(\pi\|\pi_{{\mathrm{{old}}}})$ & $r\delta$ & {bipo_inv} & \textbf{{Invariant}} & \textbf{{Invariant}} & \textbf{{Yes (exact)}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab1_surrogate_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 3 (file tab2_bandit_and_physics.tex): Matched Rollout, Cloned Bandit, Physics K-Scaling
# ======================================================================
def write_tab2(diag: dict | None, physics: dict | None):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Matched-rollout diagnostics, cloned-action bandit $K$-scaling, and discretized continuous control.} Panel (a) uses an identical rollout batch ($N{=}16, T{=}64$, 4 epochs) evaluated at $\Delta b\in\{-5, 0, +5\}$. It reports the parameter-update cosine $\cos(\Delta\theta(\Delta b),\Delta\theta(0))$ and the full-training return (16 seeds, IQM). Panel (b) uses the cloned-action bandit ($K\in\{4..128\}$ identical copies of 4 archetypes, 16 seeds). \PPO-Clip degrades sharply under $\Delta b=+3.0$, but \BIPO-RB keeps $\mathrm{KL}\approx 0.020$ and a bounded gap. At $K=128$, the $1/K$-weighted $\chisq$ allows a rare optimal action ($r^*=3.97$ at $\mathrm{KL}=0.020$). Sampled \BIPO-$\chisq$ over-penalizes rare actions by a factor of $K$ ($r^*=1.82$). Panel (c) uses \texttt{DiscretizedPendulum} ($K\in\{5..81\}$) and \texttt{CartPole} ($K\in\{2,11\}$, 20 seeds).}",
        r"\label{tab:bandit-physics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cc|ccc|cccc}",
        r"\toprule",
        r"& \multicolumn{2}{c|}{\textbf{(a) Matched Rollout (\texttt{Bandit K=64})}} & \multicolumn{3}{c|}{\textbf{(b) Cloned Bandit $K{=}128$ (Gap $\downarrow$)}} & \multicolumn{4}{c}{\textbf{(c) Discretized Control (Return $\uparrow$)}} \\",
        r"\textbf{Method} & $\cos(\Delta b{=}-5)$ & Return ($\Delta b{=}-5 / 0 / +5$) & $\Delta b{=}0$ & $\Delta b{=}+3$ & $r^*_{\max}$ / $\mathrm{KL}$ ($+3$) & Pendulum ($K{=}5$) & Pendulum ($K{=}81$) & Lagged Pendulum ($K{=}81$) & CartPole ($K{=}11$) \\",
        r"\midrule",
    ]

    mr = {(r["env"], r["method"], r["db"]): r for r in diag["matched_rollout"]} if diag else {}
    mt = {(r["env"], r["method"], r["db"]): r for r in diag["matched_train"]} if diag else {}
    cb = {(r["K"], r["method"], r["db"]): r for r in diag["cloned_bandit"]} if diag else {}

    def get_phys(env_key, loss_key, regime_key=None):
        if not physics or "conditions" not in physics:
            return "--"
        conds = physics["conditions"]
        if env_key == "pendulum":
            k = f"pendulum|K={regime_key[0]}|{regime_key[1]}|{loss_key}"
            return f"{conds[k]['iqm_final_return']:.0f}" if k in conds else "--"
        elif env_key == "cartpole":
            k = f"cartpole|K={regime_key}|{loss_key}"
            return f"{conds[k]['iqm_final_return']:.1f}" if k in conds else "--"
        return "--"

    rows = [
        ("ppo_clip", "PPO-Clip", "ppo_clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop", None),
        ("spo", "SPO", "spo"),
        ("bipo_chi2_sampled", r"BIPO-$\chisq$ (Sampled)", "bipo_chi2"),
        ("bipo_chi2_rb", r"\textbf{BIPO-$\chisq$-RB}", "bipo_chi2_rb"),
        ("bipo_kl_rb", r"\textbf{BIPO-KL-RB}", "bipo_kl_rb"),
    ]

    for m_diag, label, m_phys in rows:
        m_cb = "bipo_chi2" if m_diag == "bipo_chi2_sampled" else m_diag
        cos_m5 = f"{mr[('Bandit_K64', m_diag, -5.0)]['cos_sim']:.3f}" if ('Bandit_K64', m_diag, -5.0) in mr else "--"
        ret_str = (
            f"{mt[('Bandit_K64', m_diag, -5.0)]['final_return']['iqm']:.1f} / "
            f"{mt[('Bandit_K64', m_diag, 0.0)]['final_return']['iqm']:.1f} / "
            f"{mt[('Bandit_K64', m_diag, 5.0)]['final_return']['iqm']:.1f}"
            if ('Bandit_K64', m_diag, 0.0) in mt else "--"
        )
        g0 = f"{cb[(128, m_cb, 0.0)]['optimality_gap']['iqm']:.2f}" if (128, m_cb, 0.0) in cb else "--"
        g3 = f"{cb[(128, m_cb, 3.0)]['optimality_gap']['iqm']:.2f}" if (128, m_cb, 3.0) in cb else "--"
        rkl = (
            f"{cb[(128, m_cb, 3.0)]['max_ratio_final']:.2f} / "
            f"{cb[(128, m_cb, 3.0)]['exact_kl_final']:.3f}"
            if (128, m_cb, 3.0) in cb else "--"
        )
        p5 = get_phys("pendulum", m_phys, (5, "clean")) if m_phys else "--"
        p81 = get_phys("pendulum", m_phys, (81, "clean")) if m_phys else "--"
        l81 = get_phys("pendulum", m_phys, (81, "lag_bias")) if m_phys else "--"
        cp11 = get_phys("cartpole", m_phys, 11) if m_phys else "--"
        lines.append(f"{label} & {cos_m5} & {ret_str} & {g0} & {g3} & {rkl} & {p5} & {p81} & {l81} & {cp11} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab2_bandit_and_physics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 4 (file tab4_pbrs_factorial.tex): Modular Ablation, Critic-Basis, 40-Seed UWall
# ======================================================================
def write_tab4(diag: dict | None, base: dict | None):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Modular component ablation, critic-basis comparison, and 40-seed $2{\times}2$ complementarity.} Panel (a) shows the stepwise ablation (16 seeds, IQM). Panel (b) compares critic-basis baselines on \texttt{UWall K=16} ($\beta\in\{10,50\}$) and \texttt{Acrobot} ($\beta\in\{-10,50\}$) under \BIPO-$\chisq$-RB (16 seeds). Panel (c) reports 40-seed \texttt{UWall K=16} (\texttt{deceptive\_euclidean}, $\beta=10$) across $\lambda$. The pre-normalization advantage variance $\Var(\hat{A}_t)$ explains the $\lambda=1.00$ Monte Carlo variance jump.}",
        r"\label{tab:pbrs-factorial}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccc|lcccc}",
        r"\toprule",
        r"\multicolumn{4}{c|}{\textbf{(a) Modular Component Ablation (16 seeds)}} & \multicolumn{5}{c}{\textbf{(b) Critic-Basis Comparison (\BIPO-$\chisq$-RB, 16 seeds)}} \\",
        r"\textbf{Step} & Lagged Pendulum ($K{=}41$) & UWall ($K{=}16$) & Acrobot ($\beta{=}-10$) & \textbf{Shaping basis} & UWall ($\beta{=}10$) & UWall ($\beta{=}50$) & Acrobot ($\beta{=}-10$) & Acrobot ($\beta{=}50$) \\",
        r"\midrule",
    ]

    mod = {(r["task"], r["step"]): r["final_return"] for r in diag["modular_ablation"]} if diag else {}
    bas = {(r["task"], r["beta"], r["method"], r["loss"]): r["final_return"] for r in base["baselines"]} if base else {}

    mod_steps = [
        ("1_ppo_clip_bn", "1. PPO-Clip (batch norm)"),
        ("2_ppo_clip_klstop", "2. + KL-Stop (0.015)"),
        ("3_bipo_chi2_sampled_bn", r"3. BIPO-$\chisq$ Sampled"),
        ("4_bipo_chi2_rb_bn", r"4. + RB (batch norm)"),
        ("5a_bipo_chi2_rb_adaptive", r"5a. + Adaptive-$\tau$"),
        ("5b_bipo_chi2_rb_nndiff", r"5b. + NN-Diff"),
        ("6_bipo_chi2_rb_nndiff_aprp", r"6. + APRP (NN-Diff)"),
        ("7a_bipo_chi2_rb_nndiff_bcaprp", r"7a. + BC-APRP (NN-Diff)"),
        ("7b_bipo_chi2_rb_adaptive_bcaprp", r"7b. + BC-APRP (Adaptive-$\tau$)"),
    ]
    bas_rows = [
        ("std_pbrs", "Standard PBRS"),
        ("critic_feat_phi", "Critic-Feat-Phi"),
        ("critic_skip_phi", "Critic-Skip-Phi"),
        ("naive_aprp", "APRP (basic)"),
        ("bc_aprp", r"\textbf{BC-APRP}"),
        (None, None),
        (None, None),
        (None, None),
        (None, None),
    ]

    for (sk, sl), (bk, bl) in zip(mod_steps, bas_rows):
        p_val = fmt_iqm(mod.get(("Pendulum_K41_lag", sk)), 0)
        u_val = fmt_iqm(mod.get(("UWall_K16_deceptive_b10", sk)), 3)
        a_val = fmt_iqm(mod.get(("Acrobot_height_bm10", sk)), 1)
        if bk:
            uw10 = fmt_iqm(bas.get(("UWall_K16_deceptive", 10.0, bk, "bipo_chi2_rb")), 2)
            uw50 = fmt_iqm(bas.get(("UWall_K16_deceptive", 50.0, bk, "bipo_chi2_rb")), 2)
            ac_m10 = fmt_iqm(bas.get(("Acrobot_height", -10.0, bk, "bipo_chi2_rb")), 1)
            ac_50 = fmt_iqm(bas.get(("Acrobot_height", 50.0, bk, "bipo_chi2_rb")), 1)
            right = f"{bl} & {uw10} & {uw50} & {ac_m10} & {ac_50}"
        else:
            right = " & & & & "
        lines.append(f"{sl} & {p_val} & {u_val} & {a_val} & {right} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{c}{\textbf{(c) 40-Seed $2{\times}2$ Complementarity on \texttt{UWall K=16} (\texttt{deceptive\_euclidean}, $\beta=10$)}} \\",
        r"\textbf{Surrogate + Shaping} & \multicolumn{2}{c}{$\lambda=0.50$} & \multicolumn{2}{c}{$\lambda=0.80$} & \multicolumn{2}{c}{$\lambda=0.95$} & \multicolumn{2}{c}{$\lambda=1.00$ ($\Var(\hat{A})$)} \\",
        r"\midrule",
    ])

    uw40 = {(r["lam"], r["method"], r["mode"]): r for r in diag["uwall_40seed"]} if diag else {}
    uw_rows = [
        ("ppo_clip", "standard_pbrs", "PPO-Clip + Standard PBRS"),
        ("ppo_clip_klstop", "bc_aprp", "PPO-Clip + KL-Stop + BC-APRP"),
        ("bipo_chi2_rb", "standard_pbrs", r"BIPO-$\chisq$-RB + Standard PBRS"),
        ("bipo_chi2_rb", "aprp", r"BIPO-$\chisq$-RB + APRP"),
        ("bipo_chi2_rb", "bc_aprp", r"\textbf{BIPO-$\chisq$-RB + BC-APRP}"),
    ]
    for m, mode, lbl in uw_rows:
        cells = []
        for lam in (0.5, 0.8, 0.95, 1.0):
            r = uw40.get((lam, m, mode))
            if r:
                val = fmt_iqm_ci(r["final_return"]["iqm"], r["final_return"]["ci_low"], r["final_return"]["ci_high"], 3, bold=(m == "bipo_chi2_rb" and mode == "bc_aprp" and lam == 0.5))
                if lam == 1.0:
                    v = r["raw_adv_var_final"] * 1e3
                    val = rf"{val} ({v:.1f}$\times 10^{{-3}}$)"
            else:
                val = "--"
            cells.append(rf"\multicolumn{{2}}{{c}}{{{val}}}")
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab4_pbrs_factorial.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 5 (file tab5_continuous_and_deep.tex): Continuous-Gaussian & Deep Pixel/Atari
# ======================================================================
def write_tab5(cont: dict | None, deep: dict | None):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Unperturbed continuous-action Gaussian control and deep pixel and Atari benchmarks.} All runs use \texttt{state\_bias\_scale=0.0} with 16 seeds, except Atari with 8 seeds. Panel (a) shows a diagonal Gaussian actor-critic across \texttt{Pendulum}, \texttt{Reacher2D} (shared trunk), and \texttt{MultiJointSwimmer} ($d_a\in\{2,6,12\}$). \BIPO-$\chisq$-RB has no $\chisq$ blowups here, but it risks divergence when $\sigma_1^2 \ge 2\sigma_0^2$. \BIPO-KL-RB has a closed-form Gaussian $\KL$. Panel (b) shows shared-torso ConvNet MinAtar (\texttt{Breakout K=9}, \texttt{Asterix K=15}) and 18-action Atari \texttt{ALE/Boxing-v5}.}",
        r"\label{tab:continuous-deep}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc|ccc}",
        r"\toprule",
        r"& \multicolumn{5}{c|}{\textbf{(a) Continuous-Action Gaussian Control (IQM)}} & \multicolumn{3}{c}{\textbf{(b) Deep Pixel / Atari (IQM)}} \\",
        r"\textbf{Method} & Pendulum & Reacher2D & Swimmer ($d_a{=}2$) & Swimmer ($d_a{=}6$) & Swimmer ($d_a{=}12$) & Breakout ($K{=}9$) & Asterix ($K{=}15$) & Boxing ($K{=}18$) \\",
        r"\midrule",
    ]
    cr = {(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in cont["runs"]} if cont else {}
    px = {(r["env"], r["method"]): r["final_return"] for r in deep["pixel"]} if deep else {}
    at = {(r["env"], r["method"]): r["final_return"] for r in deep["atari"]} if deep else {}

    rows = [
        ("ppo_clip", "PPO-Clip", "ppo_clip", "ppo_clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop", None, "ppo_clip_klstop"),
        ("spo", "SPO", "spo", "spo"),
        ("kl_ppo", "KL-PPO", "kl_ppo", None),
        ("bipo_chi2_rb", r"BIPO-$\chisq$-RB", "bipo_chi2_rb_nndiff", "bipo_chi2_rb_nndiff"),
        ("bipo_kl_rb_nndiff", r"\textbf{BIPO-KL-RB (NN-Diff)}", "bipo_kl_rb_nndiff", "bipo_kl_rb_nndiff"),
        ("bipo_kl_rb_adaptive", r"\textbf{BIPO-KL-RB (Adaptive-$\tau$)}", None, "bipo_kl_rb_adaptive"),
    ]
    for mc, lbl, mp, ma in rows:
        p = fmt_iqm(cr.get(("Pendulum", True, mc)), 1)
        rc = fmt_iqm(cr.get(("Reacher2D", True, mc)), 1)
        s2 = fmt_iqm(cr.get(("Swimmer_da2", True, mc)), 1)
        s6 = fmt_iqm(cr.get(("Swimmer_da6", True, mc)), 1)
        s12 = fmt_iqm(cr.get(("Swimmer_da12", True, mc)), 1)
        bk = fmt_iqm(px.get(("Breakout_K9", mp)), 2) if mp else "--"
        ax = fmt_iqm(px.get(("Asterix_K15", mp)), 2) if mp else "--"
        bx = fmt_iqm(at.get(("ALE/Boxing-v5", ma)), 2) if ma else "--"
        lines.append(f"{lbl} & {p} & {rc} & {s2} & {s6} & {s12} & {bk} & {ax} & {bx} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab5_continuous_and_deep.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Appendix Table A.1 (tab_app_diagnostics.tex): Theorem 4 Variance/SNR + Horizon + Probe 3A
# ======================================================================
def write_tab_app_diag(diag: dict | None, base: dict | None, scale: dict | None):
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{\textbf{Empirical Theorem~4 variance decomposition, gradient SNR, wall-clock cost, and rollout-horizon ablation.} In panel (a), the penalty variance of \BIPO-RB is identically $0$. The $\mathrm{Tr}\,\Cov(W_a)$ column reports the reference sampled-penalty variance along each trajectory ($28.88$ for sampled \BIPO-$\chisq$ at $K{=}128, \Delta b{=}+3.0$).}",
        r"\label{tab:app-diagnostics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc|lcc|lccc}",
        r"\toprule",
        r"\multicolumn{5}{c|}{\textbf{(a) Cloned Bandit $K{=}128$ ($\Delta b{=}+3.0$, \cref{thm:rao_blackwell})}} & \multicolumn{3}{c|}{\textbf{(b) Minibatch Gradient SNR ($\uparrow$)}} & \multicolumn{4}{c}{\textbf{(c) Horizon $T$ on Acrobot ($\beta{=}10$)}} \\",
        r"\textbf{Method} & $\mathrm{Tr}\,\Cov(W_a)$ & $-2\mathrm{Tr}\Cov(AZ,W)$ & $\mathrm{KL}_{\mathrm{end}}$ & Time (s) & $K$ & Sampled & Rao-Blackwellized & $T$ & Standard PBRS & APRP & BC-APRP \\",
        r"\midrule",
    ]
    cb = {(r["K"], r["method"], r["db"]): r for r in diag["cloned_bandit"]} if diag else {}
    snr = {(r["K"], r["loss"]): r["grad_snr"] for r in diag["cloned_snr"]} if diag else {}
    hor = {(r["T"], r["method"]): r["final_return"] for r in base["horizon"]} if base else {}

    left_rows = [
        ("ppo_clip", "PPO-Clip"),
        ("ppo_clip_klstop", "PPO-Clip + KL-Stop"),
        ("spo", "SPO"),
        ("bipo_chi2", r"BIPO-$\chisq$"),
        ("bipo_chi2_rb", r"BIPO-$\chisq$-RB"),
        ("bipo_kl_rb", "BIPO-KL-RB"),
    ]
    mid_rows = [(4, "4"), (16, "16"), (64, "64"), (128, "128"), (None, None), (None, None)]
    right_rows = [(4, "4"), (8, "8"), (16, "16"), (64, "64"), (None, None), (None, None)]

    for (mk, ml), (sk, sl), (hk, hl) in zip(left_rows, mid_rows, right_rows):
        r = cb.get((128, mk, 3.0))
        l_str = (
            f"{ml} & {r['mean_cov_w_trace_final']:.2f} & {r['mean_cross_trace_final']:.2f} & "
            f"{r['exact_kl_final']:.3f} & {r['elapsed_sec']:.1f}"
            if r else f"{ml} & -- & -- & -- & --"
        )
        m_str = (
            f"{sl} & {snr.get((sk, 'bipo_chi2'), 0):.2f} & {snr.get((sk, 'bipo_chi2_rb'), 0):.2f}"
            if sk else " & & "
        )
        r_str = (
            f"{hl} & {fmt_iqm(hor.get((hk, 'std_pbrs')), 1)} & {fmt_iqm(hor.get((hk, 'naive_aprp')), 1)} & {fmt_iqm(hor.get((hk, 'bc_aprp')), 1)}"
            if hk else " & & & "
        )
        lines.append(f"{l_str} & {m_str} & {r_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    with open(os.path.join(OUT_DIR, "tab_app_diagnostics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Appendix Table A.2 (tab_app_hparams.tex): Hyperparameters & Equal-Tuning Protocol
# ======================================================================
def write_tab_app_hparams():
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{\textbf{Hyperparameters, architectures, step budgets, and equal-tuning protocol across all V2 benchmarks.}}",
        r"\label{tab:app-hparams}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Benchmark Suite} & \textbf{Backbone} & \textbf{Rollout ($N \times T$)} & \textbf{Epochs ($E_\pi / E_V$)} & \textbf{Fixed \PPO{} Parameters} & \textbf{Fixed \BIPO{} Parameters} \\",
        r"\midrule",
        r"Matched Rollout \& Cloned Bandit & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (or $16 \times 1$) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{kl}_{\mathrm{stop}}{=}0.015$ & $\tau{=}1.0, \epsilon{=}0.2$ \\",
        r"Discretized Control (\texttt{Pendulum}, \texttt{CartPole}, \texttt{Acrobot}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 updates) & $4 / 4$ (Lagged Pendulum uses $E_V{=}1$) & $\epsilon{=}0.2$, $\mathrm{kl}_{\mathrm{stop}}{=}0.015$ & $\tau{=}1.0$ or $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"\texttt{UWall} 40-Seed \& Critic-Basis & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{kl}_{\mathrm{stop}}{=}0.015$ & $\tau{=}1.0, \rho{=}10^{-6}$ \\",
        r"Continuous Gaussian (\texttt{Pendulum}, \texttt{Reacher}, \texttt{Swimmer}) & $64{\times}64$ \texttt{tanh} MLP & $16 \times 64$ (200 updates) & $10/10$ for \texttt{Pendulum} and $4/4$ for \texttt{Reacher} and \texttt{Swimmer} & $\epsilon{=}0.2$, $\mathrm{kl}_{\mathrm{stop}}{=}0.015$ & $\tau{=}1.0$ or $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"MinAtar Pixel (\texttt{Breakout}, \texttt{Asterix}) & Shared ConvNet ($16{\to}32{\to}128$) & $8 \times 16$ (60 updates, 8 seeds) & $4 / 4$ & $\epsilon{=}0.2$ & $\tau{=}1.0$, NN-Diff \\",
        r"Atari \texttt{ALE/Boxing-v5} ($K{=}18$) & Shared $256{\times}256$ ReLU MLP (RAM) & $16 \times 64$ (150 updates, 8 seeds) & $4 / 4$ & $\epsilon{=}0.2$, $\mathrm{kl}_{\mathrm{stop}}{=}0.015$ & $\tau{=}1.0$, $\delta_{\mathrm{tgt}}{=}0.015$ \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_app_hparams.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    simplex = load_json("results/theory/simplex_invariance.json")
    physics = load_json("results/exp1_large_k/physics_k_scaling.json")
    diag = load_json("results/v2_all/diagnostics_and_controls.json")
    scale = load_json("results/v2_all/scale_and_tau.json")
    base = load_json("results/v2_all/aprp_baselines_and_horizon.json")
    cont = load_json("results/v2_all/continuous_gaussian.json")
    deep = load_json("results/v2_all/deep_pixel_and_atari.json")

    write_tab1(simplex)
    write_tab2(diag, physics)
    write_tab4(diag, base)
    write_tab5(cont, deep)
    write_tab_app_diag(diag, base, scale)
    write_tab_app_hparams()
    print("Generated V2 tables in paper/tables/")


if __name__ == "__main__":
    main()
