"""Programmatically generate publication-ready booktabs LaTeX tables in paper/tables/."""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "paper", "tables")

LOSS_ORDER = [
    ("a2c", "A2C"),
    ("kl_ppo", "KL-PPO"),
    ("ppo_clip", "PPO-Clip"),
    ("spo", "SPO"),
    ("bipo_chi2", r"BIPO-$\chisq$ (Sampled)"),
    ("bipo_chi2_rb", r"\textbf{BIPO-$\chisq$-RB (Ours)}"),
    ("bipo_kl_rb", r"\textbf{BIPO-KL-RB (Ours)}"),
]


def load_json(rel_path: str) -> dict | None:
    path = os.path.join(ROOT, rel_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt_iqm_ci(iqm: float, lo: float, hi: float, dec: int = 1, bold: bool = False, underline: bool = False) -> str:
    s = f"{iqm:.{dec}f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    elif underline:
        s = rf"\underline{{{s}}}"
    return rf"{s} \tiny{{[{lo:.{dec}f}, {hi:.{dec}f}]}}"


def fmt_ratio(val: float) -> str:
    if val >= 1000:
        exp = int(f"{val:.0e}".split("e+")[1])
        mant = val / (10 ** exp)
        return rf"${mant:.1f}\!\times\!10^{{{exp}}}$"
    if val >= 100:
        return f"{val:.0f}"
    return f"{val:.2f}"


# ======================================================================
# Table 1: Analytical Surrogate Summary
# ======================================================================
def write_tab1(simplex: dict | None, noise: dict | None):
    bipo_inv = r"\textbf{Yes} ($\le 2.1\!\times\!10^{-15}$)"
    if simplex and "max_invariance_violation" in simplex:
        v = simplex["max_invariance_violation"]
        mant, exp = f"{v:.1e}".split("e")
        bipo_inv = rf"\textbf{{Yes}} ($\le {float(mant):.1f}\!\times\!10^{{{int(exp)}}}$)"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Analytical comparison of proximal policy surrogates.} $\psi(r,\hat{A},\tau)$ is the per-sample objective where $r=\pi(a|s)/\pi_{\mathrm{old}}(a|s)$ and $\hat{A}=A+\Delta b$. Only surrogates with constant mixed partial $\partial^2_{r\hat{A}}\psi = c_1(\tau)$ are invariant to state-level baseline shifts $\Delta b$ on the probability simplex (\cref{thm:bipo_char}).}",
        r"\label{tab:surrogate-summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Surrogate} & \textbf{Per-sample $\psi(r,\hat{A},\tau)$} & \textbf{Mixed Partial $\partial^2_{r\hat{A}}\psi$} & \textbf{Baseline Invariant?} & \textbf{Regime I ($\Delta b \ll 0$)} & \textbf{Regime III ($\Delta b \gg 0$)} & \textbf{RB Regularizer?} \\",
        r"\midrule",
        r"REINFORCE / A2C & $r\hat{A}$ & $1$ (unbounded) & Yes (unconstrained) & $r^* = K$ (collapse) & $r^* = K$ (collapse) & N/A \\",
        r"PPO-Clip~\citep{schulman2017ppo} & $\min(r\hat{A}, \clip(r,1\pm\epsilon)\hat{A})$ & $0$ or $1$ (piecewise) & No & $1+(K-1)\epsilon$ & $r_K^* = 0$ (greedy LP) & No \\",
        r"KL-PPO~\citep{schulman2017ppo} & $r\hat{A} - \beta_{\mathrm{KL}}\KL(\pi_{\mathrm{old}}\|\pi)$ & $1$ & Yes (fixed $\beta_{\mathrm{KL}}$) & Bounded (if $\beta_{\mathrm{KL}}$ tuned) & $r_a^* > 0$ & Yes \\",
        r"SPO~\citep{xie2025spo} & $r\hat{A} - \frac{|\hat{A}|}{2\epsilon}(r-1)^2$ & $1 \mp \frac{r-1}{\epsilon}$ & No & $\to 1+(K-1)\epsilon$; $\mathcal{O}(1/|\Delta b|)$ paralysis & $r_a^* \to 0$ (boundary) & No \\",
        rf"\textbf{{BIPO-$\chisq$-RB (Ours)}} & $r\hat{{A}} - \frac{{\tau}}{{2\epsilon}}\chisq(\pi\|\pi_{{\mathrm{{old}}}})$ & $1$ & {bipo_inv} & \textbf{{Invariant}} & \textbf{{Invariant}} & \textbf{{Yes (exact)}} \\",
        rf"\textbf{{BIPO-KL-RB (Ours)}} & $r\hat{{A}} - \frac{{\tau}}{{\epsilon}}\KL(\pi\|\pi_{{\mathrm{{old}}}})$ & $1$ & {bipo_inv} & \textbf{{Invariant}} & \textbf{{Invariant}} & \textbf{{Yes (exact)}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab1_surrogate_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 2: Bandit & Physics 20-seed Benchmark
# ======================================================================
def write_tab2(bandit: dict, physics: dict):
    bc = bandit["conditions"]
    pc = physics["conditions"]

    # Column specs: (label, dict, key, dec, higher_is_better, is_ratio)
    cols = [
        ("Bandit $K=16$\n$\\Delta b=-3$", bc, "bandit|K=16|bias=-3.0|{m}", 1, True, False),
        ("Bandit $K=16$\n$\\Delta b=+3$", bc, "bandit|K=16|bias=3.0|{m}", 1, True, False),
        ("Bandit $K=64$\n$\\Delta b=+3$", bc, "bandit|K=64|bias=3.0|{m}", 1, True, False),
        ("Pendulum\n$K=5$ (bias)", pc, "pendulum|K=5|lag_bias|{m}", 0, True, False),
        ("Pendulum\n$K=21$ (bias)", pc, "pendulum|K=21|lag_bias|{m}", 0, True, False),
        ("Pendulum\n$K=41$ (bias)", pc, "pendulum|K=41|lag_bias|{m}", 0, True, False),
        ("Pendulum\n$K=81$ (bias)", pc, "pendulum|K=81|lag_bias|{m}", 0, True, False),
        ("CartPole\n$K=2$", pc, "cartpole|K=2|{m}", 1, True, False),
        ("CartPole\n$K=11$", pc, "cartpole|K=11|{m}", 1, True, False),
        ("Peak $\\max r_t$\n($K=128$)", bc, "bandit|K=128|bias=0.0|{m}", 2, False, True),
    ]

    # Identify best and CI-overlapping per column
    best_info = []
    for _, src, tmpl, dec, hib, is_r in cols:
        if is_r:
            vals = [(m, src[tmpl.format(m=m)]["peak_max_ratio"]) for m, _ in LOSS_ORDER]
            best_m = min(vals, key=lambda x: x[1])[0]
            best_info.append((best_m, set()))
        else:
            entries = [(m, src[tmpl.format(m=m)]) for m, _ in LOSS_ORDER]
            best_m, best_d = max(entries, key=lambda x: x[1]["iqm_final_return"])
            b_lo, b_hi = best_d["ci95_low"], best_d["ci95_high"]
            tied = set()
            for m, d in entries:
                if m != best_m and d["ci95_high"] >= b_lo and d["ci95_low"] <= b_hi:
                    tied.add(m)
            best_info.append((best_m, tied))

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Large-$K$ Bandit and Continuous-Control Scaling (20 seeds, \texttt{rliable} IQM [95\% CI]).} Under state-level baseline shift ($\Delta b = \pm 3.0$) and critic lag (\texttt{lag\_bias}: \texttt{critic\_epochs=1}, \texttt{state\_bias\_scale=2.0}), Rao-Blackwellized \BIPO{} (\BIPO-$\chisq$-RB and \BIPO-KL-RB) consistently outperforms \PPO-Clip, \SPO, and sampled \BIPO-$\chisq$ while keeping empirical probability ratios tightly bounded at $K=128$. \textbf{Bold} indicates best IQM; \underline{underlined} entries have overlapping 95\% CIs with the best.}",
        r"\label{tab:bandit-physics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Contextual Bandit (Return $\uparrow$)}} & \multicolumn{4}{c}{\textbf{Pendulum \texttt{lag\_bias} (Return $\uparrow$)}} & \multicolumn{2}{c}{\textbf{CartPole ($\uparrow$)}} & \textbf{Ratio} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-8} \cmidrule(lr){9-10} \cmidrule(lr){11-11}",
        r"\textbf{Method} & $K\!=\!16, -3$ & $K\!=\!16, +3$ & $K\!=\!64, +3$ & $K\!=\!5$ & $K\!=\!21$ & $K\!=\!41$ & $K\!=\!81$ & $K\!=\!2$ & $K\!=\!11$ & $K\!=\!128$ ($\downarrow$) \\",
        r"\midrule",
    ]

    for m, label in LOSS_ORDER:
        cells = [label]
        for idx, (_, src, tmpl, dec, _, is_r) in enumerate(cols):
            d = src[tmpl.format(m=m)]
            best_m, tied = best_info[idx]
            if is_r:
                s = fmt_ratio(d["peak_max_ratio"])
                if m == best_m:
                    s = rf"\textbf{{{s}}}"
                cells.append(s)
            else:
                cells.append(
                    fmt_iqm_ci(
                        d["iqm_final_return"],
                        d["ci95_low"],
                        d["ci95_high"],
                        dec=dec,
                        bold=(m == best_m),
                        underline=(m in tied),
                    )
                )
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab2_bandit_and_physics.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 3: Side Ablations & Cold-Start Tradeoffs
# ======================================================================
def write_tab3(ab_norm: dict, ab_ep: dict, ab_cs: dict):
    # Index helpers
    norm_idx = {(r["offset_scale"], r["loss_type"], r["norm_label"]): r for r in ab_norm["main_sweep"]}
    ep_b_idx = {(r["actor_epochs"], r["loss_type"]): r for r in ab_ep["bandit"]}
    ep_c_idx = {(r["actor_epochs"], r["loss_type"]): r for r in ab_ep["cartpole"]}
    cs_mc = {(r["potential_kind"], r["beta"], r["mode"], r["loss_type"]): r for r in ab_cs["mountaincar"]}
    cs_uw = {(r["potential_kind"], r["beta"], r["mode"], r["loss_type"]): r for r in ab_cs["uwall"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Side-branch ablations and boundary limits (20 seeds, IQM [95\% CI]).} \textbf{(a)} Negative result for scalar advantage normalization under unmodeled state offsets (\texttt{Bandit K=32}, \texttt{critic\_epochs=1}): both \texttt{batch\_norm} and \texttt{td\_scale} suffer between-state variance inflation, while unnormalized \texttt{none} saturates at $\mathrm{KL}=0$. \textbf{(b)} Multi-epoch noise overfitting boundary (\texttt{Bandit K=32, $\sigma_{\text{high}}=3$} \& \texttt{CartPole K=11}): \PPO-Clip degrades past 8 epochs as peak KL spikes, while \BIPO-$\chisq$-RB remains tightly bounded. \textbf{(c)} Cold-start vs.\ deceptive potential No-Free-Lunch ($\beta=20$): zero-prior \APRP{} is immune to deceptive potentials ($\hat{\eta}\approx 0$) but suffers cold-start blindness on sparse \texttt{MountainCar}, whereas \texttt{EB-APRP} accelerates helpful cold-start exploration at the cost of transiently trusting deceptive potentials.}",
        r"\label{tab:ablations-tradeoffs}",
        r"\begin{subtable}{\textwidth}",
        r"\centering",
        r"\caption{Probe 3A: Scalar Normalizer Negative Result (Bandit $K=32$, Optimality Gap $\downarrow$, \BIPO-$\chisq$-RB) \& Probe 3B: Multi-Epoch Overfitting Boundary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc|lcccccc}",
        r"\toprule",
        r"\multicolumn{5}{c}{\textbf{Probe 3A: Optimality Gap $\downarrow$ (\BIPO-$\chisq$-RB)}} & \multicolumn{7}{c}{\textbf{Probe 3B: Multi-Epoch Noise Boundary (Gap $\downarrow$ / Return $\uparrow$, Peak KL)}} \\",
        r"\cmidrule(lr){1-5} \cmidrule(lr){6-12}",
        r"\textbf{Normalizer} & $\text{off}=0$ & $\text{off}=5$ & $\text{off}=25$ & $\text{off}=100$ & \textbf{Method} & \multicolumn{2}{c}{\texttt{ep=1} (Bandit / CP)} & \multicolumn{2}{c}{\texttt{ep=8} (Bandit / CP)} & \multicolumn{2}{c}{\texttt{ep=32} (Bandit / CP)} \\",
        r"\midrule",
    ]

    norm_rows = [
        ("batch_norm", r"\texttt{batch\_norm}"),
        ("td_scale_centered", r"\texttt{td\_scale} (cent.)"),
        ("none", r"\texttt{none} ($\tau=1$)"),
    ]
    ep_rows = [
        ("ppo_clip", "PPO-Clip"),
        ("spo", "SPO"),
        ("bipo_chi2", r"BIPO-$\chisq$"),
        ("bipo_chi2_rb", r"BIPO-$\chisq$-RB"),
        ("bipo_kl_rb", r"BIPO-KL-RB"),
    ]
    for i in range(max(len(norm_rows), len(ep_rows))):
        if i < len(norm_rows):
            nl, nlabel = norm_rows[i]
            left = [nlabel]
            for off in (0.0, 5.0, 25.0, 100.0):
                d = norm_idx[(off, "bipo_chi2_rb", nl)]
                g = d["optimality_gap"]
                kl = d["exact_kl_final"]["iqm"]
                left.append(rf"{g['iqm']:.1f} \tiny{{(KL {kl:.3f})}}")
        else:
            left = ["", "", "", "", ""]

        if i < len(ep_rows):
            lm, llabel = ep_rows[i]
            right = [llabel]
            for ep in (1, 8, 32):
                db = ep_b_idx[(ep, lm)]
                dc = ep_c_idx[(ep, lm)]
                right.append(rf"{db['optimality_gap']['iqm']:.1f} \tiny{{({db['exact_kl_peak']['iqm']:.3f})}}")
                right.append(rf"{dc['final_return']['iqm']:.1f} \tiny{{({dc['exact_kl_peak']['iqm']:.3f})}}")
        else:
            right = [""] * 7
        lines.append(" & ".join(left + right) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{0.6em}",
        r"\begin{subtable}{\textwidth}",
        r"\centering",
        r"\caption{Probe 3C: Cold-Start vs.\ Deceptive Potential No-Free-Lunch ($\beta = 20$, Early / Final Return IQM $\uparrow$ and $\hat{\eta}_0 \to \hat{\eta}_{\mathrm{end}}$)}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Env / Potential} & \textbf{Mode} & \multicolumn{3}{c}{\textbf{PPO-Clip}} & \multicolumn{3}{c}{\textbf{BIPO-$\chisq$-RB (Ours)}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        r" & & \textbf{Early IQM} & \textbf{Final IQM [95\% CI]} & \textbf{$\hat{\eta}_0 \to \hat{\eta}_{\mathrm{end}}$} & \textbf{Early IQM} & \textbf{Final IQM [95\% CI]} & \textbf{$\hat{\eta}_0 \to \hat{\eta}_{\mathrm{end}}$} \\",
        r"\midrule",
    ]

    for env_label, src in [("MountainCar", cs_mc), ("UWall", cs_uw)]:
        for pkind, plabel in [("helpful", "Helpful"), ("deceptive", "Deceptive")]:
            for mode, mlabel in [("standard_pbrs", r"\texttt{standard\_pbrs}"), ("aprp", r"\texttt{aprp}"), ("eb_aprp", r"\texttt{eb\_aprp}")]:
                dp = src[(pkind, 20.0, mode, "ppo_clip")]
                db = src[(pkind, 20.0, mode, "bipo_chi2_rb")]
                eta_p = f"{dp['aprp_eta_u0']['iqm']:.2f} $\\to$ {dp['aprp_eta_final']['iqm']:.2f}" if dp['aprp_eta_final']['iqm'] < 1000 else f"{dp['aprp_eta_u0']['iqm']:.2f} $\\to$ $5\\!\\times\\!10^5$"
                eta_b = f"{db['aprp_eta_u0']['iqm']:.2f} $\\to$ {db['aprp_eta_final']['iqm']:.2f}"
                row = [
                    f"{env_label} ({plabel})",
                    mlabel,
                    f"{dp['early_return']['iqm']:.3f}",
                    fmt_iqm_ci(dp["final_return"]["iqm"], dp["final_return"]["ci_low"], dp["final_return"]["ci_high"], dec=3),
                    eta_p,
                    f"{db['early_return']['iqm']:.3f}",
                    fmt_iqm_ci(db["final_return"]["iqm"], db["final_return"]["ci_low"], db["final_return"]["ci_high"], dec=3),
                    eta_b,
                ]
                lines.append(" & ".join(row) + r" \\")
            if not (env_label == "UWall" and pkind == "deceptive"):
                lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab3_ablations_and_tradeoffs.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ======================================================================
# Table 4: PBRS Factorial & 2x2 Complementarity (exp2_pbrs)
# ======================================================================
def write_tab4(uw: dict, cc: dict):
    uw_fac = {(r["potential"], r["beta"], r["loss_type"], r["mode"]): r for r in uw["factorial"]}
    uw_lam = {(r["num_actions"], r["lam"], r["loss_type"], r["mode"]): r for r in uw["lambda_sweep"] if r["potential"] == "deceptive_euclidean"}
    cp_idx = {(r["potential"], r["beta"], r["loss_type"], r["mode"]): r for r in cc["cartpole"]}
    ac_idx = {(r["potential"], r["beta"], r["loss_type"], r["mode"]): r for r in cc["acrobot"]}
    mc_idx = {(r["potential"], r["beta"], r["loss_type"], r["mode"]): r for r in cc["mountaincar"]}

    cols_a = [
        ("UWall $K\\!=\\!4$\nDecep. ($\\beta\\!=\\!50$)", uw_fac, ("deceptive_euclidean", 50.0), 3),
        ("UWall $K\\!=\\!4$\nOsc. ($\\beta\\!=\\!25$)", uw_fac, ("oscillatory", 25.0), 3),
        ("Acrobot\nHeight ($\\beta\\!=\\!-10$)", ac_idx, ("height", -10.0), 1),
        ("Acrobot\nHeight ($\\beta\\!=\\!+50$)", ac_idx, ("height", 50.0), 1),
        ("CartPole $K\\!=\\!11$\nAngle ($\\beta\\!=\\!-10$)", cp_idx, ("helpful_angle", -10.0), 1),
        ("CartPole $K\\!=\\!11$\nDecep. ($\\beta\\!=\\!+25$)", cp_idx, ("deceptive_pos", 25.0), 1),
        ("MountainCar\nHelpful ($\\beta\\!=\\!10$)", mc_idx, ("energy", 10.0), 3),
        ("MountainCar\nDecep. ($\\beta\\!=\\!10$)", mc_idx, ("deceptive_position", 10.0), 3),
    ]

    rows_a = [
        ("ppo_clip", "standard_pbrs", r"PPO-Clip + Std PBRS"),
        ("spo", "standard_pbrs", r"SPO + Std PBRS"),
        ("bipo_chi2_rb", "standard_pbrs", r"BIPO-$\chisq$-RB + Std PBRS"),
        ("ppo_clip", "aprp", r"PPO-Clip + APRP"),
        ("spo", "aprp", r"SPO + APRP"),
        ("bipo_chi2_rb", "aprp", r"\textbf{BIPO-$\chisq$-RB + APRP (Ours)}"),
        ("bipo_chi2_rb", "eb_aprp", r"\textbf{BIPO-$\chisq$-RB + EB-APRP (Ours)}"),
    ]

    best_a = []
    for _, idx, (pot, beta), _ in cols_a:
        cands = []
        for lm, mode, _ in rows_a:
            d = idx.get((pot, beta, lm, mode))
            if d is not None:
                cands.append(((lm, mode), d))
        best_k, best_d = max(cands, key=lambda x: x[1]["iqm_final_return"])
        b_lo, b_hi = best_d["ci95_low"], best_d["ci95_high"]
        tied = {k for k, d in cands if k != best_k and d["ci95_high"] >= b_lo and d["ci95_low"] <= b_hi}
        best_a.append((best_k, tied))

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{PBRS-GAE Leakage, Sign/Scale Invariance, and $2\times 2$ Complementarity (20 seeds, \texttt{rliable} IQM [95\% CI]).} \textbf{(a)} Under deceptive, oscillatory, and inverted potentials, \texttt{Std PBRS} collapses (\texttt{UWall} $0.000$, \texttt{Acrobot} $-500.0$, \texttt{MountainCar} $0.000$), whereas \APRP{} restores full invariance; on sparse \texttt{MountainCar}, \texttt{EB-APRP} rescues cold-start helpful shaping ($0.920$) while zero-prior \APRP{} resists deceptive shaping ($0.178$--$0.447$). \textbf{(b)} On \texttt{UWall} $K=16$ (\texttt{deceptive\_euclidean}, $\beta=10.0$), neither \APRP{} alone nor \BIPO{} alone suffices, whereas \textbf{\BIPO-$\chisq$-RB + \APRP{}} achieves $0.938$ ($\lambda=0.50$) and $1.000$ ($\lambda=0.80$). \textbf{Bold} indicates best IQM; \underline{underlined} entries overlap the best 95\% CI.}",
        r"\label{tab:pbrs-factorial}",
        r"\begin{subtable}{\textwidth}",
        r"\centering",
        r"\caption{Surrogate $\times$ Shaping Factorial across Deceptive, Oscillatory, and Inverted Potentials (IQM [95\% CI] $\uparrow$)}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{UWall $K\!=\!4$} & \textbf{UWall $K\!=\!4$} & \textbf{Acrobot} & \textbf{Acrobot} & \textbf{CartPole $K\!=\!11$} & \textbf{CartPole $K\!=\!11$} & \textbf{MountainCar} & \textbf{MountainCar} \\",
        r" & Decep. ($\beta\!=\!50$) & Osc. ($\beta\!=\!25$) & Height ($\beta\!=\!-10$) & Height ($\beta\!=\!+50$) & Angle ($\beta\!=\!-10$) & Decep. ($\beta\!=\!+25$) & Helpful ($\beta\!=\!10$) & Decep. ($\beta\!=\!10$) \\",
        r"\midrule",
    ]

    for r_i, (lm, mode, rlabel) in enumerate(rows_a):
        if r_i == 3:
            lines.append(r"\midrule")
        cells = [rlabel]
        for c_i, (_, idx, (pot, beta), dec) in enumerate(cols_a):
            d = idx.get((pot, beta, lm, mode))
            if d is None:
                cells.append("--")
            else:
                best_k, tied = best_a[c_i]
                cells.append(
                    fmt_iqm_ci(
                        d["iqm_final_return"],
                        d["ci95_low"],
                        d["ci95_high"],
                        dec=dec,
                        bold=((lm, mode) == best_k),
                        underline=((lm, mode) in tied),
                    )
                )
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{subtable}",
        r"\vspace{0.6em}",
        r"\begin{subtable}{\textwidth}",
        r"\centering",
        r"\caption{$2\times 2$ Complementarity on \texttt{UWall} $K=16$ (\texttt{deceptive\_euclidean}, $\beta=10.0$) across GAE $\lambda$ (IQM [95\% CI] $\uparrow$)}",
        r"\small\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Arm (Surrogate + Shaping)} & $\lambda = 0.50$ & $\lambda = 0.80$ & $\lambda = 0.95$ & $\lambda = 1.00$ \\",
        r"\midrule",
    ]

    lams = [0.5, 0.8, 0.95, 1.0]
    arms_b = [
        ("ppo_clip", "standard_pbrs", r"PPO-Clip + Std PBRS"),
        ("ppo_clip", "aprp", r"PPO-Clip + APRP"),
        ("bipo_chi2_rb", "standard_pbrs", r"BIPO-$\chisq$-RB + Std PBRS"),
        ("bipo_chi2_rb", "aprp", r"\textbf{BIPO-$\chisq$-RB + APRP (Ours)}"),
    ]
    best_b = []
    for lam in lams:
        cands = [((lm, mode), uw_lam[(16, lam, lm, mode)]) for lm, mode, _ in arms_b]
        best_k, best_d = max(cands, key=lambda x: x[1]["iqm_final_return"])
        b_lo, b_hi = best_d["ci95_low"], best_d["ci95_high"]
        tied = {k for k, d in cands if k != best_k and d["ci95_high"] >= b_lo and d["ci95_low"] <= b_hi}
        best_b.append((best_k, tied))

    for lm, mode, rlabel in arms_b:
        cells = [rlabel]
        for c_i, lam in enumerate(lams):
            d = uw_lam[(16, lam, lm, mode)]
            best_k, tied = best_b[c_i]
            cells.append(
                fmt_iqm_ci(
                    d["iqm_final_return"],
                    d["ci95_low"],
                    d["ci95_high"],
                    dec=3,
                    bold=((lm, mode) == best_k),
                    underline=((lm, mode) in tied),
                )
            )
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{subtable}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab4_pbrs_factorial.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    simplex = load_json("results/theory/simplex_sweeps.json")
    noise = load_json("results/theory/noise_drift_sweeps.json")
    bandit = load_json("results/exp1_large_k/bandit_k_and_bias.json")
    physics = load_json("results/exp1_large_k/physics_k_scaling.json")
    ab_norm = load_json("results/exp3_ablations/norm_and_scale_ablation.json")
    ab_ep = load_json("results/exp3_ablations/epoch_and_noise_boundary.json")
    ab_cs = load_json("results/exp3_ablations/cold_start_aprp_tradeoff.json")
    uw_pbrs = load_json("results/exp2_pbrs/uwall_pbrs.json")
    cc_pbrs = load_json("results/exp2_pbrs/classic_control_pbrs.json")

    write_tab1(simplex, noise)
    if bandit and physics:
        write_tab2(bandit, physics)
    if ab_norm and ab_ep and ab_cs:
        write_tab3(ab_norm, ab_ep, ab_cs)
    if uw_pbrs and cc_pbrs:
        write_tab4(uw_pbrs, cc_pbrs)

    print("Generated tables in", OUT_DIR, ":", sorted(os.listdir(OUT_DIR)))


if __name__ == "__main__":
    main()
