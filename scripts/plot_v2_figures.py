"""Generate main-body figures fig3..fig6 (vector PDFs in paper/figures/ and 200-DPI PNGs in results/fig_previews/)."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_DIR = os.path.join(ROOT, "paper", "figures")
PNG_DIR = os.path.join(ROOT, "results", "fig_previews")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(PNG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C = {
    "ppo_clip": "#D55E00",
    "ppo_clip_klstop": "#A63603",
    "spo": "#E69F00",
    "kl_ppo": "#CC79A7",
    "bppo": "#8C564B",
    "btrpo": "#7F7F7F",
    "bipo_chi2": "#56B4E9",
    "bipo_chi2_sampled": "#56B4E9",
    "bipo_chi2_rb": "#0072B2",
    "bipo_chi2_rb_adaptive": "#0072B2",
    "bipo_kl_rb": "#009E73",
    "bipo_kl_rb_nndiff": "#009E73",
    "bipo_kl_rb_adaptive": "#1B7837",
    "bipo_chi2_rb_nndiff": "#0072B2",
    "equipo": "#111111",
}

LBL = {
    "ppo_clip": "PPO-Clip",
    "ppo_clip_klstop": "PPO-Clip+KL-Stop",
    "spo": "SPO",
    "kl_ppo": "KL-PPO",
    "bppo": "BPPO",
    "btrpo": "BTRPO",
    "bipo_chi2": r"BIPO-$\chi^2$ (Sampled)",
    "bipo_chi2_sampled": r"BIPO-$\chi^2$ (Sampled)",
    "bipo_chi2_rb": r"BIPO-$\chi^2$-RB",
    "bipo_chi2_rb_adaptive": r"BIPO-$\chi^2$-RB",
    "bipo_kl_rb": "BIPO-KL-RB",
    "bipo_kl_rb_nndiff": "BIPO-KL-RB (NN-Diff)",
    "bipo_kl_rb_adaptive": r"BIPO-KL-RB (Adap.-$\tau$)",
    "bipo_chi2_rb_nndiff": r"BIPO-$\chi^2$-RB (NN-Diff)",
    "equipo": "EQUIPO (Ours)",
}


def load_json(rel: str) -> dict:
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def save_fig(fig, stem: str):
    fig.savefig(os.path.join(PDF_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(PNG_DIR, f"{stem}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 3: Matched-Rollout Drift, Bandit K=64 Return, & Cloned-Action Bandit
# ----------------------------------------------------------------------
def make_fig3():
    pc = load_json("results/v4_revised/proof_checks.json")
    lc = load_json("results/v4_revised/local_core_suite.json")
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")

    mr_inf = {(r["method"], r["db"]): r["cos_sim"] for r in pc["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    cs_rows = {(r["method"], r["db"]): r["final_return"] for r in lc["exact_shift_invariance_bandit"] if r["regime"] == "const_shift"}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.55), constrained_layout=True)

    dbs = [-5.0, -2.0, 0.0, 2.0, 5.0]
    for m, ls in [("ppo_clip", ":"), ("spo", "-"), ("bppo", "-"), ("btrpo", "--"), ("bipo_chi2_rb", "-."), ("equipo", "-")]:
        ys = [1.0 if db == 0.0 else mr_inf[(m, db)] for db in dbs]
        lw = 2.2 if m == "equipo" else 1.4
        axes[0].plot(dbs, ys, marker="o", ms=3.8, lw=lw, ls=ls, color=C[m], label=LBL[m])
    axes[0].set_title(r"(a) Matched Rollout Cosine ($B=\infty$)")
    axes[0].set_xlabel(r"Baseline shift $\Delta b$")
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.3)

    dbs_c = [-5.0, 0.0, 5.0]
    for m, lbl, col in [("ppo_clip_uncentered", "PPO-Clip (Uncentered)", C["ppo_clip"]), ("equipo", "EQUIPO (Ours)", C["equipo"])]:
        iqm = [cs_rows[(m, db)]["iqm"] for db in dbs_c]
        lo = [cs_rows[(m, db)]["ci_low"] for db in dbs_c]
        hi = [cs_rows[(m, db)]["ci_high"] for db in dbs_c]
        lw = 2.2 if m == "equipo" else 1.6
        axes[1].plot(dbs_c, iqm, marker="s", ms=4.5, lw=lw, color=col, label=lbl)
        axes[1].fill_between(dbs_c, lo, hi, color=col, alpha=0.14)
    axes[1].set_title(r"(b) Bandit K=64 Constant Shift (20 seeds)")
    axes[1].set_xlabel(r"Constant shift $b_0$")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].set_ylim(15.0, 46.5)
    axes[1].legend(loc="lower center", frameon=True, framealpha=0.88, fontsize=6.8)

    Ks = [4, 16, 64, 128]
    for m in ["ppo_clip", "ppo_clip_klstop", "spo", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]:
        iqm = [cb[(K, m, 3.0)]["optimality_gap"]["iqm"] for K in Ks]
        lo = [cb[(K, m, 3.0)]["optimality_gap"]["ci_low"] for K in Ks]
        hi = [cb[(K, m, 3.0)]["optimality_gap"]["ci_high"] for K in Ks]
        axes[2].plot(Ks, iqm, marker="^", ms=4, color=C[m], label=LBL[m])
        axes[2].fill_between(Ks, lo, hi, color=C[m], alpha=0.12)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(Ks)
    axes[2].set_xticklabels([str(k) for k in Ks])
    axes[2].set_title(r"(c) Cloned-Action Bandit Gap ($\Delta b=+3.0$)")
    axes[2].set_xlabel(r"Action cardinality $K$")
    axes[2].set_ylabel(r"Optimality gap ($\downarrow$)")
    axes[2].legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.5)

    save_fig(fig, "fig3_bandit_k_and_bias")


# ----------------------------------------------------------------------
# Fig 4: DiscretizedPendulum K-Scaling, tau Sensitivity, & Reward Scale
# ----------------------------------------------------------------------
def make_fig4():
    phys = load_json("results/exp1_large_k/physics_k_scaling.json")["conditions"]
    d1 = load_json("results/v2_all/scale_and_tau.json")
    sa = load_json("results/v3_final/suite_a_diagnostics_and_discrete.json")
    seq = load_json("results/v3_final/suite_equipo.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.55), constrained_layout=True)

    Ks = [5, 11, 21, 41, 81]
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    for m in ["ppo_clip", "spo", "bipo_chi2_rb", "bipo_kl_rb"]:
        iqm = [phys[f"pendulum|K={K}|lag_bias|{m}"]["iqm_final_return"] for K in Ks]
        lo = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_low"] for K in Ks]
        hi = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_high"] for K in Ks]
        axes[0].plot(Ks, iqm, marker="o", ms=4, color=C[m], label=LBL[m])
        axes[0].fill_between(Ks, lo, hi, color=C[m], alpha=0.10)
    for m in ["bppo", "btrpo", "equipo"]:
        iqm = [dc_e[(K, "lag_bias", m)]["iqm"] for K in Ks]
        lo = [dc_e[(K, "lag_bias", m)]["ci_low"] for K in Ks]
        hi = [dc_e[(K, "lag_bias", m)]["ci_high"] for K in Ks]
        lw = 2.2 if m == "equipo" else 1.4
        axes[0].plot(Ks, iqm, marker="s", ms=4, lw=lw, color=C[m], label=LBL[m])
        axes[0].fill_between(Ks, lo, hi, color=C[m], alpha=0.10)
    axes[0].set_title(r"(a) Lagged Pendulum vs. $K$")
    axes[0].set_xlabel(r"Torque bins $K$")
    axes[0].set_ylabel("Final return (IQM)")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.2, ncol=2)

    lc = load_json("results/v4_revised/local_core_suite.json")
    ab = {(r["task"], r["variant"]): r["final_return"] for r in lc["equipo_one_at_a_time_ablation"]}
    variants = [
        ("full_equipo", "EQUIPO"),
        ("ppo_clip_ret_rms", "PPO+RetRMS"),
        ("kl_ppo_adaptive_ret_rms", "KL-PPO+RMS"),
        ("swap_db_to_kl", r"Swap $D_B{\to}$KL"),
        ("fix_tau_1", r"Fix $\tau{=}1$"),
        ("remove_return_rms", "No Ret-RMS"),
    ]
    x_ab = np.arange(len(variants))
    w_ab = 0.36
    p_vals = [ab[("Pendulum_shared", v)]["iqm"] for v, _ in variants]
    s_vals = [ab[("Swimmer_da12", v)]["iqm"] for v, _ in variants]
    ax_p = axes[1]
    ax_s = ax_p.twinx()
    ax_s.spines["right"].set_visible(True)
    ax_p.bar(x_ab - w_ab / 2, p_vals, width=w_ab, color=C["bipo_chi2_rb"], alpha=0.88, label="Pendulum (left)")
    ax_s.bar(x_ab + w_ab / 2, s_vals, width=w_ab, color=C["bipo_kl_rb"], alpha=0.88, label="Swimmer (right)")
    ax_p.set_xticks(x_ab)
    ax_p.set_xticklabels([lbl for _, lbl in variants], rotation=24, ha="right", fontsize=7.0)
    ax_p.set_title(r"(b) 1-at-a-Time Ablation (20 seeds)")
    ax_p.set_ylabel("Pendulum return", color=C["bipo_chi2_rb"])
    ax_s.set_ylabel(r"Swimmer $d_a{=}12$ return", color=C["bipo_kl_rb"])
    h1, l1 = ax_p.get_legend_handles_labels()
    h2, l2 = ax_s.get_legend_handles_labels()
    ax_p.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.88, fontsize=6.3)

    rs_a = {(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]}
    rs_e = {(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}
    rs = {**rs_a, **rs_e}
    cs = [0.01, 1.0, 100.0]
    x = np.arange(len(cs))
    w = 0.16
    methods = [
        ("ppo_clip_klstop_unscaled", "PPO+KL-Stop", C["ppo_clip_klstop"]),
        ("bipo_chi2_rb_none_tau1", r"BIPO-RB ($\tau{=}1$)", C["bipo_chi2"]),
        ("bppo", "BPPO", C["bppo"]),
        ("btrpo", "BTRPO", C["btrpo"]),
        ("equipo", "EQUIPO (Ours)", C["equipo"]),
    ]
    for i, (mk, ml, col) in enumerate(methods):
        vals = [rs[(c, mk)]["iqm"] for c in cs]
        axes[2].bar(x + (i - 2.0) * w, vals, width=w, color=col, label=ml, alpha=0.92)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r"$c=0.01$", r"$c=1.0$", r"$c=100$"])
    axes[2].set_title(r"(c) Reward-Scale Equivariance (20 seeds)")
    axes[2].set_ylabel("Unscaled return (IQM)")
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.3)

    save_fig(fig, "fig4_pendulum_scaling")


# ----------------------------------------------------------------------
# Fig 5: Continuous-Gaussian, Deep Pixel / Atari, & Multi-Epoch Overfitting
# ----------------------------------------------------------------------
def make_fig5():
    sb = load_json("results/v3_final/suite_b_continuous_gaussian.json")["runs"]
    sc = load_json("results/v3_final/suite_c_minatar_convnet.json")["runs"]
    sd = load_json("results/v3_final/suite_d_pixel_atari_boxing.json")["runs"]
    seq = load_json("results/v3_final/suite_equipo.json")
    d4 = load_json("results/v2_all/deep_pixel_and_atari.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.55), constrained_layout=True)

    cr_b = {(r["env"], r.get("shared", True), r.get("state_dependent_std", False), r["method"]): r["final_return"] for r in sb}
    cr_e = {(r["env"], r.get("shared", True), r.get("state_dependent_std", False), r["method"]): r["final_return"] for r in seq["continuous_gaussian"]}
    cr = {**cr_b, **cr_e}

    envs = ["Swimmer_da2", "Swimmer_da6", "Swimmer_da12"]
    x = np.arange(len(envs))
    w = 0.14
    for i, (mk, ml, col) in enumerate([
        ("ppo_clip", "PPO-Clip", C["ppo_clip"]),
        ("ppo_clip_klstop", "PPO+KL-Stop", C["ppo_clip_klstop"]),
        ("bppo", "BPPO", C["bppo"]),
        ("btrpo", "BTRPO", C["btrpo"]),
        ("bipo_kl_rb_adaptive", r"BIPO-KL-RB", C["bipo_kl_rb"]),
        ("equipo", "EQUIPO (Ours)", C["equipo"]),
    ]):
        vals = [cr[(e, True, False, mk)]["iqm"] for e in envs]
        axes[0].bar(x + (i - 2.5) * w, vals, width=w, color=col, label=ml, alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r"$d_a=2$", r"$d_a=6$", r"$d_a=12$"])
    axes[0].set_title(r"(a) Continuous Swimmer (16 seeds)")
    axes[0].set_ylabel("Final return (IQM)")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.2)

    lc = load_json("results/v4_revised/local_core_suite.json")
    diag = {(r["env"], r["method"]): r for r in lc["ppo_natural_failure_diagnostics"]}
    envs_d = ["CartPole_K2", "Acrobot_K3", "Pendulum_K41", "ContPendulum_shared", "Swimmer_da6", "Swimmer_da12"]
    env_lbls = ["CartPole", "Acrobot", "Pend K41", "ContPend", r"Swim $d_a6$", r"Swim $d_a12$"]
    x2 = np.arange(len(envs_d))
    w2 = 0.26
    clip_ppo = [100.0 * diag[(e, "ppo_clip")]["mean_frac_ratio_clipped"] for e in envs_d]
    clip_kl = [100.0 * diag[(e, "ppo_clip_klstop")]["mean_frac_ratio_clipped"] for e in envs_d]
    sor_ppo = [diag[(e, "ppo_clip")]["mean_state_offset_ratio"] for e in envs_d]
    ax_d = axes[1]
    ax_sor = ax_d.twinx()
    ax_sor.spines["right"].set_visible(True)
    ax_d.bar(x2 - w2 / 2, clip_ppo, width=w2, color=C["ppo_clip"], alpha=0.88, label="PPO-Clip % clipped")
    ax_d.bar(x2 + w2 / 2, clip_kl, width=w2, color=C["ppo_clip_klstop"], alpha=0.88, label="KL-Stop % clipped")
    ax_sor.plot(x2, sor_ppo, marker="o", ms=4.5, lw=1.8, color=C["equipo"], label="State offset ratio")
    ax_d.set_xticks(x2)
    ax_d.set_xticklabels(env_lbls, rotation=22, ha="right", fontsize=7.0)
    ax_d.set_title(r"(b) Natural PPO Clipping ($\Delta b=0$)")
    ax_d.set_ylabel("Mean clipped fraction (%)")
    ax_sor.set_ylabel("State offset ratio")
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_sor.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.88, fontsize=6.0)

    ov = {(r["env"], r["method"], r["actor_epochs"]): r["final_return"] for r in d4["overfit"]}
    epochs = [1, 4, 8, 16, 32]
    for m, col, lbl in [
        ("ppo_clip", C["ppo_clip"], "PPO-Clip"),
        ("spo", C["spo"], "SPO"),
        ("bipo_chi2_rb_nndiff", C["bipo_chi2_rb"], r"BIPO-$\chi^2$-RB (NN-Diff)"),
    ]:
        iqm = [ov[("Pendulum_K41", m, e)]["iqm"] for e in epochs]
        lo = [ov[("Pendulum_K41", m, e)]["ci_low"] for e in epochs]
        hi = [ov[("Pendulum_K41", m, e)]["ci_high"] for e in epochs]
        axes[2].plot(epochs, iqm, marker="o", ms=4, color=col, label=lbl)
        axes[2].fill_between(epochs, lo, hi, color=col, alpha=0.14)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(epochs)
    axes[2].set_xticklabels([str(e) for e in epochs])
    axes[2].set_title(r"(c) Multi-Epoch Overfitting (Pendulum K=41)")
    axes[2].set_xlabel(r"Actor epochs $E_\pi$")
    axes[2].set_ylabel("Final return (IQM)")
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.8)

    save_fig(fig, "fig5_ablations_and_coldstart")


# ----------------------------------------------------------------------
# Fig 6: 40-Seed UWall Complementarity, GLS-BC-APRP RMSE, & Critic-Basis
# ----------------------------------------------------------------------
def make_fig6():
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")
    d2 = load_json("results/v2_all/aprp_baselines_and_horizon.json")
    seq = load_json("results/v3_final/suite_equipo.json")
    eq_th = load_json("results/v3_final/equipo_theory_checks.json")

    uw40 = {(r["lam"], r["method"], r["mode"]): r for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r for r in seq["uwall_k16_lambda_40seed"]}
    bas = {(r["task"], r["beta"], r["method"], r["loss"]): r["final_return"] for r in d2["baselines"]}
    gls = [r for r in eq_th["gls_bc_aprp_bias_variance"] if r["phi_mode"] == "nonzero"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.55), constrained_layout=True)

    lams = [0.5, 0.8, 0.95, 1.0]
    combos = [
        ("v2", "ppo_clip", "standard_pbrs", C["ppo_clip"], ":", "PPO-Clip + Std PBRS"),
        ("v2", "ppo_clip_klstop", "bc_aprp", C["ppo_clip_klstop"], "--", "PPO+KL-Stop + BC-APRP"),
        ("eq", "bppo", None, C["bppo"], "--", "BPPO + Std PBRS"),
        ("eq", "btrpo", None, C["btrpo"], ":", "BTRPO + Std PBRS"),
        ("v2", "bipo_chi2_rb", "bc_aprp", C["bipo_chi2_rb"], "-.", r"BIPO-$\chi^2$-RB + BC-APRP"),
        ("eq", "equipo", None, C["equipo"], "-", "EQUIPO (GLS-BC-APRP)"),
    ]
    for src, m, mode, col, ls, lbl in combos:
        iqm = [(uw40[(lam, m, mode)] if src == "v2" else uw_eq[(lam, m)])["final_return"]["iqm"] for lam in lams]
        lo = [(uw40[(lam, m, mode)] if src == "v2" else uw_eq[(lam, m)])["final_return"]["ci_low"] for lam in lams]
        hi = [(uw40[(lam, m, mode)] if src == "v2" else uw_eq[(lam, m)])["final_return"]["ci_high"] for lam in lams]
        lw = 2.2 if m == "equipo" else 1.4
        axes[0].plot(lams, iqm, marker="o", ms=4, lw=lw, color=col, ls=ls, label=lbl)
        if m == "equipo":
            axes[0].fill_between(lams, lo, hi, color=col, alpha=0.14)
    axes[0].set_title(r"(a) 40-Seed UWall K=16 ($\beta=10$)")
    axes[0].set_xlabel(r"GAE parameter $\lambda$")
    axes[0].set_ylabel("Success rate / return (IQM)")
    axes[0].set_ylim(-0.04, 1.05)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.0)

    pc = load_json("results/v4_revised/proof_checks.json")
    iv_rows = pc["prop4_iv_aprp"]["rows"]
    Ts = [r["T"] for r in iv_rows]
    axes[1].axhline(2.0, ls=":", lw=1.4, color="#555555", label=r"True $\eta^*=2.0$")
    axes[1].plot(Ts, [r["ols_bc_aprp"] for r in iv_rows], marker="s", ms=4, color=C["bipo_chi2_rb"], label="OLS BC-APRP")
    axes[1].plot(Ts, [r["gls_bc_aprp"] for r in iv_rows], marker="^", ms=4, color=C["bipo_kl_rb"], label="GLS-BC-APRP")
    axes[1].plot(Ts, [r["iv_aprp"] for r in iv_rows], marker="o", ms=4.5, lw=2.2, color=C["equipo"], label="IV-APRP (Ours)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(Ts)
    axes[1].set_xticklabels([str(t) for t in Ts])
    axes[1].set_ylim(1.38, 2.15)
    axes[1].set_title(r"(b) Endogenous MDP $\hat{\eta}$ (Prop. 4)")
    axes[1].set_xlabel(r"Rollout horizon $T$")
    axes[1].set_ylabel(r"Estimated slope $\hat{\eta}$")
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=6.5)

    b_methods = [
        ("std_pbrs", "Std PBRS", "#7F7F7F"),
        ("critic_feat_phi", "Feat-Phi", C["spo"]),
        ("critic_skip_phi", "Skip-Phi", C["kl_ppo"]),
        ("naive_aprp", "APRP", C["bipo_chi2"]),
        ("bc_aprp", "BC-APRP", C["bipo_chi2_rb"]),
    ]
    betas = [-10.0, 1.0, 50.0]
    x = np.arange(len(betas))
    w = 0.16
    for i, (bk, bl, col) in enumerate(b_methods):
        vals = [bas[("Acrobot_height", b, bk, "bipo_chi2_rb")]["iqm"] for b in betas]
        axes[2].bar(x + (i - 2.0) * w, vals, width=w, color=col, label=bl, alpha=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r"$\beta=-10$", r"$\beta=1$", r"$\beta=50$"])
    axes[2].set_title(r"(c) Critic-Basis Baselines (Acrobot)")
    axes[2].set_ylabel("Final return (IQM)")
    axes[2].legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=6.5)

    save_fig(fig, "fig6_pbrs_complementarity")


def main():
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated fig3..fig6 PDFs and PNG previews.")


if __name__ == "__main__":
    main()
