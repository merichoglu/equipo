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
    sa = load_json("results/v3_final/suite_a_diagnostics_and_discrete.json")
    seq = load_json("results/v3_final/suite_equipo.json")
    eq_th = load_json("results/v3_final/equipo_theory_checks.json")
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")

    mr_inf = {(r["method"], r["db"]): r["cos_sim"] for r in sa["matched_rollout_vs_B"] if str(r["B"]) == "inf"}
    bppo_cos = {r["db"]: r["cos_sim_to_db0"] for r in eq_th["bppo_baseline_non_invariance"] if r["method"] == "bppo"}
    btrpo_cos = {r["db"]: r["cos_sim_to_db0"] for r in eq_th["bppo_baseline_non_invariance"] if r["method"] == "btrpo"}

    bs_a = {(r["method"], r["db"]): r["final_return"] for r in sa["bandit_shift_train_200u"]}
    bs_e = {(r["method"], r["db"]): r["final_return"] for r in seq["bandit_shift_200u"]}
    bs = {**bs_a, **bs_e}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

    dbs_mr = [-5.0, 0.0, 5.0]
    for m in ["spo", "bipo_chi2_rb", "bipo_kl_rb"]:
        ys = [1.0 if db == 0.0 else mr_inf[(m, db)] for db in dbs_mr]
        axes[0].plot(dbs_mr, ys, marker="o", ms=4, color=C[m], label=LBL[m])
    dbs = [-5.0, -2.0, 0.0, 2.0, 5.0]
    axes[0].plot(dbs, [1.0 if db == 0.0 else bppo_cos[db] for db in dbs], marker="D", ms=4, color=C["bppo"], label="BPPO")
    axes[0].plot(dbs, [1.0 if db == 0.0 else btrpo_cos[db] for db in dbs], marker="^", ms=4, ls="--", color=C["btrpo"], label="BTRPO")
    axes[0].plot(dbs, [1.0] * len(dbs), marker="s", ms=4, lw=2.2, color=C["equipo"], label="EQUIPO (Ours)")
    axes[0].set_title(r"(a) Matched Rollout Cosine ($B=\infty$)")
    axes[0].set_xlabel(r"Baseline shift $\Delta b$")
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_ylim(-0.45, 1.08)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.5)

    for m in ["ppo_clip", "spo", "bppo", "btrpo", "bipo_chi2_rb_adaptive", "equipo"]:
        iqm = [bs[(m, db)]["iqm"] for db in dbs]
        lo = [bs[(m, db)]["ci_low"] for db in dbs]
        hi = [bs[(m, db)]["ci_high"] for db in dbs]
        lw = 2.2 if m == "equipo" else 1.5
        axes[1].plot(dbs, iqm, marker="s", ms=4, lw=lw, color=C[m], label=LBL[m])
        axes[1].fill_between(dbs, lo, hi, color=C[m], alpha=0.12)
    axes[1].set_title(r"(b) Bandit K=64 Return vs. $\Delta b$ (20 seeds)")
    axes[1].set_xlabel(r"Baseline shift $\Delta b$")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.3)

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

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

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

    te = d1["tau_eps"]
    taus = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    for loss in ["bipo_chi2_rb", "bipo_kl_rb"]:
        pts = [next(r for r in te if r["task"] == "Pendulum_K41_lag" and r["loss"] == loss and r["tau"] == t and not r["adaptive"]) for t in taus]
        axes[1].plot(taus, [p["final_return"]["iqm"] for p in pts], marker="o", ms=4, color=C[loss], label=LBL[loss])
    eq_k41 = dc_e[(41, "lag_bias", "equipo")]["iqm"]
    axes[1].axhline(eq_k41, ls="-", lw=2.0, color=C["equipo"], label="EQUIPO (Ours)")
    ppo_def = next(r for r in te if r["task"] == "Pendulum_K41_lag" and r["loss"] == "ppo_clip" and r["eps"] == 0.2)
    axes[1].axhline(ppo_def["final_return"]["iqm"], ls=":", color=C["ppo_clip"], label=r"PPO-Clip ($\epsilon{=}0.2$)")
    axes[1].set_xscale("log")
    axes[1].set_xticks(taus)
    axes[1].set_xticklabels([str(t) for t in taus])
    axes[1].set_title(r"(b) $\tau$-Sensitivity on Pendulum K=41 Lag")
    axes[1].set_xlabel(r"Temperature $\tau$ ($\epsilon=0.2$)")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.5)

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

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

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

    px_c = {(r["env"], r["method"]): r["final_return"] for r in sc}
    px_e = {(r["env"], r["method"]): r["final_return"] for r in seq["minatar_convnet"]}
    px = {**px_c, **px_e}
    at = {r["method"]: r["matched_4seed_final"] for r in sd}

    tasks = [("Breakout K9", px, "breakout"), ("Asterix K15", px, "asterix"), ("Boxing K18", at, "boxing")]
    x2 = np.arange(len(tasks))
    for i, (mk, ml, col) in enumerate([
        ("ppo_clip", "PPO-Clip", C["ppo_clip"]),
        ("spo", "SPO", C["spo"]),
        ("bppo", "BPPO", C["bppo"]),
        ("btrpo", "BTRPO", C["btrpo"]),
        ("equipo", "EQUIPO (Ours)", C["equipo"]),
    ]):
        vals = [at[mk]["iqm"] if k == "boxing" else px[(k, mk)]["iqm"] for _, d, k in tasks]
        axes[1].bar(x2 + (i - 2.0) * 0.16, vals, width=0.16, color=col, label=ml, alpha=0.92)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([t[0] for t in tasks])
    axes[1].set_title(r"(b) Shared-Torso Pixel & Atari Boxing")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.3)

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

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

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

    Ts = [r["T"] for r in gls]
    axes[1].plot(Ts, [r["eta_rmse_basic"] for r in gls], marker="^", ms=4, color=C["ppo_clip"], label="Basic APRP")
    axes[1].plot(Ts, [r["eta_rmse_ols"] for r in gls], marker="s", ms=4, color=C["bipo_chi2_rb"], label="OLS BC-APRP")
    axes[1].plot(Ts, [r["eta_rmse_gls"] for r in gls], marker="o", ms=4, lw=2.2, color=C["equipo"], label="GLS-BC-APRP (Ours)")
    axes[1].set_yscale("log")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(Ts)
    axes[1].set_xticklabels([str(t) for t in Ts])
    axes[1].set_title(r"(b) Potential Slope $\hat{\eta}$ RMSE ($\Phi \neq 0$)")
    axes[1].set_xlabel(r"Rollout horizon $T$")
    axes[1].set_ylabel(r"$\hat{\eta}$ RMSE (log scale)")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.6)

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
