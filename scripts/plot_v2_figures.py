"""Generate V2 main-body figures fig3..fig6 (vector PDFs in paper/figures/ and 200-DPI PNGs in results/fig_previews/)."""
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
    "legend.fontsize": 7.5,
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
    "bipo_chi2": "#56B4E9",
    "bipo_chi2_sampled": "#56B4E9",
    "bipo_chi2_rb": "#0072B2",
    "bipo_kl_rb": "#009E73",
    "bipo_kl_rb_nndiff": "#009E73",
    "bipo_kl_rb_adaptive": "#1B7837",
    "bipo_chi2_rb_nndiff": "#0072B2",
}

LBL = {
    "ppo_clip": "PPO-Clip",
    "ppo_clip_klstop": "PPO-Clip+KL-Stop",
    "spo": "SPO",
    "kl_ppo": "KL-PPO",
    "bipo_chi2": r"BIPO-$\chi^2$ (Sampled)",
    "bipo_chi2_sampled": r"BIPO-$\chi^2$ (Sampled)",
    "bipo_chi2_rb": r"BIPO-$\chi^2$-RB",
    "bipo_kl_rb": "BIPO-KL-RB",
    "bipo_kl_rb_nndiff": "BIPO-KL-RB (NN-Diff)",
    "bipo_kl_rb_adaptive": r"BIPO-KL-RB (Adap.-$\tau$)",
    "bipo_chi2_rb_nndiff": r"BIPO-$\chi^2$-RB (NN-Diff)",
}


def load_json(rel: str) -> dict:
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def save_fig(fig, stem: str):
    fig.savefig(os.path.join(PDF_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(PNG_DIR, f"{stem}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 3: Matched-Rollout PPO-Clip Drift & Cloned-Action Bandit K-Scaling
# ----------------------------------------------------------------------
def make_fig3():
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")
    mr = {(r["env"], r["method"], r["db"]): r for r in d0["matched_rollout"]}
    mt = {(r["env"], r["method"], r["db"]): r for r in d0["matched_train"]}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

    # Panel (a): Matched rollout cos_sim on Bandit_K64 vs db
    dbs = [-5.0, -2.0, 0.0, 2.0, 5.0]
    for m in ["ppo_clip", "ppo_clip_klstop", "spo", "bipo_chi2_rb", "bipo_kl_rb"]:
        ys = [mr[("Bandit_K64", m, db)]["cos_sim"] for db in dbs]
        axes[0].plot(dbs, ys, marker="o", ms=4, color=C[m], label=LBL[m])
    axes[0].set_title(r"(a) Matched Rollout Cosine ($\Delta\theta(\Delta b), \Delta\theta(0)$)")
    axes[0].set_xlabel(r"Baseline shift $\Delta b$")
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_ylim(0.3, 1.05)

    # Panel (b): Matched-train Bandit_K64 final return vs db
    for m in ["ppo_clip", "ppo_clip_klstop", "spo", "bipo_chi2_rb", "bipo_kl_rb"]:
        iqm = [mt[("Bandit_K64", m, db)]["final_return"]["iqm"] for db in dbs]
        lo = [mt[("Bandit_K64", m, db)]["final_return"]["ci_low"] for db in dbs]
        hi = [mt[("Bandit_K64", m, db)]["final_return"]["ci_high"] for db in dbs]
        axes[1].plot(dbs, iqm, marker="s", ms=4, color=C[m], label=LBL[m])
        axes[1].fill_between(dbs, lo, hi, color=C[m], alpha=0.14)
    axes[1].set_title(r"(b) Bandit K=64 Return vs. $\Delta b$ (16 seeds)")
    axes[1].set_xlabel(r"Baseline shift $\Delta b$")
    axes[1].set_ylabel("Final return (IQM)")

    # Panel (c): Cloned-Action Bandit K-scaling at db=+3.0 (Optimality gap)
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
    axes[2].legend(loc="upper left", frameon=True, framealpha=0.88, ncol=1)

    save_fig(fig, "fig3_bandit_k_and_bias")


# ----------------------------------------------------------------------
# Fig 4: DiscretizedPendulum K-Scaling, tau vs eps Sensitivity, & Reward Scale
# ----------------------------------------------------------------------
def make_fig4():
    phys = load_json("results/exp1_large_k/physics_k_scaling.json")["conditions"]
    d1 = load_json("results/v2_all/scale_and_tau.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

    # Panel (a): DiscretizedPendulum lag_bias across K
    Ks = [5, 11, 21, 41, 81]
    for m in ["ppo_clip", "spo", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]:
        iqm = [phys[f"pendulum|K={K}|lag_bias|{m}"]["iqm_final_return"] for K in Ks]
        lo = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_low"] for K in Ks]
        hi = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_high"] for K in Ks]
        axes[0].plot(Ks, iqm, marker="o", ms=4, color=C[m], label=LBL[m])
        axes[0].fill_between(Ks, lo, hi, color=C[m], alpha=0.12)
    axes[0].set_title(r"(a) Pendulum (lag_bias) vs. $K$")
    axes[0].set_xlabel(r"Torque bins $K$")
    axes[0].set_ylabel("Final return (IQM)")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=7.0)

    # Panel (b): tau vs eps sensitivity on Pendulum_K41_lag
    te = d1["tau_eps"]
    taus = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    for loss in ["bipo_chi2_rb", "bipo_kl_rb"]:
        pts = [next(r for r in te if r["task"] == "Pendulum_K41_lag" and r["loss"] == loss and r["tau"] == t and not r["adaptive"]) for t in taus]
        axes[1].plot(taus, [p["final_return"]["iqm"] for p in pts], marker="o", ms=4, color=C[loss], label=LBL[loss])
    # Adaptive-tau reference lines
    ad_chi2 = next(r for r in te if r["task"] == "Pendulum_K41_lag" and r["loss"] == "bipo_chi2_rb" and r["adaptive"])
    axes[1].axhline(ad_chi2["final_return"]["iqm"], ls="--", color=C["bipo_chi2_rb"], label=r"Adap.-$\tau$ ($\chi^2$-RB)")
    ppo_def = next(r for r in te if r["task"] == "Pendulum_K41_lag" and r["loss"] == "ppo_clip" and r["eps"] == 0.2)
    axes[1].axhline(ppo_def["final_return"]["iqm"], ls=":", color=C["ppo_clip"], label=r"PPO-Clip ($\epsilon{=}0.2$)")
    axes[1].set_xscale("log")
    axes[1].set_xticks(taus)
    axes[1].set_xticklabels([str(t) for t in taus])
    axes[1].set_title(r"(b) $\tau$-Sensitivity on Pendulum K=41 Lag")
    axes[1].set_xlabel(r"Temperature $\tau$ ($\epsilon=0.2$)")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.8)

    # Panel (c): Reward-scale equivariance c in {0.01, 1.0, 100.0}
    rs = {(r["c"], r["method"]): r["final_return"] for r in d1["reward_scale"]}
    cs = [0.01, 1.0, 100.0]
    x = np.arange(len(cs))
    w = 0.19
    methods = [
        ("ppo_clip_klstop", "PPO+KL-Stop", C["ppo_clip_klstop"]),
        ("bipo_chi2_rb_none_tau1", r"BIPO-RB (None, $\tau{=}1$)", "#7F7F7F"),
        ("bipo_chi2_rb_nndiff_tau1", "BIPO-RB (NN-Diff)", C["bipo_chi2_rb"]),
        ("bipo_chi2_rb_none_adaptive", r"BIPO-RB (Adap.-$\tau$)", C["bipo_kl_rb"]),
    ]
    for i, (mk, ml, col) in enumerate(methods):
        vals = [rs[(c, mk)]["iqm"] for c in cs]
        axes[2].bar(x + (i - 1.5) * w, vals, width=w, color=col, label=ml, alpha=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r"$c=0.01$", r"$c=1.0$", r"$c=100$"])
    axes[2].set_title(r"(c) Reward-Scale Equivariance (Pendulum K=41)")
    axes[2].set_ylabel("Unscaled return (IQM)")
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.8)

    save_fig(fig, "fig4_pendulum_scaling")


# ----------------------------------------------------------------------
# Fig 5: Continuous-Gaussian, Deep Pixel / Atari, & Multi-Epoch Overfitting
# ----------------------------------------------------------------------
def make_fig5():
    d3 = load_json("results/v2_all/continuous_gaussian.json")["runs"]
    d4 = load_json("results/v2_all/deep_pixel_and_atari.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

    # Panel (a): Continuous-Gaussian Swimmer d_a in {2, 6, 12}
    cr = {(r["env"], r.get("shared", True), r["method"]): r["final_return"] for r in d3}
    envs = ["Swimmer_da2", "Swimmer_da6", "Swimmer_da12"]
    x = np.arange(len(envs))
    w = 0.18
    for i, (mk, ml, col) in enumerate([
        ("ppo_clip", "PPO-Clip", C["ppo_clip"]),
        ("ppo_clip_klstop", "PPO+KL-Stop", C["ppo_clip_klstop"]),
        ("bipo_chi2_rb", r"BIPO-$\chi^2$-RB", C["bipo_chi2_rb"]),
        ("bipo_kl_rb_nndiff", "BIPO-KL-RB", C["bipo_kl_rb"]),
    ]):
        vals = [cr[(e, True, mk)]["iqm"] for e in envs]
        axes[0].bar(x + (i - 1.5) * w, vals, width=w, color=col, label=ml, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r"$d_a=2$", r"$d_a=6$", r"$d_a=12$"])
    axes[0].set_title(r"(a) Continuous Swimmer (Unperturbed)")
    axes[0].set_ylabel("Final return (IQM)")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.8)

    # Panel (b): Deep Pixel (Breakout, Asterix) & Atari (ALE/Boxing-v5)
    px = {(r["env"], r["method"]): r["final_return"] for r in d4["pixel"]}
    at = {(r["env"], r["method"]): r["final_return"] for r in d4["atari"]}
    tasks = [("Breakout K9", px, "Breakout_K9"), ("Asterix K15", px, "Asterix_K15"), ("Boxing K18", at, "ALE/Boxing-v5")]
    x2 = np.arange(len(tasks))
    for i, (ml, col, mp, ma) in enumerate([
        ("PPO-Clip", C["ppo_clip"], "ppo_clip", "ppo_clip"),
        ("SPO", C["spo"], "spo", "spo"),
        (r"BIPO-$\chi^2$-RB", C["bipo_chi2_rb"], "bipo_chi2_rb_nndiff", "bipo_chi2_rb_nndiff"),
        ("BIPO-KL-RB", C["bipo_kl_rb"], "bipo_kl_rb_nndiff", "bipo_kl_rb_adaptive"),
    ]):
        vals = [d[(k, ma if k == "ALE/Boxing-v5" else mp)]["iqm"] for _, d, k in tasks]
        axes[1].bar(x2 + (i - 1.5) * w, vals, width=w, color=col, label=ml, alpha=0.9)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([t[0] for t in tasks])
    axes[1].set_title(r"(b) Shared-Torso Pixel \& Atari Boxing")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.8)

    # Panel (c): Multi-epoch overfitting on Pendulum_K41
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
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=7.0)

    save_fig(fig, "fig5_ablations_and_coldstart")


# ----------------------------------------------------------------------
# Fig 6: 40-Seed UWall Complementarity & Critic-Basis Baselines
# ----------------------------------------------------------------------
def make_fig6():
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")
    d2 = load_json("results/v2_all/aprp_baselines_and_horizon.json")
    uw40 = {(r["lam"], r["method"], r["mode"]): r for r in d0["uwall_40seed"]}
    bas = {(r["task"], r["beta"], r["method"], r["loss"]): r["final_return"] for r in d2["baselines"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)

    # Panel (a): 40-seed UWall K=16 complementarity across lambda
    lams = [0.5, 0.8, 0.95, 1.0]
    combos = [
        ("ppo_clip", "standard_pbrs", C["ppo_clip"], ":", "PPO-Clip + Std PBRS"),
        ("ppo_clip_klstop", "bc_aprp", C["ppo_clip_klstop"], "--", "PPO+KL-Stop + BC-APRP"),
        ("bipo_chi2_rb", "standard_pbrs", C["bipo_chi2_rb"], ":", r"BIPO-$\chi^2$-RB + Std PBRS"),
        ("bipo_chi2_rb", "bc_aprp", C["bipo_chi2_rb"], "-", r"BIPO-$\chi^2$-RB + BC-APRP"),
    ]
    for m, mode, col, ls, lbl in combos:
        iqm = [uw40[(lam, m, mode)]["final_return"]["iqm"] for lam in lams]
        lo = [uw40[(lam, m, mode)]["final_return"]["ci_low"] for lam in lams]
        hi = [uw40[(lam, m, mode)]["final_return"]["ci_high"] for lam in lams]
        axes[0].plot(lams, iqm, marker="o", ms=4, color=col, ls=ls, label=lbl)
        if mode == "bc_aprp" and m == "bipo_chi2_rb":
            axes[0].fill_between(lams, lo, hi, color=col, alpha=0.14)
    axes[0].set_title(r"(a) 40-Seed UWall K=16 ($\beta=10$)")
    axes[0].set_xlabel(r"GAE parameter $\lambda$")
    axes[0].set_ylabel("Success rate / return (IQM)")
    axes[0].set_ylim(-0.04, 1.02)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.6)

    # Panel (b): Pre-norm advantage variance surge at lambda=1.0
    for m, mode, col, ls, lbl in combos:
        var_m = [uw40[(lam, m, mode)]["raw_adv_var_final"] * 1e3 for lam in lams]
        axes[1].plot(lams, var_m, marker="s", ms=4, color=col, ls=ls, label=lbl)
    axes[1].set_title(r"(b) Advantage Variance $\mathrm{Var}(\hat{A}_t) \times 10^3$")
    axes[1].set_xlabel(r"GAE parameter $\lambda$")
    axes[1].set_ylabel(r"Pre-norm $\mathrm{Var}(\hat{A}_t)$ ($\times 10^{-3}$)")

    # Panel (c): Critic-basis comparison on Acrobot (beta = -10, +50)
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
    axes[2].legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=6.8)

    save_fig(fig, "fig6_pbrs_complementarity")


def main():
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated V2 fig3..fig6 PDFs and PNG previews.")


if __name__ == "__main__":
    main()
