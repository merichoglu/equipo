"""Generate publication-grade vector PDFs (paper/figures/) and 200-DPI PNGs (results/fig_previews/)."""
import json
import os
import sys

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
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
COLORS = {
    "ppo_clip": "#D55E00",     # vermilion
    "spo": "#E69F00",          # orange
    "kl_ppo": "#CC79A7",       # reddish purple
    "a2c": "#7F7F7F",          # grey
    "bipo_chi2": "#56B4E9",    # sky blue
    "bipo_chi2_rb": "#0072B2", # blue
    "bipo_kl": "#009E73",      # bluish green
    "bipo_kl_rb": "#009E73",   # bluish green
}
LABELS = {
    "ppo_clip": "PPO-Clip",
    "spo": "SPO",
    "kl_ppo": "KL-PPO",
    "a2c": "A2C",
    "bipo_chi2": "BIPO-$\\chi^2$",
    "bipo_chi2_rb": "BIPO-$\\chi^2$-RB",
    "bipo_kl": "BIPO-KL",
    "bipo_kl_rb": "BIPO-KL-RB",
}
STYLES = {
    "ppo_clip": "-",
    "spo": "--",
    "kl_ppo": "-.",
    "a2c": ":",
    "bipo_chi2": (0, (3, 1, 1, 1)),
    "bipo_chi2_rb": "-",
    "bipo_kl": "-.",
    "bipo_kl_rb": "--",
}


def save(fig, name):
    fig.savefig(os.path.join(PDF_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(PNG_DIR, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)


def jload(*parts):
    return json.load(open(os.path.join(ROOT, "results", *parts)))


# ======================================================================
def fig1():
    s = jload("theory", "simplex_sweeps.json")
    n = jload("theory", "noise_drift_sweeps.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.3), constrained_layout=True)

    # (a) r*(a*) vs Delta b at K=32, eps=0.2
    ax = axes[0]
    sw32 = next(r for r in s["sweeps"] if r["K"] == 32 and abs(r["eps"] - 0.2) < 1e-6)
    dbs = [r["db"] for r in sw32["rows"]]
    for m in ("ppo_clip", "spo", "bipo_chi2", "bipo_kl"):
        ax.plot(dbs, [r[m]["r_top"] for r in sw32["rows"]], color=COLORS[m], ls=STYLES[m], label=LABELS[m])
    ax.axhline(7.2, color="#444444", ls=":", lw=0.8)
    ax.text(-14.5, 6.55, r"$1+(K-1)\epsilon = 7.2$", fontsize=6.5, color="#333333")
    ax.annotate("SPO paralysis\n" + r"$O(1/|\Delta b|)$", xy=(-11.5, 1.04), xytext=(-14.5, 2.7),
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"), fontsize=6.5)
    ax.set_title(r"(a) Optimal $r^*(a^*)$ vs. $\Delta b$ ($K=32, \epsilon=0.2$)")
    ax.set_xlabel(r"Baseline shift $\Delta b$")
    ax.set_ylabel(r"Optimal ratio $r^*(a^*)$")
    ax.set_ylim(0.5, 7.8)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    # (b) Regime I peak r*(a*) vs K (eps=0.2)
    ax = axes[1]
    ks = [r["K"] for r in s["sweeps"] if abs(r["eps"] - 0.2) < 1e-6]
    for m in ("ppo_clip", "spo", "bipo_chi2", "bipo_kl"):
        vals = []
        for K in ks:
            sw = next(r for r in s["sweeps"] if r["K"] == K and abs(r["eps"] - 0.2) < 1e-6)
            vals.append(max(row[m]["r_top"] for row in sw["rows"]))
        ax.plot(ks, vals, marker="o", ms=3, color=COLORS[m], ls=STYLES[m], label=LABELS[m])
    ax.plot(ks, [1 + (K - 1) * 0.2 for K in ks], ":", color="#444444", lw=0.9, label=r"$1+(K-1)\epsilon$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_title(r"(b) Regime I peak $r^*(a^*)$ vs. $K$ ($\epsilon=0.2$)")
    ax.set_xlabel(r"Action cardinality $K$")
    ax.set_ylabel(r"Peak $r^*(a^*)$")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4, fontsize=6.5)

    # (c) Regime III zero-action fraction + heteroscedastic inward drift
    ax = axes[2]
    fracs = []
    for K in ks:
        sw = next(r for r in s["sweeps"] if r["K"] == K and abs(r["eps"] - 0.2) < 1e-6)
        r3 = [row for row in sw["rows"] if row["regime"] == "III"]
        fracs.append(max(row["ppo_clip"]["n_zero"] for row in r3) / K if r3 else 0.0)
    l1, = ax.plot(ks, fracs, "s-", ms=3, color=COLORS["ppo_clip"], label="PPO zero-prob frac")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"Action cardinality $K$")
    ax.set_ylabel(r"Annihilated frac ($\pi^*=0$)", color=COLORS["ppo_clip"])
    ax.tick_params(axis="y", labelcolor=COLORS["ppo_clip"])
    ax.set_ylim(-0.02, 0.24)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    sigs = [r["sigma"] for r in n["drift_A0"]]
    drifts = [r["outer_drift_lo"] for r in n["drift_A0"]]
    # Plot drift magnitude vs sigma on inset-like secondary x? Better: annotate exact slope on secondary axis via K-mapped?
    # Actually keep x=K for Regime III and plot exact theoretical vs empirical drift in an inset!
    ax2.set_yticks([])
    ax2.spines["right"].set_visible(False)
    ins = ax.inset_axes([0.26, 0.44, 0.54, 0.44])
    ins.plot(sigs, drifts, "o", ms=3, color="#0072B2", label="Quad")
    sgrid = np.linspace(0, 2.1, 20)
    ins.plot(sgrid, sgrid / np.sqrt(2 * np.pi), "-", lw=1.0, color="#0072B2", label=r"$\sigma\phi(0)$")
    ins.set_xlabel(r"$\sigma$", fontsize=6.5, labelpad=1)
    ins.set_ylabel(r"$\partial_r \bar{L}^{\mathrm{CLIP}}$", fontsize=6.5, labelpad=1)
    ins.tick_params(labelsize=6)
    ins.set_title("Noise drift ($A=0$)", fontsize=6.5, pad=2)
    ins.spines["top"].set_visible(False); ins.spines["right"].set_visible(False)
    ax.set_title(r"(c) Regime III collapse & noise drift")
    save(fig, "fig1_simplex_regimes")


# ======================================================================
def fig2():
    g = jload("theory", "gae_leakage_sweeps.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.3), constrained_layout=True)

    # (a) cosine vs lambda (deceptive policy, euclid, beta=50, linear critic)
    ax = axes[0]
    rows = [r for r in g["gradient_sweep"] if r["policy"] == "deceptive" and r["potential"] == "euclid" and r["beta"] == 50 and r["critic"] == "linear"]
    for ap, lbl, col, ls in [(False, "Standard PBRS", COLORS["ppo_clip"], "-"), (True, "APRP (Ours)", COLORS["bipo_chi2_rb"], "-")]:
        sub = sorted([r for r in rows if r["aprp"] == ap], key=lambda x: x["lam"])
        ax.plot([r["lam"] for r in sub], [r["cosine"] for r in sub], marker="o", ms=3, color=col, ls=ls, label=lbl)
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax.set_title(r"(a) Gradient cosine vs. $\lambda$ ($\beta=50$)")
    ax.set_xlabel(r"GAE $\lambda$")
    ax.set_ylabel(r"$\cos(g_{\mathrm{GAE}}, \nabla_\theta J)$")
    ax.set_ylim(-0.45, 1.1)
    ax.legend(frameon=False, loc="upper left")

    # (b) cosine vs beta at lambda=0.95
    ax = axes[1]
    rows_b = [r for r in g["gradient_sweep"] if r["policy"] == "deceptive" and r["potential"] == "euclid" and abs(r["lam"] - 0.95) < 1e-6 and r["critic"] == "linear"]
    betas = sorted(set(r["beta"] for r in rows_b))
    for ap, lbl, col in [(False, "Standard PBRS", COLORS["ppo_clip"]), (True, "APRP (Ours)", COLORS["bipo_chi2_rb"])]:
        sub = {r["beta"]: r["cosine"] for r in rows_b if r["aprp"] == ap}
        ax.plot(range(len(betas)), [sub[b] for b in betas], marker="o", ms=3, color=col, label=lbl)
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([str(b) for b in betas])
    ax.set_title(r"(b) Gradient cosine vs. $\beta$ ($\lambda=0.95$)")
    ax.set_xlabel(r"Potential scale $\beta$")
    ax.set_ylabel(r"$\cos(g_{\mathrm{GAE}}, \nabla_\theta J)$")
    ax.set_ylim(-0.45, 0.35)
    ax.legend(frameon=False, loc="lower left")

    # (c) 150-iter tabular U-wall trap trajectories
    ax = axes[2]
    opt = {(r["potential"], r["beta"], r["method"]): r["J"] for r in g["optimisation"]}
    curves = [
        ("euclid", 10, "bipo_chi2+aprp", "BIPO+$\\chi^2$+APRP (euclid)", COLORS["bipo_chi2_rb"], "-"),
        ("v_star", 50, "bipo_chi2+aprp", "BIPO+$\\chi^2$+APRP ($V^*$)", COLORS["bipo_kl_rb"], "--"),
        ("v_star", 50, "ppo_clip", "PPO-Clip ($V^*, \\beta=50$)", COLORS["ppo_clip"], "-."),
        ("v_star", 50, "spo", "SPO ($V^*, \\beta=50$)", COLORS["spo"], ":"),
        ("euclid", 10, "ppo_clip", "PPO/SPO/BIPO (euclid, $\\beta=10$)", "#444444", "-"),
    ]
    for pot, b, m, lbl, col, ls in curves:
        y = opt[(pot, b, m)]
        ax.plot(np.arange(len(y)), y, color=col, ls=ls, label=lbl)
    ax.axhline(g["J_star"], color="#222222", ls=":", lw=0.8)
    ax.text(85, g["J_star"] - 0.06, r"$J^*=0.694$", fontsize=6.5)
    ax.set_title(r"(c) $7\times 7$ U-Wall Trap ($\lambda=0.95$)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Return $J(\pi_t)$")
    ax.set_ylim(-0.03, 0.76)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="center right", fontsize=5.8, handlelength=1.3)
    save(fig, "fig2_gae_leakage_tabular")


# ======================================================================
def fig3():
    b = jload("exp1_large_k", "bandit_k_and_bias.json")["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.4), constrained_layout=True)

    # (a) IQM final return at K=16 vs bias in {-3, 0, +3}
    ax = axes[0]
    biases = [-3.0, 0.0, 3.0]
    methods = ["ppo_clip", "spo", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]
    x = np.arange(len(biases))
    w = 0.15
    for i, m in enumerate(methods):
        ys = [b[f"bandit|K=16|bias={bs}|{m}"]["iqm_final_return"] for bs in biases]
        lo = [y - b[f"bandit|K=16|bias={bs}|{m}"]["ci95_low"] for bs, y in zip(biases, ys)]
        hi = [b[f"bandit|K=16|bias={bs}|{m}"]["ci95_high"] - y for bs, y in zip(biases, ys)]
        ax.bar(x + (i - 2) * w, ys, w, yerr=[lo, hi], capsize=1.5, error_kw=dict(lw=0.8),
               color=COLORS[m], label=LABELS[m], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$-3$", r"$0$", r"$+3$"])
    ax.set_ylim(42, 89)
    ax.set_title(r"(a) Bandit $K=16$ vs. state bias")
    ax.set_xlabel(r"State bias scale $\Delta b$")
    ax.set_ylabel("IQM return (95% CI)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, ncol=2, columnspacing=0.6, handletextpad=0.3)

    # (b) peak_max_ratio vs K (log scale)
    ax = axes[1]
    ks = [4, 16, 64, 128]
    for m in ["a2c", "kl_ppo", "ppo_clip", "bipo_chi2_rb", "bipo_chi2", "spo"]:
        ys = [b[f"bandit|K={K}|bias=0.0|{m}"]["peak_max_ratio"] for K in ks]
        ax.plot(ks, ys, marker="o", ms=3, color=COLORS[m], ls=STYLES[m], label=LABELS[m])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_title(r"(b) Peak ratio $\max r_t$ vs. $K$")
    ax.set_xlabel(r"Action cardinality $K$")
    ax.set_ylabel(r"Peak $\max_t r_t$ (log)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.3)

    # (c) Learning curves at K=16, bias=+3.0 (and K=64 inset)
    ax = axes[2]
    for m in ["bipo_chi2_rb", "bipo_kl_rb", "bipo_chi2", "ppo_clip", "spo"]:
        c = b[f"bandit|K=16|bias=3.0|{m}"]["curve"]
        xs = np.linspace(0, 150, len(c["iqm"]))
        ax.plot(xs, c["iqm"], color=COLORS[m], ls=STYLES[m], label=LABELS[m])
        ax.fill_between(xs, c["q25"], c["q75"], color=COLORS[m], alpha=0.12, lw=0)
    ax.set_title(r"(c) Learning curves ($K=16, \Delta b=+3$)")
    ax.set_xlabel("Update")
    ax.set_ylabel("IQM true return")
    ax.legend(frameon=False, loc="lower right", fontsize=6.0, handlelength=1.4)
    save(fig, "fig3_bandit_k_and_bias")


# ======================================================================
def fig4():
    p = jload("exp1_large_k", "physics_k_scaling.json")["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.4), constrained_layout=True)
    ks = [5, 11, 21, 41, 81]
    methods = ["ppo_clip", "spo", "kl_ppo", "bipo_chi2", "bipo_chi2_rb", "bipo_kl_rb"]

    for idx, (sett, title) in enumerate([("clean", "(a) Pendulum clean"), ("lag_bias", r"(b) Pendulum lag + bias")]):
        ax = axes[idx]
        for m in methods:
            ys = [p[f"pendulum|K={K}|{sett}|{m}"]["iqm_final_return"] for K in ks]
            lo = [y - p[f"pendulum|K={K}|{sett}|{m}"]["ci95_low"] for K, y in zip(ks, ys)]
            hi = [p[f"pendulum|K={K}|{sett}|{m}"]["ci95_high"] - y for K, y in zip(ks, ys)]
            ax.errorbar(ks, ys, yerr=[lo, hi], marker="o", ms=3, capsize=2, lw=1.3,
                        color=COLORS[m], ls=STYLES[m], label=LABELS[m])
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel(r"Action bins $K$")
        ax.set_ylabel("IQM return (95% CI)")
        ax.set_title(title)
        if idx == 0:
            ax.set_ylim(-290, -185)
        else:
            ax.set_ylim(-1350, -300)
            ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="center left", bbox_to_anchor=(0.0, 0.36), fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.3)

    # (c) Pendulum K=81 lag_bias learning curves
    ax = axes[2]
    for m in ["bipo_chi2_rb", "bipo_kl_rb", "kl_ppo", "bipo_chi2", "spo", "ppo_clip"]:
        c = p[f"pendulum|K=81|lag_bias|{m}"]["curve"]
        xs = np.linspace(0, 250, len(c["iqm"]))
        ax.plot(xs, c["iqm"], color=COLORS[m], ls=STYLES[m], label=LABELS[m])
        ax.fill_between(xs, c["q25"], c["q75"], color=COLORS[m], alpha=0.10, lw=0)
    ax.set_title(r"(c) Pendulum $K=81$ (lag + bias)")
    ax.set_xlabel("Update")
    ax.set_ylabel("IQM true return")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.3)
    save(fig, "fig4_pendulum_scaling")


# ======================================================================
def fig5():
    n = jload("exp3_ablations", "norm_and_scale_ablation.json")["main_sweep"]
    ep = jload("exp3_ablations", "epoch_and_noise_boundary.json")["cartpole"]
    cs = jload("exp3_ablations", "cold_start_aprp_tradeoff.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35), constrained_layout=True)

    # (a) Probe 3A: optimality gap vs offset_scale for BIPO-chi2-RB
    ax = axes[0]
    offs = [0.0, 5.0, 25.0, 100.0]
    for nl, lbl, col, ls in [("batch_norm", "batch_norm", COLORS["ppo_clip"], "-"),
                             ("td_scale_centered", "td_scale (centered)", COLORS["bipo_chi2_rb"], "--"),
                             ("none", "none ($\\tau=1$)", "#444444", ":")]:
        sub = {r["offset_scale"]: r for r in n if r["loss_type"] == "bipo_chi2_rb" and r["norm_label"] == nl}
        ys = [sub[o]["optimality_gap"]["iqm"] for o in offs]
        ax.plot(range(len(offs)), ys, marker="o", ms=3, color=col, ls=ls, label=lbl)
    ax.set_xticks(range(len(offs))); ax.set_xticklabels([str(int(o)) for o in offs])
    ax.set_title(r"(a) Scalar norm failure ($K=32$)")
    ax.set_xlabel(r"State offset scale $V_0$")
    ax.set_ylabel("Optimality gap (lower better)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)

    # (b) Probe 3B: CartPole K=11 IQM return vs actor_epochs
    ax = axes[1]
    eps = [1, 4, 8, 16, 32]
    for m in ["bipo_chi2_rb", "bipo_kl_rb", "bipo_chi2", "spo", "ppo_clip"]:
        sub = {r["actor_epochs"]: r for r in ep if r["loss_type"] == m}
        ys = [sub[e]["final_return"]["iqm"] for e in eps]
        lo = [y - sub[e]["final_return"]["ci_low"] for e, y in zip(eps, ys)]
        hi = [sub[e]["final_return"]["ci_high"] - y for e, y in zip(eps, ys)]
        ax.errorbar(range(len(eps)), ys, yerr=[lo, hi], marker="o", ms=3, capsize=1.5, lw=1.2,
                    color=COLORS[m], ls=STYLES[m], label=LABELS[m])
    ax.set_xticks(range(len(eps))); ax.set_xticklabels([str(e) for e in eps])
    ax.set_title(r"(b) CartPole $K=11$ vs. epochs")
    ax.set_xlabel("Actor epochs per rollout")
    ax.set_ylabel("IQM return (95% CI)")
    ax.set_ylim(320, 510)
    ax.legend(frameon=False, loc="lower left", fontsize=6.0, handlelength=1.4)

    # (c) Probe 3C: Cold-start tradeoff (MountainCar + UWall, beta=20, BIPO-chi2-RB)
    ax = axes[2]
    groups = [
        ("MC Help", cs["mountaincar"], "helpful"),
        ("MC Dec", cs["mountaincar"], "deceptive"),
        ("UW Help", cs["uwall"], "helpful"),
        ("UW Dec", cs["uwall"], "deceptive"),
    ]
    modes = [("standard_pbrs", "Std PBRS", COLORS["ppo_clip"]),
             ("aprp", "APRP (0-prior)", COLORS["bipo_chi2_rb"]),
             ("eb_aprp", "EB-APRP", COLORS["bipo_kl_rb"])]
    gx = np.arange(len(groups))
    w = 0.24
    for i, (md, lbl, col) in enumerate(modes):
        ys, lo, hi = [], [], []
        for _, rows, pk in groups:
            r = next(x for x in rows if x["potential_kind"] == pk and x["beta"] == 20.0
                     and x["mode"] == md and x["loss_type"] == "bipo_chi2_rb")
            y = r["final_return"]["iqm"]
            ys.append(y)
            lo.append(max(0.0, y - r["final_return"]["ci_low"]))
            hi.append(max(0.0, r["final_return"]["ci_high"] - y))
        ax.bar(gx + (i - 1) * w, ys, w, yerr=[lo, hi], capsize=1.5, error_kw=dict(lw=0.8),
               color=col, label=lbl, alpha=0.9)
    ax.set_xticks(gx); ax.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax.set_ylim(0, 1.35)
    ax.set_title(r"(c) Cold-start tradeoff ($\beta=20$)")
    ax.set_ylabel("IQM success / return")
    ax.legend(frameon=False, loc="upper left", fontsize=5.8, ncol=1)
    save(fig, "fig5_ablations_and_coldstart")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
