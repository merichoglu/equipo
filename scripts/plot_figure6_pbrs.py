"""Generate Figure 6 (PBRS 2x2 complementarity & Acrobot scale/sign invariance) in PDF and 200-DPI PNG."""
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
    "axes.titlesize": 8.2,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ARMS = [
    ("ppo_clip", "standard_pbrs", "PPO-Clip + Std PBRS", "#D55E00", ":"),
    ("ppo_clip", "aprp", "PPO-Clip + APRP", "#E69F00", "-."),
    ("bipo_chi2_rb", "standard_pbrs", r"BIPO-$\chi^2$-RB + Std PBRS", "#56B4E9", "--"),
    ("bipo_chi2_rb", "aprp", r"BIPO-$\chi^2$-RB + APRP", "#0072B2", "-"),
]


def jload(*parts):
    return json.load(open(os.path.join(ROOT, "results", *parts)))


def main():
    u = jload("exp2_pbrs", "uwall_pbrs.json")["lambda_sweep"]
    ac = jload("exp2_pbrs", "classic_control_pbrs.json")["acrobot"]

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35), constrained_layout=True)

    # (a) 2x2 Complementarity across GAE lambda on UWall K=16 (deceptive, beta=10)
    ax = axes[0]
    lams = [0.5, 0.8, 0.95, 1.0]
    sub = [r for r in u if r["num_actions"] == 16 and r["potential"] == "deceptive_euclidean" and r["beta"] == 10.0]
    x = np.arange(len(lams))
    w = 0.19
    for i, (loss, mode, lbl, col, _) in enumerate(ARMS):
        ys, lo, hi = [], [], []
        for lm in lams:
            r = next(d for d in sub if abs(d["lam"] - lm) < 1e-6 and d["loss_type"] == loss and d["mode"] == mode)
            y = r["iqm_final_return"]
            ys.append(y)
            lo.append(max(0.0, y - r["ci95_low"]))
            hi.append(max(0.0, r["ci95_high"] - y))
        ax.bar(x + (i - 1.5) * w, ys, w, yerr=[lo, hi], capsize=1.2, error_kw=dict(lw=0.7),
               color=col, label=lbl, alpha=0.92)
    ax.set_xticks(x); ax.set_xticklabels(["0.50", "0.80", "0.95", "1.00"])
    ax.set_ylim(0, 1.52)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(r"(a) U-Wall $K=16$ ($2\times 2$, $\beta=10$)")
    ax.set_xlabel(r"GAE $\lambda$")
    ax.set_ylabel("IQM return (95% CI)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.6, ncol=1)

    # (b) Acrobot Sign & Scale Invariance (height potential, beta in {-10, 0, 1, 10, 50})
    ax = axes[1]
    betas = [-10.0, 0.0, 1.0, 10.0, 50.0]
    ac_curves = [
        ("ppo_clip", "standard_pbrs", "PPO-Clip + Std", "#D55E00", ":"),
        ("spo", "standard_pbrs", "SPO + Std", "#E69F00", "-."),
        ("bipo_chi2_rb", "standard_pbrs", r"BIPO-$\chi^2$-RB + Std", "#56B4E9", "--"),
        ("ppo_clip", "aprp", "PPO-Clip + APRP", "#CC79A7", "-."),
        ("bipo_chi2_rb", "aprp", r"BIPO-$\chi^2$-RB + APRP", "#0072B2", "-"),
    ]
    for loss, mode, lbl, col, ls in ac_curves:
        ys, lo, hi = [], [], []
        for b in betas:
            r = next(d for d in ac if d["beta"] == b and d["loss_type"] == loss and d["mode"] == mode)
            y = r["iqm_final_return"]
            ys.append(y)
            lo.append(max(0.0, y - r["ci95_low"]))
            hi.append(max(0.0, r["ci95_high"] - y))
        ax.errorbar(range(len(betas)), ys, yerr=[lo, hi], marker="o", ms=2.8, capsize=1.5, lw=1.3,
                    color=col, ls=ls, label=lbl)
    ax.set_xticks(range(len(betas))); ax.set_xticklabels([str(int(b)) for b in betas])
    ax.set_ylim(-530, -40)
    ax.set_title(r"(b) Acrobot sign & scale ($\beta$)")
    ax.set_xlabel(r"Potential scale $\beta$")
    ax.set_ylabel("IQM return (95% CI)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              loc="lower right", fontsize=5.6, handlelength=1.3)

    # (c) 50-point IQM learning curves at UWall K=16, deceptive, beta=10, lambda=0.80
    ax = axes[2]
    for loss, mode, lbl, col, ls in ARMS:
        r = next(d for d in sub if abs(d["lam"] - 0.80) < 1e-6 and d["loss_type"] == loss and d["mode"] == mode)
        c = r["learning_curve_50"]
        xs = c["updates"]
        ax.plot(xs, c["iqm"], color=col, ls=ls, label=lbl)
        ax.fill_between(xs, c["q25"], c["q75"], color=col, alpha=0.12, lw=0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_title(r"(c) U-Wall $K=16$ ($\lambda=0.80, \beta=10$)")
    ax.set_xlabel("Update")
    ax.set_ylabel("IQM true return")
    ax.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.4)

    fig.savefig(os.path.join(PDF_DIR, "fig6_pbrs_complementarity.pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(PNG_DIR, "fig6_pbrs_complementarity.png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved fig6_pbrs_complementarity")


if __name__ == "__main__":
    main()
