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
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.8,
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
    "ppo_clip_ret_rms": "#E66101",
    "spo": "#E69F00",
    "spo_ret_rms": "#E69F00",
    "kl_ppo": "#CC79A7",
    "kl_ppo_adaptive_ret_rms": "#984EA3",
    "bppo": "#8C564B",
    "bppo_ret_rms": "#8C564B",
    "btrpo": "#7F7F7F",
    "bipo_chi2": "#56B4E9",
    "bipo_chi2_sampled": "#56B4E9",
    "bipo_chi2_rb": "#0072B2",
    "bipo_chi2_rb_adaptive": "#0072B2",
    "bipo_kl_rb": "#009E73",
    "equipo_coupled": "#737373",
    "equipo": "#111111",
    "equipo_v2": "#111111",
}

LBL = {
    "ppo_clip": "PPO-Clip",
    "ppo_clip_klstop": "PPO-Clip+KL-Stop",
    "spo": "SPO",
    "kl_ppo": "Fixed-KL PPO",
    "kl_ppo_adaptive_ret_rms": "Adap.-KL+Ret-RMS",
    "bppo": "BPPO",
    "btrpo": "BTRPO",
    "bipo_chi2": r"BIPO-$\chi^2$ (Samp.)",
    "bipo_chi2_rb": r"BIPO-$\chi^2$-RB",
    "bipo_kl_rb": "BIPO-KL-RB",
    "equipo": "EQUIPO (Ours)",
}


def load_json(rel: str) -> dict:
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def index_dgx_final(dgx: dict) -> dict:
    out = {}
    for row in dgx["rows"]:
        key = (row["suite"], row["env"], row["method"])
        prev = out.get(key)
        if prev is None or len(row["seeds"]) > len(prev["seeds"]):
            out[key] = row
    return out


def save_fig(fig, stem: str):
    fig.savefig(os.path.join(PDF_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(PNG_DIR, f"{stem}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 3: Matched-Rollout Drift, Bandit K=64 Const Shift, & Cloned Bandit
# ----------------------------------------------------------------------
def make_fig3():
    pc = load_json("results/v4_revised/proof_checks.json")
    lc = load_json("results/v4_revised/local_core_suite.json")
    v2sym = load_json("results/v4_revised/equipo_v2_symmetry_suite.json")
    rev2 = load_json("results/v4_revised/revision2_suite.json")
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")

    mr_inf = {(r["method"], r["db"]): r["cos_sim"] for r in pc["matched_rollout_drift"]["rows"] if str(r["B"]) == "inf"}
    cs_rows = {(r["method"], r["db"]): r["final_return"] for r in lc["exact_shift_invariance_bandit"] if r["regime"] == "const_shift"}
    cs_v2 = {r["db"]: r["final_return"] for r in v2sym["bandit_const_shift"]}
    cs_adkl = {r["db"]: r["final_return"] for r in rev2["adkl_bandit_const"]}
    cb = {(r["K"], r["method"], r["db"]): r for r in d0["cloned_bandit"]}
    cb_rev2 = {(r["K"], r["method"], r["db"]): r for r in rev2["cloned_bandit_rev2"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.38), constrained_layout=True)

    dbs = [-5.0, -2.0, 0.0, 2.0, 5.0]
    for m, ls in [("ppo_clip", ":"), ("spo", "-"), ("bppo", "-"), ("btrpo", "--"), ("bipo_chi2_rb", "-."), ("equipo", "-")]:
        ys = [1.0 if db == 0.0 else mr_inf[(m, db)] for db in dbs]
        lw = 2.2 if m == "equipo" else 1.4
        axes[0].plot(dbs, ys, marker="o", ms=3.8, lw=lw, ls=ls, color=C[m], label=LBL[m])
    axes[0].set_title(r"(a) Matched Rollout Cosine ($B=\infty$)")
    axes[0].set_xlabel(r"Baseline shift $\Delta b$")
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.1)

    dbs_c = [-5.0, 0.0, 5.0]
    for src, lbl, col, ls in [
        ([cs_rows[("ppo_clip_uncentered", db)] for db in dbs_c], "PPO-Clip (Uncentered)", C["ppo_clip"], "-"),
        ([cs_adkl[db] for db in dbs_c], "Adap.-KL+Ret-RMS", C["kl_ppo_adaptive_ret_rms"], "-."),
        ([cs_rows[("equipo", db)] for db in dbs_c], r"Coupled-$\tau$ EQUIPO", C["equipo_coupled"], "--"),
        ([cs_v2[db] for db in dbs_c], "EQUIPO (Ours)", C["equipo"], "-"),
    ]:
        iqm = [d["iqm"] for d in src]
        lo = [d["ci_low"] for d in src]
        hi = [d["ci_high"] for d in src]
        lw = 2.2 if lbl == "EQUIPO (Ours)" else 1.4
        axes[1].plot(dbs_c, iqm, marker="s", ms=4.2, lw=lw, ls=ls, color=col, label=lbl)
        axes[1].fill_between(dbs_c, lo, hi, color=col, alpha=0.12)
    axes[1].set_title(r"(b) Bandit K=64 Constant Shift (20 seeds)")
    axes[1].set_xlabel(r"Constant shift $b_0$")
    axes[1].set_ylabel("Final return (IQM)")
    axes[1].set_ylim(14.0, 56.0)
    axes[1].legend(loc="lower center", frameon=True, framealpha=0.88, fontsize=5.9)

    Ks = [4, 16, 64, 128]
    for m, src_map, ls in [
        ("ppo_clip", cb, ":"),
        ("ppo_clip_klstop", cb, "--"),
        ("spo", cb, "-"),
        ("bipo_chi2", cb, "--"),
        ("bipo_chi2_rb", cb, "-."),
        ("kl_ppo_adaptive_ret_rms", cb_rev2, "-."),
        ("equipo_v2", cb_rev2, "-"),
    ]:
        iqm = [src_map[(K, m, 3.0)]["optimality_gap"]["iqm"] for K in Ks]
        lo = [src_map[(K, m, 3.0)]["optimality_gap"]["ci_low"] for K in Ks]
        hi = [src_map[(K, m, 3.0)]["optimality_gap"]["ci_high"] for K in Ks]
        lw = 2.2 if m == "equipo_v2" else 1.4
        lbl = "EQUIPO (Ours)" if m == "equipo_v2" else LBL[m]
        axes[2].plot(Ks, iqm, marker="^", ms=4, lw=lw, ls=ls, color=C[m], label=lbl)
        axes[2].fill_between(Ks, lo, hi, color=C[m], alpha=0.11)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(Ks)
    axes[2].set_xticklabels([str(k) for k in Ks])
    axes[2].set_title(r"(c) Cloned-Action Bandit Gap ($\Delta b=+3.0$)")
    axes[2].set_xlabel(r"Action cardinality $K$")
    axes[2].set_ylabel(r"Optimality gap ($\downarrow$)")
    axes[2].set_ylim(-1.5, 48.0)
    axes[2].legend(loc="upper left", frameon=True, framealpha=0.90, fontsize=5.3, ncol=2)

    save_fig(fig, "fig3_bandit_k_and_bias")


# ----------------------------------------------------------------------
# Fig 4: Lagged Pendulum, All-14-Task Scale-Decoupling Gain, & Reward Scale
# ----------------------------------------------------------------------
def make_fig4():
    phys = load_json("results/exp1_large_k/physics_k_scaling.json")["conditions"]
    sa = load_json("results/v3_final/suite_a_diagnostics_and_discrete.json")
    seq = load_json("results/v3_final/suite_equipo.json")
    v2sym = load_json("results/v4_revised/equipo_v2_symmetry_suite.json")
    rev2 = load_json("results/v4_revised/revision2_suite.json")
    dgx = index_dgx_final(load_json("results/dgx_final/summary.json"))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.45), constrained_layout=True)

    Ks = [5, 11, 21, 41, 81]
    dc_e = {(r["K"], r["regime"], r["method"]): r["final_return"] for r in seq["discretized_pendulum"]}
    dc_v2 = {(r["K"], r["regime"]): r["final_return"] for r in v2sym["discretized_pendulum"]}
    dc_adkl = {(r["K"], r["regime"]): r["final_return"] for r in rev2["adkl_pendulum"]}
    for m in ["ppo_clip", "spo", "bipo_chi2_rb"]:
        iqm = [phys[f"pendulum|K={K}|lag_bias|{m}"]["iqm_final_return"] for K in Ks]
        lo = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_low"] for K in Ks]
        hi = [phys[f"pendulum|K={K}|lag_bias|{m}"]["ci95_high"] for K in Ks]
        axes[0].plot(Ks, iqm, marker="o", ms=3.8, lw=1.4, color=C[m], label=LBL[m])
        axes[0].fill_between(Ks, lo, hi, color=C[m], alpha=0.09)
    for m in ["bppo", "btrpo"]:
        iqm = [dc_e[(K, "lag_bias", m)]["iqm"] for K in Ks]
        lo = [dc_e[(K, "lag_bias", m)]["ci_low"] for K in Ks]
        hi = [dc_e[(K, "lag_bias", m)]["ci_high"] for K in Ks]
        axes[0].plot(Ks, iqm, marker="s", ms=3.5, lw=1.3, color=C[m], label=LBL[m])
        axes[0].fill_between(Ks, lo, hi, color=C[m], alpha=0.09)
    Ks_v2 = [5, 41, 81]
    for src, col, lbl, lw, ls in [
        (dc_adkl, C["kl_ppo_adaptive_ret_rms"], "Adap.-KL+Ret-RMS", 1.6, "-."),
        (dc_v2, C["equipo"], "EQUIPO (Ours)", 2.2, "-"),
    ]:
        iqm = [src[(K, "lag_bias")]["iqm"] for K in Ks_v2]
        lo = [src[(K, "lag_bias")]["ci_low"] for K in Ks_v2]
        hi = [src[(K, "lag_bias")]["ci_high"] for K in Ks_v2]
        axes[0].plot(Ks_v2, iqm, marker="s", ms=4.2, lw=lw, ls=ls, color=col, label=lbl)
        axes[0].fill_between(Ks_v2, lo, hi, color=col, alpha=0.13)
    axes[0].set_title(r"(a) Lagged Pendulum vs. $K$ (20 seeds)")
    axes[0].set_xlabel(r"Torque bins $K$")
    axes[0].set_ylabel("Final return (IQM)")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=5.6, ncol=2)

    # Panel (b): ALL 14 large-scale tasks (min-max normalized across Table 7 methods)
    all14 = [
        ("mujoco", "Hopper-v5", "Hop"),
        ("mujoco", "HalfCheetah-v5", "Cht"),
        ("mujoco", "Walker2d-v5", "Wlk"),
        ("mujoco", "Ant-v5", "Ant"),
        ("mujoco", "Humanoid-v5", "Hum"),
        ("mujoco", "Swimmer-v5", "Swm"),
        ("minatar", "breakout", "mBrk"),
        ("minatar", "asterix", "mAst"),
        ("minatar", "seaquest", "mSea"),
        ("minatar", "space_invaders", "mSpc"),
        ("minatar", "freeway", "mFrw"),
        ("atari", "ALE/Breakout-v5", "aBrk"),
        ("atari", "ALE/Pong-v5", "aPng"),
        ("atari", "ALE/Boxing-v5", "aBox"),
    ]
    muj_ms = ["ppo_clip", "ppo_clip_cleanrl", "ppo_clip_ret_rms", "kl_ppo_adaptive_ret_rms",
              "spo_ret_rms", "bppo_ret_rms", "btrpo_005_ret_rms", "equipo", "equipo_v2"]
    pix_ms = ["ppo_clip", "ppo_clip_ret_rms", "kl_ppo_adaptive_ret_rms",
              "spo_ret_rms", "bppo_ret_rms", "btrpo_005_ret_rms", "equipo", "equipo_v2"]

    norm_coupled, norm_unified = [], []
    for su, env, _ in all14:
        ms = muj_ms if su == "mujoco" else pix_ms
        vals = [dgx[(su, env, m)]["final_return"]["iqm"] for m in ms]
        lo_v, hi_v = min(vals), max(vals)
        span = max(hi_v - lo_v, 1e-8)
        norm_coupled.append(100.0 * (dgx[(su, env, "equipo")]["final_return"]["iqm"] - lo_v) / span)
        norm_unified.append(100.0 * (dgx[(su, env, "equipo_v2")]["final_return"]["iqm"] - lo_v) / span)

    x_b = np.arange(len(all14))
    w_b = 0.38
    axes[1].bar(x_b - w_b / 2, norm_coupled, width=w_b, color=C["btrpo"], alpha=0.85, label=r"Coupled-$\tau$ EQUIPO")
    axes[1].bar(x_b + w_b / 2, norm_unified, width=w_b, color=C["equipo"], alpha=0.92, label="EQUIPO (Ours)")
    axes[1].axvline(5.5, ls=":", lw=0.9, color="#888888")
    axes[1].axvline(10.5, ls=":", lw=0.9, color="#888888")
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels([lbl for _, _, lbl in all14], rotation=48, ha="right", fontsize=6.2)
    axes[1].set_ylim(0.0, 118.0)
    axes[1].set_title(r"(b) Scale-Decoupling Gain (All 14 Tasks)")
    axes[1].set_ylabel("Min-max norm. score (%)")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=5.8)

    # Panel (c): 10,000x Reward-Scale Pendulum
    rs_a = {(r["c"], r["method"]): r["final_return"] for r in sa["reward_scale_full_pipeline"]}
    rs_e = {(r["c"], r["method"]): r["final_return"] for r in seq["reward_scale_pendulum"]}
    rs_v2 = {r["c"]: r["final_return"] for r in v2sym["reward_scale_pendulum"]}
    rs_adkl = {r["c"]: r["final_return"] for r in rev2["adkl_reward_scale"]}
    rs = {**rs_a, **rs_e}
    cs = [0.01, 1.0, 100.0]
    x = np.arange(len(cs))
    w = 0.135
    methods = [
        ("ppo_clip_klstop_unscaled", "PPO+KL-Stop", C["ppo_clip_klstop"]),
        ("bipo_chi2_rb_none_tau1", r"BIPO-RB ($\tau{=}1$)", C["bipo_chi2"]),
        ("bppo", "BPPO", C["bppo"]),
        ("btrpo", "BTRPO", C["btrpo"]),
        ("kl_ppo_adaptive_ret_rms", "Adap.-KL+RMS", C["kl_ppo_adaptive_ret_rms"]),
        ("equipo_v2", "EQUIPO (Ours)", C["equipo"]),
    ]
    for i, (mk, ml, col) in enumerate(methods):
        def _gv(c):
            if mk == "equipo_v2":
                return rs_v2[c]["iqm"]
            if mk == "kl_ppo_adaptive_ret_rms":
                return rs_adkl[c]["iqm"]
            return rs[(c, mk)]["iqm"]
        axes[2].bar(x + (i - 2.5) * w, [_gv(c) for c in cs], width=w, color=col, label=ml, alpha=0.92)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r"$c=0.01$", r"$c=1.0$", r"$c=100$"])
    axes[2].set_title(r"(c) Reward-Scale Equivariance (20 seeds)")
    axes[2].set_ylabel("Unscaled return (IQM)")
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=5.8, ncol=2)

    save_fig(fig, "fig4_pendulum_scaling")


# ----------------------------------------------------------------------
# Fig 5: 360-Seed MuJoCo Stress Suite, Natural PPO Clipping, & Overfitting
# ----------------------------------------------------------------------
def make_fig5():
    stress = load_json("results/dgx_stress/summary.json")["rows"]
    st_map = {(r["stress"], r["env"], r["method"]): r["final_return"]["iqm"] for r in stress}
    lc = load_json("results/v4_revised/local_core_suite.json")
    d4 = load_json("results/v2_all/deep_pixel_and_atari.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.38), constrained_layout=True)

    st_methods = [
        ("ppo_clip", "PPO-Clip", C["ppo_clip"]),
        ("ppo_clip_ret_rms", "PPO+Ret-RMS", C["bipo_chi2_rb"]),
        ("spo_ret_rms", "SPO+Ret-RMS", C["spo"]),
        ("bppo_ret_rms", "BPPO+Ret-RMS", C["bppo"]),
        ("kl_ppo_adaptive_ret_rms", "Adap.-KL+RMS", C["kl_ppo_adaptive_ret_rms"]),
        ("equipo_v2", "EQUIPO (Ours)", C["equipo"]),
    ]
    st_groups = [
        ("scale100", r"$100{\times}$ Scale"),
        ("deceptive_pbrs", "Decep. PBRS"),
        ("state_shift", "State Shift"),
        ("mean", "Overall"),
    ]
    best_per = {}
    for s in ("scale100", "deceptive_pbrs", "state_shift"):
        for e in ("Hopper-v5", "Walker2d-v5"):
            best_per[(s, e)] = max(st_map[(s, e, mk)] for mk, _, _ in st_methods)

    x = np.arange(len(st_groups))
    w = 0.135
    for i, (mk, ml, col) in enumerate(st_methods):
        ys = []
        for gk, _ in st_groups:
            if gk == "mean":
                pcts = [100.0 * st_map[(s, e, mk)] / best_per[(s, e)]
                        for s in ("scale100", "deceptive_pbrs", "state_shift")
                        for e in ("Hopper-v5", "Walker2d-v5")]
                ys.append(float(np.mean(pcts)))
            else:
                pcts = [100.0 * st_map[(gk, e, mk)] / best_per[(gk, e)] for e in ("Hopper-v5", "Walker2d-v5")]
                ys.append(float(np.mean(pcts)))
        axes[0].bar(x + (i - 2.5) * w, ys, width=w, color=col, label=ml, alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([gl for _, gl in st_groups], fontsize=7.4)
    axes[0].set_ylim(0.0, 118.0)
    axes[0].set_title(r"(a) MuJoCo-v5 Stress Suite (360 seeds)")
    axes[0].set_ylabel("% of best method")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=5.7, ncol=2)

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
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.88, fontsize=5.9)

    ov = {(r["env"], r["method"], r["actor_epochs"]): r["final_return"] for r in d4["overfit"]}
    epochs = [1, 4, 8, 16, 32]
    for m, col, lbl in [
        ("ppo_clip", C["ppo_clip"], "PPO-Clip"),
        ("spo", C["spo"], "SPO"),
        ("bipo_chi2_rb_nndiff", C["bipo_chi2_rb"], r"BIPO-$\chi^2$-RB"),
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
    axes[2].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=6.5)

    save_fig(fig, "fig5_ablations_and_coldstart")


# ----------------------------------------------------------------------
# Fig 6: 40-Seed UWall Complementarity (+ Adaptive-KL), IV-APRP, Acrobot
# ----------------------------------------------------------------------
def make_fig6():
    d0 = load_json("results/v2_all/diagnostics_and_controls.json")
    d2 = load_json("results/v2_all/aprp_baselines_and_horizon.json")
    seq = load_json("results/v3_final/suite_equipo.json")
    v2sym = load_json("results/v4_revised/equipo_v2_symmetry_suite.json")
    rev2 = load_json("results/v4_revised/revision2_suite.json")

    uw40 = {(r["lam"], r["method"], r["mode"]): r for r in d0["uwall_40seed"]}
    uw_eq = {(r["lam"], r["method"]): r for r in seq["uwall_k16_lambda_40seed"]}
    uw_v2 = {r["lam"]: r for r in v2sym["uwall_k16_lambda_40seed"]}
    uw_adkl = {r["lam"]: r for r in rev2["adkl_uwall_40seed"]}
    bas = {(r["task"], r["beta"], r["method"], r["loss"]): r["final_return"] for r in d2["baselines"]}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.38), constrained_layout=True)

    lams = [0.5, 0.8, 0.95, 1.0]
    combos = [
        ("v2", "ppo_clip", "standard_pbrs", C["ppo_clip"], ":", "PPO-Clip + Std PBRS"),
        ("eq", "bppo", None, C["bppo"], "--", "BPPO + Std PBRS"),
        ("eq", "btrpo", None, C["btrpo"], ":", "BTRPO + Std PBRS"),
        ("adkl", "kl_ppo_adaptive_ret_rms", None, C["kl_ppo_adaptive_ret_rms"], "-.", "Adap.-KL+Ret-RMS"),
        ("eq", "equipo", None, C["equipo_coupled"], "--", r"Coupled-$\tau$ EQUIPO"),
        ("v2sym", "equipo_v2", None, C["equipo"], "-", "EQUIPO (Ours)"),
    ]
    for src, m, mode, col, ls, lbl in combos:
        def _get(lam):
            if src == "v2sym":
                return uw_v2[lam]["final_return"]
            if src == "adkl":
                return uw_adkl[lam]["final_return"]
            if src == "v2":
                return uw40[(lam, m, mode)]["final_return"]
            return uw_eq[(lam, m)]["final_return"]
        iqm = [_get(lam)["iqm"] for lam in lams]
        lo = [_get(lam)["ci_low"] for lam in lams]
        hi = [_get(lam)["ci_high"] for lam in lams]
        lw = 2.2 if m == "equipo_v2" else 1.4
        axes[0].plot(lams, iqm, marker="o", ms=3.8, lw=lw, color=col, ls=ls, label=lbl)
        if m == "equipo_v2":
            axes[0].fill_between(lams, lo, hi, color=col, alpha=0.14)
    axes[0].set_title(r"(a) 40-Seed UWall K=16 ($\beta=10$)")
    axes[0].set_xlabel(r"GAE parameter $\lambda$")
    axes[0].set_ylabel("Success rate / return (IQM)")
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.88, fontsize=5.7)

    pc = load_json("results/v4_revised/proof_checks.json")
    iv_rows = pc["prop4_iv_aprp"]["rows"]
    Ts = [r["T"] for r in iv_rows]
    axes[1].axhline(2.0, ls=":", lw=1.4, color="#555555", label=r"True $\eta^*=2.0$")
    axes[1].plot(Ts, [r["ols_bc_aprp"] for r in iv_rows], marker="s", ms=4, color=C["bipo_chi2_rb"], label="OLS BC-APRP")
    axes[1].plot(Ts, [r["gls_bc_aprp"] for r in iv_rows], marker="^", ms=4, color=C["bipo_kl_rb"], label="Weighted APRP")
    axes[1].plot(Ts, [r["iv_aprp"] for r in iv_rows], marker="o", ms=4.5, lw=2.2, color=C["equipo"], label="IV-APRP (Ours)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(Ts)
    axes[1].set_xticklabels([str(t) for t in Ts])
    axes[1].set_ylim(1.38, 2.15)
    axes[1].set_title(r"(b) Endogenous MDP $\hat{\eta}$ (Prop. 4)")
    axes[1].set_xlabel(r"Rollout horizon $T$")
    axes[1].set_ylabel(r"Estimated slope $\hat{\eta}$")
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=6.3)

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
    axes[2].legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=6.3)

    save_fig(fig, "fig6_pbrs_complementarity")


def main():
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated Revision-2 fig3..fig6 PDFs and PNG previews.")


if __name__ == "__main__":
    main()
