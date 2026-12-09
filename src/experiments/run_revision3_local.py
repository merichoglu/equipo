"""Revision-3 local PyTorch experiments on Apple Silicon (CPU multiprocess).

Closes Revision-3 review items 2 & 6 with full atomic per-seed checkpointing:
  1. btrpo_sweep: BTRPO beta in {0.1, 0.5, 2.0, 20.0} on Hopper-v5 & Walker2d-v5
     (full 1M steps = 488 updates, 6 seeds each; pairs with existing beta=0.05 in results/dgx_final/).
  2. mujoco_ablation: Single-component ablations of unified EQUIPO on Walker2d-v5
     (full 1M steps = 488 updates, 6 seeds each: no_hinge, fix_beta_1, batch_std_scale,
     no_ret_floor, no_ret_rms, no_gls).
  3. minatar_ablation: Single-component ablations of unified EQUIPO on MinAtar freeway
     (1M steps = 976 updates, 6 seeds) and MinAtar breakout (2M steps = 1953 updates, 6 seeds),
     compared at the exact same update horizon against results/dgx_final/ full curves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_ROOT = ROOT / "results" / "v4_revised" / "revision3_local"
SUMMARY_PATH = OUT_ROOT / "summary.json"

MUJOCO_UPDATES = 488          # 1M env steps = 488 * 8 * 256
FREEWAY_UPDATES = 976         # 1M agent steps = 976 * 16 * 64
BREAKOUT_UPDATES = 1953       # 2M agent steps = 1953 * 16 * 64

BTRPO_SWEEP_VARIANTS = {
    "btrpo_01_ret_rms": dict(loss_type="btrpo", btrpo_beta=0.1, ret_rms=True),
    "btrpo_05_ret_rms": dict(loss_type="btrpo", btrpo_beta=0.5, ret_rms=True),
    "btrpo_20_ret_rms": dict(loss_type="btrpo", btrpo_beta=2.0, ret_rms=True),
    "btrpo_200_ret_rms": dict(loss_type="btrpo", btrpo_beta=20.0, ret_rms=True),
}

EQUIPO_V2_CONT_BASE = dict(
    loss_type="equipo_v2",
    ret_rms=True,
    scale_decoupled=True,
    use_gls=True,
    hinge_coef=1.0,
    adapt_beta=True,
    use_batch_std_scale=False,
    use_ret_floor=True,
)

MUJOCO_ABL_VARIANTS = {
    "no_hinge": {**EQUIPO_V2_CONT_BASE, "hinge_coef": 0.0},
    "fix_beta_1": {**EQUIPO_V2_CONT_BASE, "adapt_beta": False},
    "batch_std_scale": {**EQUIPO_V2_CONT_BASE, "use_batch_std_scale": True},
    "no_ret_floor": {**EQUIPO_V2_CONT_BASE, "use_ret_floor": False},
    "no_ret_rms": {**EQUIPO_V2_CONT_BASE, "ret_rms": False},
    "no_gls": {**EQUIPO_V2_CONT_BASE, "use_gls": False},
}

EQUIPO_V2_PIX_BASE = dict(
    loss_type="equipo_v2",
    adv_norm_mode="none",
    center_adv=True,
    return_rms_critic=True,
    use_gls_bc_aprp=True,
    scale_decoupled=True,
    hinge_coef=1.0,
    dual_lr=0.2,
    adapt_beta=True,
    use_batch_std_scale=False,
    use_ret_floor=True,
)

MINATAR_ABL_VARIANTS = {
    "no_hinge": {**EQUIPO_V2_PIX_BASE, "hinge_coef": 0.0},
    "no_ret_floor": {**EQUIPO_V2_PIX_BASE, "use_ret_floor": False},
    "batch_std_scale": {**EQUIPO_V2_PIX_BASE, "use_batch_std_scale": True},
    "fix_beta_1": {**EQUIPO_V2_PIX_BASE, "adapt_beta": False},
    "no_ret_rms": {**EQUIPO_V2_PIX_BASE, "return_rms_critic": False},
}


def iqm_ci(vals, n_boot: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return dict(iqm=float("nan"), ci_low=float("nan"), ci_high=float("nan"), mean=float("nan"), n_finite=0)

    def _iqm(x):
        s = np.sort(x)
        lo, hi = int(np.floor(0.25 * len(s))), int(np.ceil(0.75 * len(s)))
        return float(np.mean(s[lo : max(lo + 1, hi)]))

    rng = np.random.default_rng(seed)
    boots = np.array([_iqm(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return dict(
        iqm=_iqm(arr),
        ci_low=float(np.percentile(boots, 2.5)),
        ci_high=float(np.percentile(boots, 97.5)),
        mean=float(np.mean(arr)),
        n_finite=n,
    )


def seed_file(group: str, env_id: str, variant: str, seed: int) -> Path:
    return OUT_ROOT / group / env_id / variant / f"seed{seed}.json"


def _run_one(task: dict) -> str:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "disable"
    os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

    import torch
    torch.set_num_threads(1)

    group = task["group"]
    env_id = task["env"]
    variant = task["variant"]
    seed = task["seed"]
    path = seed_file(group, env_id, variant, seed)
    if path.exists():
        return f"skip {group}/{env_id}/{variant}/seed{seed}"

    t0 = time.perf_counter()
    if group in ("btrpo_sweep", "mujoco_ablation"):
        from src.experiments.run_dgx_benchmarks import _make_cont_env_fn, run_continuous_seed
        res = run_continuous_seed(
            _make_cont_env_fn("mujoco", env_id),
            seed=seed,
            num_updates=task["num_updates"],
            num_envs=8,
            rollout_len=256,
            **task["kwargs"],
        )
    elif group == "minatar_ablation":
        from src.experiments.run_dgx_benchmarks import _pixel_result
        from src.rl.torch_pixel_ppo import BatchedRealMinAtar, TorchPixelConfig, train_minatar_torch_single_seed
        env = BatchedRealMinAtar(env_id, 16, seed)
        cfg = TorchPixelConfig(
            env_name=env_id,
            num_actions=env.num_actions,
            num_envs=16,
            rollout_len=64,
            num_updates=task["num_updates"],
            **task["kwargs"],
        )
        h = train_minatar_torch_single_seed(cfg, seed=seed, env=env)
        res = _pixel_result(h, task["num_updates"] * 16 * 64)
    else:
        raise ValueError(group)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = dict(config=task, elapsed_sec=elapsed, result=res)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)
    return f"done {group}/{env_id}/{variant}/seed{seed}: final={res['final_return']:.1f} ({elapsed}s)"


def build_tasks(group: str, num_seeds: int) -> list[dict]:
    seeds = list(range(num_seeds))
    tasks = []
    if group in ("btrpo_sweep", "all"):
        for s in seeds:
            for env_id in ("Hopper-v5", "Walker2d-v5"):
                for vname, kw in BTRPO_SWEEP_VARIANTS.items():
                    tasks.append(dict(group="btrpo_sweep", env=env_id, variant=vname,
                                      seed=s, num_updates=MUJOCO_UPDATES, kwargs=kw))
    if group in ("mujoco_ablation", "all"):
        for s in seeds:
            for vname, kw in MUJOCO_ABL_VARIANTS.items():
                tasks.append(dict(group="mujoco_ablation", env="Walker2d-v5", variant=vname,
                                  seed=s, num_updates=MUJOCO_UPDATES, kwargs=kw))
    if group in ("minatar_ablation", "all"):
        for env_id, n_upd in (("freeway", FREEWAY_UPDATES), ("breakout", BREAKOUT_UPDATES)):
            for s in seeds:
                for vname, kw in MINATAR_ABL_VARIANTS.items():
                    tasks.append(dict(group="minatar_ablation", env=env_id, variant=vname,
                                      seed=s, num_updates=n_upd, kwargs=kw))
    return tasks


def write_summary(num_seeds: int = 6):
    rows = []
    # 1. Include reference baselines from results/dgx_final for direct apples-to-apples comparison
    dgx_root = ROOT / "results" / "dgx_final"
    # BTRPO beta=0.05 reference (10 seeds)
    for env_id in ("Hopper-v5", "Walker2d-v5"):
        vals = []
        for s in range(10):
            p = dgx_root / "mujoco" / env_id / "btrpo_005_ret_rms" / f"seed{s}.json"
            if p.exists():
                vals.append(json.loads(p.read_text())["result"]["final_return"])
        if vals:
            rows.append(dict(group="btrpo_sweep", env=env_id, variant="btrpo_005_ret_rms_ref",
                             num_seeds=len(vals), num_updates=MUJOCO_UPDATES,
                             final_return=iqm_ci(vals), per_seed=vals))
    # Walker2d full equipo_v2 reference (20 seeds + matched 0..5)
    w_all = [json.loads((dgx_root / "mujoco" / "Walker2d-v5" / "equipo_v2" / f"seed{s}.json").read_text())["result"]["final_return"]
             for s in range(20)]
    rows.append(dict(group="mujoco_ablation", env="Walker2d-v5", variant="full_equipo_v2_20seed_ref",
                     num_seeds=20, num_updates=MUJOCO_UPDATES, final_return=iqm_ci(w_all), per_seed=w_all))
    rows.append(dict(group="mujoco_ablation", env="Walker2d-v5", variant="full_equipo_v2_6seed_ref",
                     num_seeds=num_seeds, num_updates=MUJOCO_UPDATES, final_return=iqm_ci(w_all[:num_seeds]),
                     per_seed=w_all[:num_seeds]))
    # MinAtar matched-horizon references from full DGX curves
    for env_id, n_upd in (("freeway", FREEWAY_UPDATES), ("breakout", BREAKOUT_UPDATES)):
        for m in ("ppo_clip", "kl_ppo_adaptive_ret_rms", "equipo_v2"):
            vals_all = []
            for s in range(10):
                p = dgx_root / "minatar" / env_id / m / f"seed{s}.json"
                if p.exists():
                    curve = json.loads(p.read_text())["result"]["curve"][:n_upd]
                    tail = max(1, len(curve) // 5)
                    vals_all.append(float(np.mean(curve[-tail:])))
            if vals_all:
                rows.append(dict(group="minatar_ablation", env=env_id, variant=f"{m}_ref_10seed",
                                 num_seeds=len(vals_all), num_updates=n_upd,
                                 final_return=iqm_ci(vals_all), per_seed=vals_all))
                if m == "equipo_v2":
                    rows.append(dict(group="minatar_ablation", env=env_id, variant="full_equipo_v2_6seed_ref",
                                     num_seeds=num_seeds, num_updates=n_upd,
                                     final_return=iqm_ci(vals_all[:num_seeds]), per_seed=vals_all[:num_seeds]))

    # 2. Collect all completed local revision3_local cells
    if OUT_ROOT.exists():
        for gdir in sorted(OUT_ROOT.iterdir()):
            if not gdir.is_dir():
                continue
            for edir in sorted(gdir.iterdir()):
                if not edir.is_dir():
                    continue
                for vdir in sorted(edir.iterdir()):
                    if not vdir.is_dir():
                        continue
                    sfiles = sorted(vdir.glob("seed*.json"), key=lambda p: int(p.stem[4:]))
                    if not sfiles:
                        continue
                    vals, kls, clips = [], [], []
                    n_upd = None
                    for sf in sfiles:
                        d = json.loads(sf.read_text())
                        n_upd = d["config"]["num_updates"]
                        vals.append(float(d["result"]["final_return"]))
                        if "exact_kl_curve" in d["result"]:
                            c = d["result"]["exact_kl_curve"]
                            kls.append(float(np.mean(c[-max(1, len(c) // 5):])))
                        if "mean_frac_clipped" in d["result"]:
                            clips.append(float(d["result"]["mean_frac_clipped"]))
                    row = dict(
                        group=gdir.name, env=edir.name, variant=vdir.name,
                        num_seeds=len(vals), num_updates=n_upd,
                        final_return=iqm_ci(vals), per_seed=vals,
                    )
                    if kls:
                        row["tail_kl_mean"] = float(np.mean(kls))
                    if clips:
                        row["mean_frac_clipped"] = float(np.mean(clips))
                    rows.append(row)

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(dict(rows=rows), indent=2))
    print(f"\n=== Summary ({len(rows)} rows) -> {SUMMARY_PATH} ===", flush=True)
    for r in rows:
        fr = r["final_return"]
        extra = ""
        if "tail_kl_mean" in r:
            extra += f" kl={r['tail_kl_mean']:.4f}"
        if "mean_frac_clipped" in r:
            extra += f" clip={r['mean_frac_clipped']:.3f}"
        print(
            f"  {r['group']:16s} | {r['env']:11s} | {r['variant']:26s} (n={r['num_seeds']:2d}): "
            f"{fr['iqm']:7.1f} [{fr['ci_low']:7.1f}, {fr['ci_high']:7.1f}]{extra}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="btrpo_sweep",
                    choices=("btrpo_sweep", "mujoco_ablation", "minatar_ablation", "all", "summary"))
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.group == "summary":
        write_summary(args.seeds)
        return

    tasks = build_tasks(args.group, args.seeds)
    todo = [t for t in tasks if not seed_file(t["group"], t["env"], t["variant"], t["seed"]).exists()]
    print(f"Group={args.group} | total={len(tasks)} | todo={len(todo)} | workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one, t) for t in todo]
            for i, f in enumerate(as_completed(futs), 1):
                msg = f.result()
                print(f"[{i}/{len(todo)}] {msg}", flush=True)
    print(f"Finished {args.group} in {(time.perf_counter() - t0)/60:.2f} min", flush=True)
    write_summary(args.seeds)


if __name__ == "__main__":
    main()
