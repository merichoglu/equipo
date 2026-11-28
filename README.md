# Broken Symmetries in Proximal Policy Optimization and Equivariant Proximal Optimization

This repository contains the theoretical verification suite, pure-JAX and PyTorch actor-critic benchmarks, plotting and table generation scripts, and LaTeX manuscript for **Broken Symmetries in Proximal Policy Optimization and Equivariant Proximal Optimization** (`EQUIPO`).

## Repository Layout

- `src/theory/`: Exact simplex solvers (`PPO-Clip`, `SPO`, `BIPO-chi2`, `BIPO-KL`), symbolic/quadrature verification (`run_theory_experiments.py`, `v2_theory_checks.py`, `equipo_checks.py`).
- `src/rl/`: Pure-JAX (`jit` + `vmap` + `scan`) environments (`envs.py`), `APRP`/`BC-APRP`/`GLS-BC-APRP`/`IV-APRP` (`aprp.py`, `v2_upgrades.py`), continuous Gaussian actor-critic (`continuous_gaussian.py`), ConvNet MinAtar benchmarks (`deep_benchmarks.py`), PyTorch `ALE/Boxing-v5` Nature-CNN (`torch_pixel_ppo.py`), networks (`networks.py`), and training loop (`algorithms.py`).
- `src/experiments/`: Local verification & ablation suites (`run_v4_local.py`, `run_v3_fixes.py`, `run_equipo.py`, `run_v2_all.py`, `run_exp1_large_k.py`) and DGX benchmark runner (`run_dgx_benchmarks.py`).
- `tests/`: Unit and theoretical verification test suites (`test_equipo.py`, `test_theory.py`, `test_v2_theory.py`, `test_rl_core.py`, `test_v2_method.py`, `test_v2_continuous.py`, `test_v2_deep.py`, `test_torch_pixel.py`).
- `scripts/`: Proof verifier (`verify_all_proofs.py`), DGX end-to-end launcher (`run_dgx_all.sh`), table/figure generators (`generate_tables.py`, `plot_figures_part1.py`, `plot_v2_figures.py`), and automated paper quality checker (`check_paper.py`).
- `paper/`: Two-column LaTeX source (`main.tex`, `preamble.tex`, `sec_*.tex`, `references.bib`, `figures/`, `tables/`, `build.sh`).

## Local Verification & Paper Build

All Python commands run sequentially (one process at a time) using the local `.conda_env` interpreter:

```bash
PY="OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python3"

# 1. Verify all mathematical proofs numerically
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ./.conda_env/bin/python3 scripts/verify_all_proofs.py

# 2. Run unit & theoretical verification tests sequentially
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ./.conda_env/bin/python3 tests/test_equipo.py
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ./.conda_env/bin/python3 tests/test_theory.py
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ./.conda_env/bin/python3 tests/test_v2_theory.py
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ./.conda_env/bin/python3 tests/test_torch_pixel.py

# 3. Regenerate synced LaTeX tables, figures, PDF, and quality checks
./.conda_env/bin/python3 scripts/generate_tables.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python3 scripts/plot_v2_figures.py
./paper/build.sh
./.conda_env/bin/python3 scripts/check_paper.py
```

## Running Full Compute Benchmarks on NVIDIA DGX (`tmux`)

After pushing this repository to GitHub and cloning it on your DGX node, you can run the full zero-touch benchmark suite (`MuJoCo-v5`, `dm_control`, `MinAtar`, and `10M`-frame `Atari`) inside a detached `tmux` session:

```bash
# 1. Clone on the DGX and start a tmux session
git clone <your-github-repo-url> th_rl && cd th_rl
tmux new -s equipo

# 2. Optional 1-minute local/DGX smoke check before launching the full run
bash scripts/run_dgx_all.sh --smoke-local

# 3. Launch the full end-to-end DGX benchmark suite (logs to logs/dgx_run.log, results to results/dgx_final/)
bash scripts/run_dgx_all.sh
```

You can detach from `tmux` with `Ctrl-b d` and reattach anytime with `tmux attach -t equipo`. The script automatically installs missing benchmark dependencies (`mujoco`, `dm_control`, `minatar`, `ale-py`, `gymnasium[mujoco,atari]`) if needed, skips any suite whose output JSON already exists on resume, and writes final aggregated IQM + 95% CI JSONs into `results/dgx_final/`.
