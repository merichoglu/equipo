# EQUIPO

Code and paper for *Broken Symmetries in Proximal Policy Optimization and Equivariant Proximal Optimization*.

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

The DGX grid covers MuJoCo-v5 (1M steps), dm_control (1M steps), real MinAtar (5M steps) and Atari (10M frames). It runs as single-threaded worker processes, one task per (suite, env, method, seed), and stops by itself at a deadline (135 h by default).

```bash
# 1. Clone on the DGX, create the env, start a tmux session and activate the env inside it
git clone <your-github-repo-url> EQUIPO && cd EQUIPO
conda env create -f environment_dgx.yml
tmux new -s equipo
conda activate equipo

# 2. Smoke run: one short seed of every task (results/dgx_smoke/), then a projection of the full run time
bash scripts/run_dgx_all.sh --smoke

# 3. Full run (results/dgx_final/). After a crash or reboot, run the same command again.
bash scripts/run_dgx_all.sh
```

Detach from `tmux` with `Ctrl-b d` and reattach with `tmux attach -t equipo`. Logs go to `logs/` (one log per task under `logs/tasks_full/`). Finished seeds are skipped on a rerun. At the end the script writes `results/dgx_final/summary.json` (IQM and 95% CI over the seeds that every method finished) and prints the `git add` command for the results.
