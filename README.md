# Broken Symmetries in Proximal Policy Optimization and Equivariant Proximal Optimization

This repository contains the theoretical verification suite, pure-JAX and PyTorch actor-critic benchmarks, plotting and table generation scripts, and LaTeX manuscript for **Broken Symmetries in Proximal Policy Optimization and Equivariant Proximal Optimization** (`EQUIPO`).

## Repository Layout

- `src/theory/`: Exact simplex solvers (`PPO-Clip`, `SPO`, `BIPO-chi2`, `BIPO-KL`), symbolic/quadrature verification (`run_theory_experiments.py`, `v2_theory_checks.py`, `equipo_checks.py`).
- `src/rl/`: Pure-JAX (`jit` + `vmap` + `scan`) environments (`envs.py`), `APRP`/`BC-APRP`/`EB-APRP`/`GLS-BC-APRP` (`aprp.py`, `v2_upgrades.py`), continuous Gaussian actor-critic (`continuous_gaussian.py`), ConvNet MinAtar benchmarks (`deep_benchmarks.py`), PyTorch `ALE/Boxing-v5` Nature-CNN (`torch_pixel_ppo.py`), networks (`networks.py`), and training loop (`algorithms.py`).
- `src/experiments/`: Multi-seed (`rliable` IQM + 95% CI) runners (`run_v3_fixes.py`, `run_equipo.py`, `run_v2_all.py`, `run_exp1_large_k.py`).
- `tests/`: Unit and theoretical verification test suites (`test_equipo.py`, `test_theory.py`, `test_v2_theory.py`, `test_rl_core.py`, `test_v2_method.py`, `test_v2_continuous.py`, `test_v2_deep.py`, `test_torch_pixel.py`).
- `scripts/`: Table/figure generators (`generate_tables.py`, `plot_figures_part1.py`, `plot_v2_figures.py`) and automated paper quality checker (`check_paper.py`).
- `paper/`: Two-column LaTeX source (`main.tex`, `preamble.tex`, `sec_*.tex`, `references.bib`, `figures/`, `tables/`, `build.sh`).

## Environment

All Python commands use the local `.conda_env` interpreter:

```bash
PY="OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python"
```

## Reproducing Tests, Figures, Tables, and Paper

```bash
# 1. Run all unit & theoretical verification tests (single sequential process)
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m pytest tests/

# 2. Regenerate figures (paper/figures/, results/fig_previews/) and LaTeX tables (paper/tables/)
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_figures_part1.py
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_v2_figures.py
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/generate_tables.py

# 3. Build PDF and run automated quality checks
./paper/build.sh
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/check_paper.py
```
