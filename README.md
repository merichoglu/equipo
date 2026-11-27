# Baseline Non-Invariance and Potential Leakage in Proximal Policy Optimization

This repository contains the theoretical verification suite, pure-JAX actor-critic benchmark (V1 + V2 unified suites), plotting/table generation scripts, and LaTeX manuscript for **Baseline Non-Invariance and Potential Leakage in Proximal Policy Optimization**.

## Repository Layout

- `src/theory/`: Exact simplex solvers (`PPO-Clip`, `SPO`, `BIPO-chi2`, `BIPO-KL`), symbolic/quadrature verification (`run_theory_experiments.py`, `v2_theory_checks.py`).
- `src/rl/`: Pure-JAX (`jit` + `vmap` + `scan`) environments (`envs.py`), `APRP`/`BC-APRP`/`EB-APRP` (`aprp.py`, `v2_upgrades.py`), continuous Gaussian actor-critic (`continuous_gaussian.py`), ConvNet/Atari benchmarks (`deep_benchmarks.py`), networks (`networks.py`), and training loop (`algorithms.py`).
- `src/experiments/`: Multi-seed (`rliable` IQM + 95% CI) runners:
  - `run_v2_all.py`: Unified V2 suite (`diagnostics_and_controls.json`, `scale_and_tau.json`, `aprp_baselines_and_horizon.json`, `continuous_gaussian.json`, `deep_pixel_and_atari.json`).
  - `run_exp1_large_k.py`, `run_exp2_pbrs.py`, `run_exp3_ablations.py`: V1 scaling and probe suites.
- `tests/`: Six unit and property test files (`test_theory.py`, `test_v2_theory.py`, `test_rl_core.py`, `test_v2_method.py`, `test_v2_continuous.py`, `test_v2_deep.py`).
- `scripts/`: Table/figure generators (`generate_tables.py`, `plot_figures_part1.py`, `plot_v2_figures.py`) and automated paper quality checker (`check_paper.py`).
- `paper/`: Two-column LaTeX source (`main.tex`, `preamble.tex`, `sec_*.tex`, `references.bib`, `figures/`, `tables/`, `build.sh`).

## Environment

All Python commands use the local `.conda_env` interpreter (do not invoke `conda` directly):

```bash
PY="MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python"
```

## Reproducing Tests, Experiments, Figures, Tables, and Paper

```bash
# 1. Run all 6 unit & theoretical verification test suites (sequentially)
for t in test_theory.py test_v2_theory.py test_rl_core.py test_v2_method.py test_v2_continuous.py test_v2_deep.py; do
  MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python tests/$t
done

# 2. Run unified V2 experiment suite (writes to results/v2_all/)
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m src.experiments.run_v2_all --suite all

# 3. Regenerate V2 figures (paper/figures/, results/fig_previews/) and LaTeX tables (paper/tables/)
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_figures_part1.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_v2_figures.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/generate_tables.py

# 4. Build PDF and run automated quality checks
./paper/build.sh
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/check_paper.py
```
