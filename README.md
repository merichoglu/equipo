# Baseline Non-Invariance and Potential Leakage in Proximal Policy Optimization

This repository contains the theoretical verification suite, pure-JAX actor-critic benchmark, plotting/table generation scripts, and LaTeX manuscript for **Baseline Non-Invariance and Potential Leakage in Proximal Policy Optimization**.

## Repository Layout

- `src/theory/`: Exact simplex solvers (`PPO-Clip`, `SPO`, `BIPO-chi2`, `BIPO-KL`), symbolic/quadrature verification of PBRS--GAE leakage and Gaussian noise drift, and $7\times 7$ U-Wall tabular trajectories (`run_theory_experiments.py`).
- `src/rl/`: Pure-JAX (`jit` + `vmap` + `scan`) environments (`envs.py`: `ContextualBandit`, `DiscretizedPendulum`, `CartPole`, `Acrobot`, `UWallGridWorld`, `MountainCarSparse`), `APRP`/`EB-APRP` projection (`aprp.py`), Flax actor-critic networks (`networks.py`), and training loop (`algorithms.py`).
- `src/experiments/`: Multi-seed (`20` seeds, `rliable` IQM + 95% CI) experiment runners:
  - `run_exp1_large_k.py` (Bandit $K \in \{4..128\}$ & bias, Pendulum $K \in \{5..81\}$ clean vs. `lag_bias`, CartPole $K \in \{2, 11\}$)
  - `run_exp2_pbrs.py` (U-Wall $K=4,16$ factorial & $\lambda$-sweep, Acrobot, CartPole, MountainCarSparse)
  - `run_exp3_ablations.py` (Probe 3A scalar normalizers, Probe 3B multi-epoch noise overfitting, Probe 3C cold-start vs. deceptive tradeoff)
- `tests/`: Unit and property tests (`test_theory.py`, `test_rl_core.py`) runnable via `.conda_env/bin/python`.
- `scripts/`: Figure/table generators (`plot_figures_part1.py`, `plot_figure6_pbrs.py`, `generate_tables.py`) and automated paper quality checker (`check_paper.py`).
- `paper/`: Two-column LaTeX source (`main.tex`, `preamble.tex`, `sec_*.tex`, `references.bib`, `figures/`, `tables/`, `build.sh`).

## Environment

All Python commands use the local `.conda_env` interpreter (do not invoke `conda` directly):

```bash
PY="MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python"
```

## Reproducing Tests, Experiments, Figures, and Tables

```bash
# 1. Run unit & theoretical verification tests
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python tests/test_theory.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python tests/test_rl_core.py

# 2. Run theory & neural experiment suites (writes to results/)
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m src.theory.run_theory_experiments
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m src.experiments.run_exp1_large_k
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m src.experiments.run_exp2_pbrs
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python -m src.experiments.run_exp3_ablations

# 3. Regenerate figures and LaTeX tables
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_figures_part1.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/plot_figure6_pbrs.py
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/generate_tables.py
```

## Building and Checking the Paper

```bash
./paper/build.sh
MPLCONFIGDIR=/tmp/mplconfig ./.conda_env/bin/python scripts/check_paper.py
```
