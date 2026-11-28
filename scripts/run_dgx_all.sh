#!/usr/bin/env bash
set -euo pipefail

# Autonomous end-to-end DGX benchmark and paper-regeneration runner.
# Usage (inside tmux on DGX):
#   bash scripts/run_dgx_all.sh
# Usage (quick local CPU verification on Mac):
#   bash scripts/run_dgx_all.sh --smoke-local

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p logs results/v4_revised results/dgx_final results/fig_previews
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/dgx_run_${STAMP}.log"
ln -sf "dgx_run_${STAMP}.log" logs/latest.log

exec > >(tee -a "$LOG_FILE") 2>&1

echo "=================================================================="
echo " EQUIPO Autonomous Benchmark Runner | $(date)"
echo " Root: $ROOT_DIR | Log: $LOG_FILE"
echo "=================================================================="

if [[ "${1:-}" == "--smoke-local" ]]; then
  echo "[Mode] --smoke-local (Mac CPU verification, single-process)"
  PY="${ROOT_DIR}/.conda_env/bin/python3"
  if [[ ! -x "$PY" ]]; then
    PY="$(command -v python3)"
  fi
  export OMP_NUM_THREADS=3
  export MKL_NUM_THREADS=3
  export VECLIB_MAXIMUM_THREADS=3
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=3"
  export MPLCONFIGDIR=/tmp/mplconfig

  "$PY" scripts/verify_all_proofs.py
  "$PY" -m src.experiments.run_dgx_benchmarks --suite minatar --smoke
  "$PY" -m src.experiments.run_dgx_benchmarks --suite atari --smoke
  echo "[Smoke] Passed cleanly!"
  exit 0
fi

# Full DGX Mode
VENV_DIR="${ROOT_DIR}/.venv_dgx"
if [[ ! -d "$VENV_DIR" ]]; then
  echo "[Setup] Creating .venv_dgx..."
  python3 -m venv "$VENV_DIR"
fi
source "${VENV_DIR}/bin/activate"
PY="${VENV_DIR}/bin/python"

echo "[Setup] Upgrading pip and installing GPU/benchmark dependencies..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install \
  torch \
  "jax[cuda12]" flax optax \
  "gymnasium[mujoco,atari,accept-rom-license]" mujoco dm_control minatar ale-py \
  rliable scipy matplotlib numpy

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR=/tmp/mplconfig

echo "[Step 1/7] Mathematical proof verification..."
"$PY" scripts/verify_all_proofs.py

echo "[Step 2/7] Local pure-JAX core suite (shift-invariance, ablations, fair baselines, shaping)..."
"$PY" -m src.experiments.run_v4_local --resume

echo "[Step 3/7] MuJoCo-v5 (12 seeds x 1M steps)..."
"$PY" -m src.experiments.run_dgx_benchmarks --suite mujoco --seeds 12 --steps 1000000 --resume

echo "[Step 4/7] dm_control (12 seeds x 1M steps)..."
"$PY" -m src.experiments.run_dgx_benchmarks --suite dmc --seeds 12 --steps 1000000 --resume

echo "[Step 5/7] MinAtar full budget (12 seeds x 5M steps)..."
"$PY" -m src.experiments.run_dgx_benchmarks --suite minatar --seeds 12 --steps 5000000 --resume

echo "[Step 6/7] Atari 10M frames (10 seeds x 10M frames)..."
"$PY" -m src.experiments.run_dgx_benchmarks --suite atari --seeds 10 --frames 10000000 --resume

echo "[Step 7/7] Regenerating macros, tables, figures, and PDF..."
"$PY" scripts/generate_tables.py
"$PY" scripts/plot_v2_figures.py
if command -v pdflatex >/dev/null 2>&1; then
  ./paper/build.sh
  "$PY" scripts/check_paper.py
fi

echo "=================================================================="
echo " ALL DGX BENCHMARKS & ARTIFACTS COMPLETE | $(date)"
echo " Ready to commit & push:"
echo "   results/v4_revised/ results/dgx_final/ paper/tables/ paper/figures/ paper/main.pdf"
echo "=================================================================="
