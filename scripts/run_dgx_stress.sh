#!/usr/bin/env bash
# Runs the DGX MuJoCo-v5 symmetry stress-test grid unattended inside tmux (with equipo conda env active):
#   bash scripts/run_dgx_stress.sh --smoke   # 1 short seed per (stress, env, method) + wall-time projection
#   bash scripts/run_dgx_stress.sh           # full 360-task grid (~45-60 min on DGX Spark with WORKERS=16)
#
# Stress tests on Hopper-v5 and Walker2d-v5 (10 seeds x 1M steps each):
#   1. scale100:       100x reward rescaling (logs true unscaled return)
#   2. deceptive_pbrs: state-only Phi(s) = -x_pos (beta=10; logs true unshaped return)
#   3. state_shift:    5-sigma state-dependent advantage offset Delta b(s)
#
# Finished seeds are skipped automatically on rerun.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE=full
SMOKE_FLAG=""
if [[ "${1:-}" == "--smoke" ]]; then
  MODE=smoke
  SMOKE_FLAG="--smoke"
fi
PY="${PY:-python}"
WORKERS="${WORKERS:-16}"

STAMP="$(date +%Y%m%d_%H%M%S)"
TASK_LOG_DIR="logs/stress_tasks_${MODE}"
mkdir -p logs "$TASK_LOG_DIR"
LOG_FILE="logs/dgx_stress_${MODE}_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

LOCK_FILE="logs/stress_run.lock"
if [[ -f "$LOCK_FILE" ]]; then
  OLD_PID="$(cat "$LOCK_FILE")"
  if [[ "$OLD_PID" != "$$" ]] && ps -p "$OLD_PID" -o args= 2>/dev/null | grep -q run_dgx_stress.sh; then
    echo "Another stress runner (pid $OLD_PID) is still active. Stop it first."
    exit 1
  fi
fi
echo $$ > "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT
trap 'exit 1' INT TERM HUP

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MUJOCO_GL=disable
export MPLCONFIGDIR=/tmp/mplconfig

echo "=== $(date) | stress mode=$MODE | workers=$WORKERS | log=$LOG_FILE"
echo "git commit: $(git rev-parse HEAD)"

"$PY" -c "
import sys, torch, gymnasium, mujoco
print('python', sys.version.split()[0], '| torch', torch.__version__,
      '| gymnasium', gymnasium.__version__, '| mujoco', mujoco.__version__)
env = gymnasium.make('Hopper-v5', exclude_current_positions_from_observation=False)
env.reset(seed=0)
env.close()
print('MuJoCo stress env check OK')
" || { echo "Environment check failed. Activate the equipo conda env first."; exit 1; }

TASK_FILE="logs/stress_tasks_${MODE}.txt"
"$PY" -m src.experiments.run_dgx_stress --list-tasks $SMOKE_FLAG > "$TASK_FILE"
echo "tasks in queue: $(wc -l < "$TASK_FILE") (finished ones skip in a second)"

run_task() {
  local name
  name="$(echo "$*" | sed 's/--stress //; s/ --env /__/; s/ --method /__/; s/ --seed /__seed/; s/ --smoke//' | tr '/' '-')"
  "$PY" -m src.experiments.run_dgx_stress "$@" >> "$TASK_LOG_DIR/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') exit=$rc $*"
  return 0
}
export -f run_task
export PY TASK_LOG_DIR

xargs -P "$WORKERS" -L 1 bash -c 'run_task "$@"' _ < "$TASK_FILE"

echo "=== $(date) | stress pool finished"
"$PY" -m src.experiments.run_dgx_stress --summary $SMOKE_FLAG --workers "$WORKERS"
if [[ "$MODE" == "full" ]]; then
  echo "To push results back:"
  echo "  git add results/dgx_stress logs/dgx_stress_*.log && git commit -m 'Add DGX MuJoCo stress-test results' && git push"
fi
