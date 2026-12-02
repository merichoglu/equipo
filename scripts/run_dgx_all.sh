#!/usr/bin/env bash
# Runs the DGX benchmark grid unattended. Start it inside tmux with the equipo conda env active:
#   bash scripts/run_dgx_all.sh --smoke   # one short seed of every task, then a projection of the full run
#   bash scripts/run_dgx_all.sh           # full grid, stops by itself at the deadline
# After a crash or reboot, run the same command again. Finished seeds are skipped, and the deadline
# set at the first full start still holds.
# On the Mac, for a local check: PY=.conda_env/bin/python3 WORKERS=2 bash scripts/run_dgx_all.sh --smoke
#
# Settings through environment variables: WORKERS (default 16), DEADLINE_HOURS (default 135, first full start only).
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
DEADLINE_HOURS="${DEADLINE_HOURS:-135}"

STAMP="$(date +%Y%m%d_%H%M%S)"
TASK_LOG_DIR="logs/tasks_${MODE}"
mkdir -p logs "$TASK_LOG_DIR"
LOG_FILE="logs/dgx_${MODE}_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

# Two runners would write the same seed files at once, so only one may run.
LOCK_FILE="logs/run.lock"
# After a reboot the stored pid can belong to an unrelated process, so the lock only counts
# when that pid is another copy of this script.
if [[ -f "$LOCK_FILE" ]]; then
  OLD_PID="$(cat "$LOCK_FILE")"
  if [[ "$OLD_PID" != "$$" ]] && ps -p "$OLD_PID" -o args= 2>/dev/null | grep -q run_dgx_all.sh; then
    echo "Another runner (pid $OLD_PID) is still active. Stop it first."
    exit 1
  fi
fi
echo $$ > "$LOCK_FILE"

# One thread per worker: the grid runs WORKERS single-threaded processes side by side.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Every task is state-based and nothing renders, so MuJoCo and dm_control load no OpenGL backend.
export MUJOCO_GL=disable
export MPLCONFIGDIR=/tmp/mplconfig

echo "=== $(date) | mode=$MODE | workers=$WORKERS | log=$LOG_FILE"
echo "git commit: $(git rev-parse HEAD)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi
"$PY" -c "
import sys, torch, gymnasium, ale_py, mujoco, dm_control, minatar
print('python', sys.version.split()[0], '| torch', torch.__version__, '| gymnasium', gymnasium.__version__,
      '| ale_py', ale_py.__version__, '| mujoco', mujoco.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0), '| capability:', torch.cuda.get_device_capability(0))
    x = torch.randn(256, 256, device='cuda')
    print('cuda matmul ok:', bool(torch.isfinite(x @ x).all().item()))
from dm_control import suite
suite.load('quadruped', 'walk').reset()
print('dm_control loads ok')
" || { echo "Environment check failed. Fix the conda env before running."; rm -f "$LOCK_FILE"; exit 1; }
"$PY" -m pip freeze > "logs/pip_freeze_${STAMP}.txt"

# Resource log every 10 minutes: memory pressure, load, CPU clocks and GPU state. A slowdown from
# thermal throttling would otherwise look like a wrong cost estimate.
RES_LOG="logs/resources_${MODE}_${STAMP}.log"
(
  while true; do
    {
      echo "--- $(date)"
      uptime
      if command -v free >/dev/null 2>&1; then free -g; fi
      if [[ -r /proc/pressure/memory ]]; then cat /proc/pressure/memory; fi
      if ls /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq >/dev/null 2>&1; then
        echo "cpu MHz (min max): $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sort -n | sed -n '1p;$p' | awk '{printf "%d ", $1/1000}')"
      fi
      if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,clocks.sm,power.draw --format=csv,noheader
      fi
    } >> "$RES_LOG" 2>&1
    sleep 600
  done
) &
LOGGER_PID=$!
POOL_PID=""
# timeout puts the worker pool in its own process group, which a tmux kill or Ctrl-C does not reach.
# Kill that group here, or the workers would keep running after the lock is gone and a rerun would duplicate them.
trap 'if [[ -n "$POOL_PID" ]]; then kill -TERM -- -"$POOL_PID" 2>/dev/null; fi; kill "$LOGGER_PID" 2>/dev/null; rm -f "$LOCK_FILE"' EXIT
trap 'exit 1' INT TERM HUP

TASK_FILE="logs/tasks_${MODE}.txt"
"$PY" -m src.experiments.run_dgx_benchmarks --list-tasks $SMOKE_FLAG > "$TASK_FILE"
echo "tasks in queue: $(wc -l < "$TASK_FILE") (finished ones exit in a second)"

# Each task runs through run_task, which always returns 0. xargs stops starting new tasks when a child
# dies from a signal or exits 255, so a single native crash or OOM kill would otherwise idle the machine.
run_task() {
  local name
  name="$(echo "$*" | sed 's/--suite //; s/ --env /__/; s/ --method /__/; s/ --seed /__seed/; s/ --smoke//' | tr '/' '-')"
  "$PY" -m src.experiments.run_dgx_benchmarks "$@" >> "$TASK_LOG_DIR/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') exit=$rc $*"
  return 0
}
export -f run_task
export PY TASK_LOG_DIR

if [[ "$MODE" == "smoke" ]]; then
  xargs -P "$WORKERS" -L 1 bash -c 'run_task "$@"' _ < "$TASK_FILE"
else
  if ! command -v timeout >/dev/null 2>&1; then
    echo "The full run needs GNU timeout (coreutils)."
    exit 1
  fi
  # The deadline is fixed at the first full start, so a restart after a reboot needs no arithmetic.
  # Pass RESET_DEADLINE=1 to start a fresh deadline window when adding new methods.
  DEADLINE_FILE="logs/deadline_epoch"
  if [[ "${RESET_DEADLINE:-0}" == "1" || ! -f "$DEADLINE_FILE" ]]; then
    echo $(( $(date +%s) + DEADLINE_HOURS * 3600 )) > "$DEADLINE_FILE"
  fi
  REMAINING=$(( $(cat "$DEADLINE_FILE") - $(date +%s) ))
  echo "deadline: $(date -d "@$(cat "$DEADLINE_FILE")" 2>/dev/null || cat "$DEADLINE_FILE") ($(( REMAINING / 3600 )) h left)"
  if (( REMAINING <= 0 )); then
    echo "The deadline has passed. Delete $DEADLINE_FILE to start a new one."
  else
    timeout "${REMAINING}s" xargs -P "$WORKERS" -L 1 bash -c 'run_task "$@"' _ < "$TASK_FILE" &
    POOL_PID=$!
    wait "$POOL_PID"
    POOL_PID=""
  fi
fi

echo "=== $(date) | pool finished"
"$PY" -m src.experiments.run_dgx_benchmarks --summary $SMOKE_FLAG --workers "$WORKERS"
echo "Failed tasks have a traceback in $TASK_LOG_DIR/ and show as missing above. Rerun this script to retry them."
if [[ "$MODE" == "full" ]]; then
  echo "To bring the results back:"
  echo "  git add results/dgx_final logs/*.log logs/pip_freeze_*.txt && git commit -m 'Add DGX benchmark results' && git push"
fi
