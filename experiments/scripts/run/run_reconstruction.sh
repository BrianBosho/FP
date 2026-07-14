#!/usr/bin/env bash
# Background launcher for the intrinsic reconstruction study.
#
# Runs a reconstruction config to completion with --resume (safe to re-run: it
# skips conditions whose result JSON already exists), logging to a timestamped
# file, then regenerates the summary tables from the sufficient statistics.
#
# A nonzero exit from the eval step (e.g. one or more conditions failed) does
# NOT skip the summary step -- you still want a table of whatever succeeded --
# but the script's own exit code reflects the eval step's failure so
# unattended/cron callers can detect it.
#
# Usage:
#   experiments/scripts/run/run_reconstruction.sh <stage> [extra args...]
#     stage = smoke | pilot | main_planetoid | main_arxiv | main   (main = both)
#
# To run detached in the background so it survives your shell closing:
#   nohup experiments/scripts/run/run_reconstruction.sh pilot > /dev/null 2>&1 &
#
set -uo pipefail  # no -e: failures are handled explicitly so the summary step
                  # always runs; see the RC accounting below.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PY="${RECON_PYTHON:-/home/bosho/.conda/envs/fedgnn/bin/python}"
CONFIG_DIR="experiments/configs/reconstruction"
LOG_DIR="experiments/logs/reconstruction"
mkdir -p "$LOG_DIR"

STAGE="${1:-pilot}"; shift || true
TS="$(date +%Y%m%d-%H%M%S)"
RC=0

run_one () {
  local name="$1"; shift
  local cfg="$CONFIG_DIR/${name}.yaml"
  local log="$LOG_DIR/${name}_${TS}.log"
  echo "[$(date +%H:%M:%S)] launching $name  (config=$cfg)"
  echo "   log: $log"
  "$PY" -m src.fedgnn.experiments.run_reconstruction_eval \
      --config "$cfg" --resume "$@" 2>&1 | tee -a "$log"
  return "${PIPESTATUS[0]}"
}

case "$STAGE" in
  smoke)          run_one smoke "$@" || RC=$? ;;
  pilot)          run_one pilot "$@" || RC=$? ;;
  main_planetoid) run_one main_planetoid "$@" || RC=$? ;;
  main_arxiv)     run_one main_arxiv "$@" || RC=$? ;;
  main)
    run_one main_planetoid "$@" || RC=$?
    run_one main_arxiv "$@" || { local_rc=$?; [ "$local_rc" -gt "$RC" ] && RC=$local_rc; }
    ;;
  *) echo "unknown stage: $STAGE (expected smoke|pilot|main_planetoid|main_arxiv|main)"; exit 1 ;;
esac

if [ "$RC" -ne 0 ]; then
  echo "[$(date +%H:%M:%S)] WARNING: $STAGE finished with failures (exit=$RC) — see log above"
fi

echo "[$(date +%H:%M:%S)] regenerating summary tables"
"$PY" -m src.fedgnn.analysis.summarize_reconstruction \
    --results-dir experiments/results/reconstruction_v2 \
    2>&1 | tee -a "$LOG_DIR/summary_${TS}.log"
SUMMARY_RC=${PIPESTATUS[0]}
[ "$SUMMARY_RC" -gt "$RC" ] && RC=$SUMMARY_RC

echo "[$(date +%H:%M:%S)] done: $STAGE (exit=$RC)"
exit "$RC"
