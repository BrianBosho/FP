#!/usr/bin/env bash
# Start the validated full L=2 GCN and GAT panels in the background.

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-full}"
case "$MODE" in
  gcn|gat|full) ;;
  *) echo "usage: $0 [gcn|gat|full]" >&2; exit 2 ;;
esac

STORE_ROOT="${STORE_ROOT:-/home/bosho/lab/experiment_store/fedprop/l2_gcn_gat_client_macro_v1}"
LOG_FILE="$STORE_ROOT/${MODE}_launcher.log"
PID_FILE="$STORE_ROOT/${MODE}_launcher.pid"

mkdir -p "$STORE_ROOT"

if [[ -s "$PID_FILE" ]]; then
  existing_pid="$(tr -d '[:space:]' < "$PID_FILE")"
  if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
    echo "ERROR: $MODE launcher is already running as PID $existing_pid" >&2
    echo "Log: $LOG_FILE" >&2
    exit 3
  fi
fi

# One scalar condition at a time. Each condition still runs its ten FL clients
# concurrently; running two Ray clusters at once caused CUDA allocation races.
MAX_WORKERS="${MAX_WORKERS:-1}"
GPU_MAX_CONCURRENT="${GPU_MAX_CONCURRENT:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-32768}"

nohup env \
  STORE_ROOT="$STORE_ROOT" \
  WANDB_UPLOAD=1 \
  WANDB_MODE=online \
  WANDB_PROJECT=fedprop-tmlr-l2-gat-client-macro-v1 \
  WANDB_ENTITY=bosho \
  MAX_WORKERS="$MAX_WORKERS" \
  GPU_MAX_CONCURRENT="$GPU_MAX_CONCURRENT" \
  GPU_MIN_FREE_MB="$GPU_MIN_FREE_MB" \
  MONITOR_GPU=1 \
  "$ROOT/scripts/run_l2_gcn_gat.sh" "$MODE" \
  >"$LOG_FILE" 2>&1 &

launcher_pid=$!
printf '%s\n' "$launcher_pid" >"$PID_FILE"

echo "Started $MODE L=2 launcher as PID $launcher_pid"
echo "Log: $LOG_FILE"
echo "PID file: $PID_FILE"
echo "Monitor with: tail -f $LOG_FILE"
