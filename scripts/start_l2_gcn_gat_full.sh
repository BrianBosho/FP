#!/usr/bin/env bash
# Start the validated full L=2 GCN and GAT panels in the background.

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STORE_ROOT="${STORE_ROOT:-/home/bosho/lab/experiment_store/fedprop/l2_gcn_gat_client_macro_v1}"
LOG_FILE="$STORE_ROOT/full_launcher.log"
PID_FILE="$STORE_ROOT/full_launcher.pid"

mkdir -p "$STORE_ROOT"

if [[ -s "$PID_FILE" ]]; then
  existing_pid="$(tr -d '[:space:]' < "$PID_FILE")"
  if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
    echo "ERROR: full launcher is already running as PID $existing_pid" >&2
    echo "Log: $LOG_FILE" >&2
    exit 3
  fi
fi

# Resource-aware concurrency (overridable at launch, e.g. GPU_MAX_CONCURRENT=3).
# Defaults raised to 2 to use idle GPU/CPU/RAM headroom on the single L40.
# GPU_MIN_FREE_MB gates admission on measured free VRAM, so heavy conditions
# (ogbn-arxiv) auto-serialize instead of racing into OOM.  A single coordinated
# launcher tracks GPU occupancy; never start a second launcher on the same store.
MAX_WORKERS="${MAX_WORKERS:-2}"
GPU_MAX_CONCURRENT="${GPU_MAX_CONCURRENT:-2}"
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
  "$ROOT/scripts/run_l2_gcn_gat.sh" full \
  >"$LOG_FILE" 2>&1 &

launcher_pid=$!
printf '%s\n' "$launcher_pid" >"$PID_FILE"

echo "Started full L=2 GCN/GAT launcher as PID $launcher_pid"
echo "Log: $LOG_FILE"
echo "PID file: $PID_FILE"
echo "Monitor with: tail -f $LOG_FILE"
