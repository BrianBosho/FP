#!/usr/bin/env bash
# Continuous resource monitor for resumable FedProp sweeps.
# Usage: scripts/monitor_experiment_resources.sh OUTPUT_ROOT [INTERVAL_SECONDS]

set -Eeuo pipefail

OUT_ROOT="${1:?output root is required}"
INTERVAL="${2:-5}"
mkdir -p "$OUT_ROOT/resources"
LOG="$OUT_ROOT/resources/gpu_monitor.csv"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is unavailable" >&2
  exit 2
fi

if [[ ! -s "$LOG" ]]; then
  echo "timestamp,gpu_index,gpu_name,utilization_gpu_pct,memory_used_mb,memory_total_mb,memory_free_mb,host_mem_available_mb,load_1m,python_processes" >"$LOG"
fi

while :; do
  timestamp="$(date --iso-8601=seconds)"
  host_available_mb="$(awk '/MemAvailable:/ {printf "%.0f", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)"
  load_1m="$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo 0)"
  python_processes="$(pgrep -fc 'python[^ ]* -m src\.fedgnn\.simple_cli' 2>/dev/null || true)"
  [[ -n "$python_processes" ]] || python_processes=0

  while IFS=, read -r gpu_index gpu_name util used total free; do
    gpu_index="${gpu_index// /}"
    util="${util// /}"
    used="${used// /}"
    total="${total// /}"
    free="${free// /}"
    [[ -n "$gpu_index" ]] || continue
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$timestamp" "$gpu_index" "$(echo "$gpu_name" | sed 's/^ *//;s/ *$//')" \
      "$util" "$used" "$total" "$free" "$host_available_mb" "$load_1m" "$python_processes" >>"$LOG"
  done < <(nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null || true)

  sleep "$INTERVAL"
done
