#!/usr/bin/env bash
# Run corrected three-seed GCN L1/L2 panels for non-Cora datasets.

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-run}"
case "$MODE" in
  preflight|run) ;;
  *) echo "usage: $0 [preflight|run]" >&2; exit 2 ;;
esac

PYTHON_BIN="${PYTHON_BIN:-/home/bosho/.conda/envs/fedgnn/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python)"
RAY_BIN="${RAY_BIN:-$(dirname "$PYTHON_BIN")/ray}"
STORE_ROOT="${STORE_ROOT:-/home/bosho/lab/experiment_store/fedprop/gcn_l1_l2_all_nodes_3seed_v1}"
WANDB_PROJECT="${WANDB_PROJECT:-fedprop-tmlr-gcn-l1-l2-all-nodes-3seed-v1}"
WANDB_ENTITY="${WANDB_ENTITY:-bosho}"
WANDB_MODE="${WANDB_MODE:-online}"
MAX_WORKERS="${MAX_WORKERS:-1}"
GPU_MAX_CONCURRENT="${GPU_MAX_CONCURRENT:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-32768}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-5}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
EXPECTED_COUNT=252

CONFIGS=(
  configs/revision/citeseer_gcn_l1_l2_all_nodes_3seed.yaml
  configs/revision/pubmed_gcn_l1_l2_all_nodes_3seed.yaml
  configs/revision/ogbn_arxiv_gcn_l1_l2_all_nodes_3seed.yaml
)

echo "Corrected GCN three-seed launcher: mode=$MODE"
echo "store=$STORE_ROOT"
echo "expected_conditions=$EXPECTED_COUNT"
echo "wandb_project=$WANDB_PROJECT"

if [[ "$ALLOW_DIRTY" != "1" ]]; then
  if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    echo "ERROR: worktree is dirty; commit the launch state first" >&2
    git status --short >&2
    exit 2
  fi
fi

if pgrep -af 'python[^ ]* -m src\.fedgnn\.simple_cli' >/dev/null 2>&1; then
  echo "ERROR: another simple FedProp condition is running" >&2
  pgrep -af 'python[^ ]* -m src\.fedgnn\.simple_cli' >&2 || true
  exit 3
fi

"$PYTHON_BIN" - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is false"
print(f"CUDA OK: {torch.cuda.get_device_name(0)}")
import ray
import wandb
api = wandb.Api(timeout=15)
assert api.viewer, "W&B authentication failed"
print(f"Ray OK: {ray.__version__}; W&B authentication OK")
PY

"$PYTHON_BIN" scripts/validate_extended_configs.py \
  --allowed-hops 1,2 \
  --seeds 0,1,2 \
  "${CONFIGS[@]}"

if [[ "$MODE" == "preflight" ]]; then
  echo "Preflight passed; no training or W&B runs were started."
  exit 0
fi

mkdir -p "$STORE_ROOT"
git rev-parse HEAD >"$STORE_ROOT/launch_commit.txt"
git status --porcelain=v1 >"$STORE_ROOT/launch_git_status.txt"

monitor_pid=""
runner_pid=""
cleanup() {
  if [[ -n "$runner_pid" ]]; then
    kill -TERM "$runner_pid" 2>/dev/null || true
  fi
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

scripts/monitor_experiment_resources.sh "$STORE_ROOT" "$MONITOR_INTERVAL" &
monitor_pid=$!

completed=0
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "Starting resumable sweep attempt $attempt/$MAX_ATTEMPTS"
  "$PYTHON_BIN" scripts/run_sweep_parallel.py \
    --config "${CONFIGS[@]}" \
    --output "$STORE_ROOT" \
    --run \
    --max-workers "$MAX_WORKERS" \
    --gpu-min-free-mb "$GPU_MIN_FREE_MB" \
    --gpu-max-concurrent "$GPU_MAX_CONCURRENT" \
    --poll-seconds "$POLL_SECONDS" \
    --keep-going \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-entity "$WANDB_ENTITY" \
    --wandb-group gcn-l1-l2-all-nodes-3seed-v1 \
    --wandb-mode "$WANDB_MODE" &
  runner_pid=$!
  attempt_status=0
  wait "$runner_pid" || attempt_status=$?
  runner_pid=""
  if [[ "$attempt_status" == "0" ]]; then
    completed=1
    break
  fi
  echo "Attempt $attempt ended with incomplete conditions; cleaning Ray before resume."
  if [[ -x "$RAY_BIN" ]]; then
    "$RAY_BIN" stop --force >/dev/null 2>&1 || true
  fi
  sleep 3
done

if [[ "$completed" != "1" ]]; then
  echo "ERROR: sweep remained incomplete after $MAX_ATTEMPTS attempts" >&2
  exit 1
fi

"$PYTHON_BIN" scripts/check_experiment_store.py \
  --output "$STORE_ROOT" \
  --expected-count "$EXPECTED_COUNT" \
  --marker "$STORE_ROOT/.complete.json"

echo "Completed all $EXPECTED_COUNT corrected GCN conditions."
