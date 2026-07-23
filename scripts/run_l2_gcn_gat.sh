#!/usr/bin/env bash
# Run the L=2 GCN/GAT panels. Use "gat" to launch only the GAT panel after
# an earlier combined launch stopped at the GCN completion gate.

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-all}"
case "$MODE" in
  smoke|gcn|gat|full|all) ;;
  *) echo "usage: $0 [smoke|gcn|gat|full|all]" >&2; exit 2 ;;
esac

PYTHON_BIN="${PYTHON_BIN:-/home/bosho/.conda/envs/fedgnn/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python)"
RAY_BIN="${RAY_BIN:-$(dirname "$PYTHON_BIN")/ray}"
STORE_ROOT="${STORE_ROOT:-/home/bosho/lab/experiment_store/fedprop/l2_gcn_gat_all_nodes_v2}"
WANDB_PROJECT="${WANDB_PROJECT:-fedprop-tmlr-l2-all-nodes-v2}"
WANDB_ENTITY="${WANDB_ENTITY:-bosho}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_UPLOAD="${WANDB_UPLOAD:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-32768}"
GPU_MAX_CONCURRENT="${GPU_MAX_CONCURRENT:-1}"
MAX_WORKERS="${MAX_WORKERS:-1}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-5}"
MONITOR_GPU="${MONITOR_GPU:-1}"
RAY_SETTLE_SECONDS="${RAY_SETTLE_SECONDS:-3}"
REQUIRE_SMOKE="${REQUIRE_SMOKE:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"

GCN_CONFIGS=(
  configs/extended/l2_gcn_cora.yaml
  configs/extended/l2_gcn_citeseer.yaml
  configs/extended/l2_gcn_pubmed.yaml
  configs/extended/l2_gcn_pubmed_beta10.yaml
  configs/extended/l2_gcn_ogbn_arxiv.yaml
)
GAT_CONFIGS=(
  configs/extended/gat_l2_cora.yaml
  configs/extended/gat_l2_citeseer.yaml
  configs/extended/gat_l2_pubmed.yaml
  configs/extended/gat_l2_pubmed_beta10.yaml
)
SMOKE_GCN_CONFIG=configs/extended/l2_gcn_smoke_cora.yaml
SMOKE_GAT_CONFIG=configs/extended/gat_l2_smoke_cora.yaml
SMOKE_GCN_ROOT="$STORE_ROOT/smoke_l2_gcn"
SMOKE_GAT_ROOT="$STORE_ROOT/smoke_gat_l2"

echo "FedProp L=2 launcher: mode=$MODE"
echo "repo=$ROOT"
echo "python=$PYTHON_BIN"
echo "store=$STORE_ROOT"
echo "max_workers=$MAX_WORKERS gpu_max_concurrent=$GPU_MAX_CONCURRENT gpu_min_free_mb=$GPU_MIN_FREE_MB"
echo "wandb_upload=$WANDB_UPLOAD wandb_mode=$WANDB_MODE"
echo "checkpoint_surface=client_macro checkpoint_metric=validation_loss"

mkdir -p "$STORE_ROOT"
if [[ "$ALLOW_DIRTY" != "1" ]]; then
  if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    echo "ERROR: worktree is dirty; commit the launch state or set ALLOW_DIRTY=1 deliberately" >&2
    git status --short >&2
    exit 2
  fi
fi
git rev-parse HEAD >"$STORE_ROOT/launch_commit.txt"
git status --porcelain=v1 >"$STORE_ROOT/launch_git_status.txt"

"$PYTHON_BIN" - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is false"
print(f"CUDA OK: {torch.cuda.get_device_name(0)}")
import torch_geometric, ray, wandb
print(f"PyG OK: {torch_geometric.__version__}; Ray OK: {ray.__version__}; W&B OK: {wandb.__version__}")
PY
command -v nvidia-smi >/dev/null 2>&1 || { echo "ERROR: nvidia-smi is unavailable" >&2; exit 2; }
nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits

if pgrep -af 'python[^ ]* -m src\.fedgnn\.simple_cli' >/dev/null 2>&1; then
  echo "ERROR: an existing simple_cli training process is running; stop it or use a separate store" >&2
  pgrep -af 'python[^ ]* -m src\.fedgnn\.simple_cli' || true
  exit 3
fi

"$PYTHON_BIN" scripts/validate_extended_configs.py "$SMOKE_GCN_CONFIG" "$SMOKE_GAT_CONFIG" "${GCN_CONFIGS[@]}" "${GAT_CONFIGS[@]}"

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight passed; no training was started (PREFLIGHT_ONLY=1)."
  exit 0
fi

monitor_pid=""
sweep_pid=""
cleanup() {
  if [[ -n "$sweep_pid" ]]; then
    kill -TERM "$sweep_pid" 2>/dev/null || true
  fi
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_monitor() {
  [[ "$MONITOR_GPU" == "1" ]] || return 0
  mkdir -p "$STORE_ROOT/resources"
  scripts/monitor_experiment_resources.sh "$STORE_ROOT" "$MONITOR_INTERVAL" &
  monitor_pid=$!
}

settle_ray_workers() {
  # ray.shutdown() is asynchronous with respect to CUDA-context release.
  # Smoke runs do not upload to W&B, so without this short boundary the next
  # cluster can start while the previous actors are still releasing the GPU.
  if [[ -x "$RAY_BIN" ]]; then
    "$RAY_BIN" stop --force >/dev/null 2>&1 || true
  fi
  sleep "$RAY_SETTLE_SECONDS"
}

run_sweep() {
  local label="$1" output="$2" expected="$3" marker="$4" group="$5" upload="$6"
  shift 6
  mkdir -p "$output"
  echo "=== RUN $label ==="
  local -a wandb_args=()
  if [[ "$WANDB_UPLOAD" == "1" && "$upload" == "1" ]]; then
    wandb_args=(
      --wandb-project "$WANDB_PROJECT"
      --wandb-entity "$WANDB_ENTITY"
      --wandb-group "$group"
      --wandb-mode "$WANDB_MODE"
    )
  else
    echo "W&B disabled: no upload or local W&B run will be created"
  fi
  "$PYTHON_BIN" scripts/run_sweep_parallel.py \
    --config "$@" \
    --output "$output" \
    --run \
    --max-workers "$MAX_WORKERS" \
    --gpu-min-free-mb "$GPU_MIN_FREE_MB" \
    --gpu-max-concurrent "$GPU_MAX_CONCURRENT" \
    --poll-seconds "$POLL_SECONDS" \
    --keep-going \
    "${wandb_args[@]}" &
  sweep_pid=$!
  local sweep_status=0
  wait "$sweep_pid" || sweep_status=$?
  sweep_pid=""
  (( sweep_status == 0 )) || return "$sweep_status"
  "$PYTHON_BIN" scripts/check_experiment_store.py \
    --output "$output" --expected-count "$expected" --marker "$marker"
}

start_monitor

if [[ "$MODE" == "smoke" || "$MODE" == "all" ]]; then
  run_sweep "L=2 GCN six-method smoke" "$SMOKE_GCN_ROOT" 6 "$SMOKE_GCN_ROOT/.smoke_passed.json" "l2-gcn-all-nodes-v2-smoke" 0 "$SMOKE_GCN_CONFIG"
  "$PYTHON_BIN" scripts/check_smoke_results.py \
    --output "$SMOKE_GCN_ROOT" --expected-count 6 --marker "$SMOKE_GCN_ROOT/.smoke_passed.json"
  settle_ray_workers

  run_sweep "L=2 GAT six-method smoke" "$SMOKE_GAT_ROOT" 6 "$SMOKE_GAT_ROOT/.smoke_passed.json" "gat-l2-all-nodes-v2-smoke" 0 "$SMOKE_GAT_CONFIG"
  "$PYTHON_BIN" scripts/check_smoke_results.py \
    --output "$SMOKE_GAT_ROOT" --expected-count 6 --marker "$SMOKE_GAT_ROOT/.smoke_passed.json"
  settle_ray_workers
fi

if [[ "$MODE" == "gcn" || "$MODE" == "gat" || "$MODE" == "full" || "$MODE" == "all" ]]; then
  if [[ "$REQUIRE_SMOKE" == "1" ]]; then
    [[ -f "$SMOKE_GCN_ROOT/.smoke_passed.json" ]] || { echo "ERROR: GCN smoke marker missing; run '$0 smoke' first" >&2; exit 4; }
    [[ -f "$SMOKE_GAT_ROOT/.smoke_passed.json" ]] || { echo "ERROR: GAT smoke marker missing; run '$0 smoke' first" >&2; exit 4; }
  fi
fi

if [[ "$MODE" == "gcn" || "$MODE" == "full" || "$MODE" == "all" ]]; then
  run_sweep "L=2 GCN full panel" "$STORE_ROOT/l2_gcn" 480 "$STORE_ROOT/l2_gcn/.complete.json" "l2-gcn-all-nodes-v2" 1 "${GCN_CONFIGS[@]}"
fi

if [[ "$MODE" == "gat" || "$MODE" == "full" || "$MODE" == "all" ]]; then
  run_sweep "L=2 GAT full panel" "$STORE_ROOT/gat_l2" 420 "$STORE_ROOT/gat_l2/.complete.json" "gat-l2-all-nodes-v2" 1 "${GAT_CONFIGS[@]}"
fi

if [[ "$WANDB_UPLOAD" == "1" ]]; then
  echo "Completed mode=$MODE. Local artifacts are under $STORE_ROOT; W&B uploads were requested with mode=$WANDB_MODE."
else
  echo "Completed mode=$MODE. Local artifacts are under $STORE_ROOT; W&B was disabled and nothing was uploaded."
fi
