#!/usr/bin/env bash
# Run the complete strict-L1 revision queue through the simple FedProp core.
#
# Launch under nohup from any directory:
#   nohup /home/bosho/lab/codebases/fp/scripts/run_revision_overnight.sh >/dev/null 2>&1 &
#
# The output root is stable and resumable. Override settings with environment
# variables such as FEDPROP_OUTPUT, MAX_WORKERS, GPU_MAX_CONCURRENT,
# WANDB_PROJECT, or RUN_TESTS=0.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PY="${FEDPROP_PYTHON:-/home/bosho/.conda/envs/fedgnn/bin/python}"
STORE_ROOT="${FEDPROP_HOME:-/home/bosho/lab/experiment_store/fedprop}"
OUT="${FEDPROP_OUTPUT:-$STORE_ROOT/revision_full_480}"
LOG="$OUT/scheduler.log"
WANDB_PROJECT="${WANDB_PROJECT:-fedprop-tmlr-revision}"
WANDB_ENTITY="${WANDB_ENTITY:-bosho}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_GROUP="${WANDB_GROUP:-tmlr-strict-l1-resumed-480}"
MAX_WORKERS="${MAX_WORKERS:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-8192}"
GPU_MAX_CONCURRENT="${GPU_MAX_CONCURRENT:-1}"
POLL_SECONDS="${POLL_SECONDS:-2}"
RUN_TESTS="${RUN_TESTS:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"

CONFIGS=(
  configs/revision/cora_l1_closure.yaml
  configs/revision/ogbn_arxiv_l1_closure.yaml
  configs/revision/pubmed_l1_closure.yaml
  configs/revision/citeseer_l1_closure.yaml
  configs/revision/pubmed_beta10_diagnostic.yaml
)

mkdir -p "$OUT"
exec >>"$LOG" 2>&1
echo "$$" >"$OUT/scheduler.pid"

on_exit() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" >"$OUT/scheduler.exit"
  printf '[%s] revision launcher exited with status %s\n' "$(date --iso-8601=seconds)" "$status"
  exit "$status"
}
trap on_exit EXIT

cd "$REPO_ROOT"
printf '[%s] FedProp revision preflight started\n' "$(date --iso-8601=seconds)"
printf 'repo=%s\noutput=%s\npython=%s\nwandb=%s/%s mode=%s\n' \
  "$REPO_ROOT" "$OUT" "$PY" "$WANDB_ENTITY" "$WANDB_PROJECT" "$WANDB_MODE"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python interpreter is not executable: $PY" >&2
  exit 2
fi
if [[ "$WANDB_MODE" != "online" && "$WANDB_MODE" != "offline" ]]; then
  echo "ERROR: WANDB_MODE must be online or offline" >&2
  exit 2
fi

if [[ "$ALLOW_DIRTY" != "1" ]]; then
  if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    echo "ERROR: worktree is dirty; commit the launch state or set ALLOW_DIRTY=1 deliberately" >&2
    git status --short
    exit 2
  fi
fi
git rev-parse HEAD >"$OUT/launch_commit.txt"
git status --porcelain=v1 >"$OUT/launch_git_status.txt"

"$PY" scripts/validate_revision_configs.py "${CONFIGS[@]}"

"$PY" - "${CONFIGS[@]}" <<'PY'
from pathlib import Path
import sys
import yaml
from scripts.run_sweep import expand_sweep

paths = [Path(value) for value in sys.argv[1:]]
counts = {path.name: len(expand_sweep(yaml.safe_load(path.read_text(encoding="utf-8")))) for path in paths}
primary = sum(value for key, value in counts.items() if "diagnostic" not in key)
diagnostic = sum(value for key, value in counts.items() if "diagnostic" in key)
total = primary + diagnostic
print("condition_counts", counts)
print(f"primary={primary} diagnostic={diagnostic} total={total}")
if (primary, diagnostic, total) != (420, 60, 480):
    raise SystemExit("ERROR: revision matrix must expand to exactly 420 + 60 = 480 conditions")
PY

"$PY" - "$WANDB_MODE" "$WANDB_ENTITY" <<'PY'
import sys
import wandb

mode, expected_entity = sys.argv[1:]
print("wandb_version", wandb.__version__)
if mode == "online":
    api = wandb.Api(timeout=10)
    viewer = api.viewer
    entity = getattr(viewer, "entity", None) or getattr(viewer, "username", None)
    if not api.api_key:
        raise SystemExit("ERROR: W&B has no API key; run wandb login before launching")
    if expected_entity and entity != expected_entity:
        raise SystemExit(f"ERROR: W&B authenticated as {entity!r}, expected {expected_entity!r}")
    print("wandb_online_ok", entity)
else:
    print("wandb_offline_ok")
PY

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is unavailable but every revision condition requests CUDA" >&2
  exit 2
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader

if [[ "$RUN_TESTS" == "1" ]]; then
  "$PY" -m pytest -q \
    tests/test_run_sweep.py \
    tests/test_run_sweep_parallel.py \
    tests/test_revision_configs.py \
    tests/test_revision_launchers.py \
    tests/test_verify_pairing.py \
    tests/test_reference_loop.py
fi

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "PREFLIGHT_ONLY=1: validation complete; no experiments launched"
  exit 0
fi

printf '[%s] launching 480 resumable conditions with Ray client concurrency\n' "$(date --iso-8601=seconds)"
"$PY" -u scripts/run_sweep_parallel.py \
  --config "${CONFIGS[@]}" \
  --output "$OUT" \
  --run \
  --max-workers "$MAX_WORKERS" \
  --gpu-min-free-mb "$GPU_MIN_FREE_MB" \
  --gpu-max-concurrent "$GPU_MAX_CONCURRENT" \
  --poll-seconds "$POLL_SECONDS" \
  --keep-going \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-entity "$WANDB_ENTITY" \
  --wandb-mode "$WANDB_MODE" \
  --wandb-group "$WANDB_GROUP"

printf '[%s] all queued conditions completed and logged\n' "$(date --iso-8601=seconds)"
