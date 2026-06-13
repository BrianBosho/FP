#!/usr/bin/env bash
# Rerun R7 Photo/full/GCN/beta=10000/hop=2 — rep 7 failed with transient CUDA OOM.
# All other R7 combos are complete and will be skipped automatically.
#
# Run AFTER the main R7 session finishes.
# Usage:
#   bash experiments/scripts/run/rerun_r7_photo_full_partial.sh
#   nohup bash experiments/scripts/run/rerun_r7_photo_full_partial.sh \
#       > experiments/logs/R7/photo_full_partial_rerun.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONFIG="${REPO_ROOT}/experiments/configs/reruns/amazon_gcn/photos_r7_partial_rerun.yaml"
LOG_DIR="${REPO_ROOT}/experiments/logs/R7"

mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " R7 partial rerun — Photo full GCN beta=10000 hop=2"
echo " $(date '+%Y-%m-%d %H:%M:%S')"
echo " config: ${CONFIG}"
echo "============================================================"

"${PYTHON}" -m src.experiments.run_experiments --config "${CONFIG}"

echo ""
echo "Done  $(date '+%Y-%m-%d %H:%M:%S')"
