#!/usr/bin/env bash
# Run Amazon Computers and Photos GCN 2-hop configs sequentially.
# Amazon datasets are medium-sized: max_concurrent_clients=10 (base default).
#
# Usage:
#   bash experiments/scripts/run/run_amazon_gcn.sh
#   nohup bash experiments/scripts/run/run_amazon_gcn.sh > experiments/logs/amazon_gcn/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/amazon_gcn"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/amazon_gcn"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    "computers_2hop_nope"   # 4 ops × 3 betas × 5 reps = 60 runs
    "photos_2hop_nope"      # 4 ops × 3 betas × 5 reps = 60 runs
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " Amazon GCN run  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs → ${LOG_DIR}"
echo "============================================================"

for rel in "${CONFIGS[@]}"; do
    config_path="${CONFIGS_DIR}/${rel}.yaml"
    log_path="${LOG_DIR}/${rel}.log"
    idx=$(( PASSED + FAILED + 1 ))

    echo ""
    echo "── [${idx}/${TOTAL}] ${rel}  $(date '+%H:%M:%S') ──"

    if [[ ! -f "${config_path}" ]]; then
        echo "  SKIP: config not found: ${config_path}"
        (( FAILED++ )) || true
        FAILED_NAMES+=("${rel} (missing)")
        continue
    fi

    set +e
    "${PYTHON}" -m src.experiments.run_experiments \
        --config "${config_path}" \
        2>&1 | tee "${log_path}"
    exit_code="${PIPESTATUS[0]}"
    set -e

    if [[ "${exit_code}" -eq 0 ]]; then
        echo "  OK  (exit 0)"
        (( PASSED++ )) || true
    else
        echo "  FAILED  (exit ${exit_code}) — see ${log_path}"
        (( FAILED++ )) || true
        FAILED_NAMES+=("${rel}")
    fi
done

echo ""
echo "============================================================"
echo " Done  $(date '+%Y-%m-%d %H:%M:%S')"
echo " Passed: ${PASSED}/${TOTAL}   Failed: ${FAILED}/${TOTAL}"
if [[ "${#FAILED_NAMES[@]}" -gt 0 ]]; then
    echo " Failed configs:"
    for name in "${FAILED_NAMES[@]}"; do
        echo "   • ${name}"
    done
fi
echo "============================================================"
