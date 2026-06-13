#!/usr/bin/env bash
# R7: Amazon Computers and Photos — GCN with correct hparams (hidden=64, Adam, lr=0.01, wd=5e-4)
# Runs hop1 and hop2 for each dataset sequentially: 4 configs total.
# Results go to experiments/results/R7/
#
# Usage:
#   bash experiments/scripts/run/run_amazon_gcn_R7.sh
#   nohup bash experiments/scripts/run/run_amazon_gcn_R7.sh > experiments/logs/R7/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/R7"
CONFIGS_BASE="${REPO_ROOT}/experiments/configs/large"

mkdir -p "${LOG_DIR}"

declare -A CONFIGS=(
    [computers_hop1]="${CONFIGS_BASE}/amazon-computers/gcn/hop1/main.yaml"
    [computers_hop2]="${CONFIGS_BASE}/amazon-computers/gcn/hop2/main.yaml"
    [photos_hop1]="${CONFIGS_BASE}/amazon-photos/gcn/hop1/main.yaml"
    [photos_hop2]="${CONFIGS_BASE}/amazon-photos/gcn/hop2/main.yaml"
)

ORDERED_KEYS=(computers_hop1 photos_hop1)

TOTAL="${#ORDERED_KEYS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " R7 Amazon GCN run  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs → ${LOG_DIR}"
echo "============================================================"

for key in "${ORDERED_KEYS[@]}"; do
    config_path="${CONFIGS[$key]}"
    log_path="${LOG_DIR}/${key}.log"
    idx=$(( PASSED + FAILED + 1 ))

    echo ""
    echo "── [${idx}/${TOTAL}] ${key}  $(date '+%H:%M:%S') ──"
    echo "   config: ${config_path}"

    if [[ ! -f "${config_path}" ]]; then
        echo "  SKIP: config not found"
        (( FAILED++ )) || true
        FAILED_NAMES+=("${key} (missing config)")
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
        FAILED_NAMES+=("${key}")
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
