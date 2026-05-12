#!/usr/bin/env bash
# Run Planetoid GAT 2-hop gap-fill configs sequentially.
# Only 2 configs / 30 runs — designed to run alongside run_gcn_gaps.sh.
# GPU budget: ~6 GB per run on L40; 42+ GB free while GCN job is active.
#
# Usage:
#   bash experiments/scripts/run/run_gat_gaps.sh
#   nohup bash experiments/scripts/run/run_gat_gaps.sh > experiments/logs/gat_gaps/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/gat_gaps"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/gcn_gaps/gat"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    "cora_2hop_nope_fill"      # diff β=10000 (9 reps) + zero_hop β=10000 (6+4 split)
    "citeseer_2hop_nope_fill"  # zero_hop β=10000 (6+4+5 split across 3 dirs)
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " GAT 2-hop gap-fill  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs → ${LOG_DIR}"
echo "============================================================"

for name in "${CONFIGS[@]}"; do
    config_path="${CONFIGS_DIR}/${name}.yaml"
    log_path="${LOG_DIR}/${name}.log"
    idx=$(( PASSED + FAILED + 1 ))

    echo ""
    echo "── [${idx}/${TOTAL}] ${name}  $(date '+%H:%M:%S') ──"

    if [[ ! -f "${config_path}" ]]; then
        echo "  SKIP: config not found: ${config_path}"
        (( FAILED++ )) || true
        FAILED_NAMES+=("${name} (missing)")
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
        FAILED_NAMES+=("${name}")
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
