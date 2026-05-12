#!/usr/bin/env bash
# Follow-up gap-fill runs — to be launched AFTER run_gcn_gaps.sh completes.
# Covers cells that needed exact topup counts not achievable in one broad YAML,
# plus a 2-rep residual for two Citeseer 1-hop cells that will be short.
#
# Usage:
#   bash experiments/scripts/run/run_gcn_gaps_followup.sh
#   nohup bash experiments/scripts/run/run_gcn_gaps_followup.sh > experiments/logs/gcn_gaps/followup.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/gcn_gaps"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/gcn_gaps"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    # Citeseer 1-hop
    "citeseer/1hop_nope_zero_hop_beta1_topup"   # zero_hop β=1: 3+7=10
    "citeseer/1hop_nope_residual"               # full+diff β=1: 2 safety reps
    # Citeseer 2-hop
    "citeseer/2hop_nope_adjdiff_topup"          # adj+diff β=1&10000: 3+7=10
    "citeseer/2hop_nope_full_topup"             # full β=1&10000: 6+4=10
    # Pubmed 2-hop
    "pubmed/2hop_nope_adjdiff_topup"            # adj+diff β=10&10000: 3+7=10
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " GCN gap-fill FOLLOW-UP  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs → ${LOG_DIR}"
echo "============================================================"

for rel in "${CONFIGS[@]}"; do
    config_path="${CONFIGS_DIR}/${rel}.yaml"
    log_path="${LOG_DIR}/${rel//\//_}.log"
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
