#!/usr/bin/env bash
# Run all Planetoid GCN gap-fill configs sequentially.
# Logs each run to a timestamped file under experiments/logs/gcn_gaps/.
# On failure, records the error and continues to the next config.
#
# Usage:
#   bash experiments/scripts/run/run_gcn_gaps.sh
#   nohup bash experiments/scripts/run/run_gcn_gaps.sh > experiments/logs/gcn_gaps/session.log 2>&1 &
#
# W&B runs appear in project FGL4 (set in conf/base.yaml).

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/gcn_gaps"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/gcn_gaps"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    # ── Cora ─────────────────────────────────────────────────────────────────
    "cora/1hop_pe_topup"
    "cora/1hop_nope_fill"
    "cora/2hop_nope_fill"
    "cora/2hop_pe_topup"
    # ── Citeseer ─────────────────────────────────────────────────────────────
    "citeseer/1hop_pe_fill"
    "citeseer/1hop_nope_fill"
    "citeseer/2hop_nope_fill"
    "citeseer/2hop_pe_topup"
    # ── Pubmed ───────────────────────────────────────────────────────────────
    "pubmed/1hop_pe_fill"
    "pubmed/2hop_nope_fill"
    "pubmed/2hop_pe_topup"
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " GCN gap-fill run  —  $(date '+%Y-%m-%d %H:%M:%S')"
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

    # Run, capturing output to log file and also printing to terminal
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
