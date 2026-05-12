#!/usr/bin/env bash
# Single script for all large-dataset GCN experiments:
#   Amazon Computers & Photos (2-hop, no PE) — small, fast, run first
#   OGBN-ArXiv (1-hop & 2-hop, PE and no-PE)  — large, slow, run after
#
# Run order prioritises getting Amazon results quickly, then ArXiv smallest→largest.
#
# Usage:
#   bash experiments/scripts/run/run_large_gcn.sh
#   nohup bash experiments/scripts/run/run_large_gcn.sh > experiments/logs/large_gcn/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/large_gcn"
AMAZON_DIR="${REPO_ROOT}/experiments/configs/reruns/amazon_gcn"
ARXIV_DIR="${REPO_ROOT}/experiments/configs/reruns/arxiv_gcn"

mkdir -p "${LOG_DIR}"

# Each entry: "config_path:::log_name"
CONFIGS=(
    # ── Amazon (small, max_concurrent_clients=10, clears fast) ──────────────
    "${AMAZON_DIR}/computers_2hop_nope.yaml:::amazon_computers_2hop_nope"   # 4 ops × 3β × 5 = 60 runs
    "${AMAZON_DIR}/photos_2hop_nope.yaml:::amazon_photos_2hop_nope"         # 4 ops × 3β × 5 = 60 runs
    # ── ArXiv (large, max_concurrent_clients=2, smallest configs first) ─────
    "${ARXIV_DIR}/2hop_nope_full_missing.yaml:::arxiv_2hop_nope_full_missing"  # 1 op × 1β × 5 =  5 runs
    "${ARXIV_DIR}/1hop_pe.yaml:::arxiv_1hop_pe"                               # 2 ops × 2β × 5 = 20 runs
    "${ARXIV_DIR}/2hop_pe.yaml:::arxiv_2hop_pe"                               # 2 ops × 2β × 5 = 20 runs
    "${ARXIV_DIR}/2hop_nope.yaml:::arxiv_2hop_nope"                           # 3 ops × 2β × 5 = 30 runs
    "${ARXIV_DIR}/1hop_nope.yaml:::arxiv_1hop_nope"                           # 4 ops × 2β × 5 = 40 runs
)
# Total: 60 + 60 + 5 + 20 + 20 + 30 + 40 = 235 runs

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " Large-dataset GCN run  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  235 total runs  |  logs → ${LOG_DIR}"
echo "============================================================"

for entry in "${CONFIGS[@]}"; do
    config_path="${entry%%:::*}"
    log_name="${entry##*:::}"
    log_path="${LOG_DIR}/${log_name}.log"
    idx=$(( PASSED + FAILED + 1 ))

    echo ""
    echo "── [${idx}/${TOTAL}] ${log_name}  $(date '+%H:%M:%S') ──"

    if [[ ! -f "${config_path}" ]]; then
        echo "  SKIP: config not found: ${config_path}"
        (( FAILED++ )) || true
        FAILED_NAMES+=("${log_name} (missing)")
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
        FAILED_NAMES+=("${log_name}")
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
