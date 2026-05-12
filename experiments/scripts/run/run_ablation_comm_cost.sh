#!/usr/bin/env bash
# Run communication cost ablation config.
#
# Usage:
#   bash experiments/scripts/run/run_ablation_comm_cost.sh
#   nohup bash experiments/scripts/run/run_ablation_comm_cost.sh > experiments/logs/ablations/communication_cost/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/ablations/communication_cost"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/ablations/communication_cost"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    "communication_cost_t_sweep"    # diffusion T ∈ {1,5,10,25,50,100} × 2 betas × 5 reps = 60 runs
    "communication_cost_l1_vs_l2"   # 4 ops × hop {1,2} × 2 betas × 5 reps = 80 runs
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " Ablation: Communication Cost  -  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs -> ${LOG_DIR}"
echo "============================================================"

for name in "${CONFIGS[@]}"; do
    config_path="${CONFIGS_DIR}/${name}.yaml"
    log_path="${LOG_DIR}/${name}.log"
    idx=$(( PASSED + FAILED + 1 ))

    echo ""
    echo "-- [${idx}/${TOTAL}] ${name}  $(date '+%H:%M:%S') --"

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
        echo "  FAILED  (exit ${exit_code}) - see ${log_path}"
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
        echo "   - ${name}"
    done
fi
echo "============================================================"
