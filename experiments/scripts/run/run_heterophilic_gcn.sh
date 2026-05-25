#!/usr/bin/env bash
# Run supported heterophilic GCN configs sequentially.
#
# Usage:
#   bash experiments/scripts/run/run_heterophilic_gcn.sh
#   nohup bash experiments/scripts/run/run_heterophilic_gcn.sh > experiments/logs/heterophilic_gcn/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/heterophilic_gcn"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/heterophilic_gcn"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    # Geom-GCN splits (Table A)
    "texas_hop1"            # 4 ops x 2 betas x 10 reps = 80 runs
    "texas_hop2"            # 4 ops x 2 betas x 10 reps = 80 runs
    "wisconsin_hop1"        # 4 ops x 2 betas x 10 reps = 80 runs
    "wisconsin_hop2"        # 4 ops x 2 betas x 10 reps = 80 runs
    # Platonov benchmark splits (Table B)
    "amazon_ratings_hop1"   # 4 ops x 2 betas x 10 reps = 80 runs
    "amazon_ratings_hop2"   # 4 ops x 2 betas x 10 reps = 80 runs
    "minesweeper_hop1"      # 4 ops x 2 betas x 10 reps = 80 runs
    "minesweeper_hop2"      # 4 ops x 2 betas x 10 reps = 80 runs
    "roman_empire_hop1"     # 4 ops x 2 betas x 10 reps = 80 runs
    "roman_empire_hop2"     # 4 ops x 2 betas x 10 reps = 80 runs
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " Heterophilic GCN run  -  $(date '+%Y-%m-%d %H:%M:%S')"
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
