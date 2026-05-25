#!/usr/bin/env bash
# Rerun heterophilic GCN configs after optimizer bug fix.
#
# What this covers:
#   - amazon_ratings hop1/hop2  : all reps crashed (optimizer bug)
#   - minesweeper hop1          : 3/10 reps before crash; PARTIAL results
#   - minesweeper hop2          : fresh dir (2-hop-rerun) to bypass stale SKIP_OK results
#   - roman_empire hop1/hop2    : never ran
#   - texas hop1/hop2           : 1 PARTIAL(9) combo each; rest skipped (trusted)
#   - wisconsin hop1/hop2       : 2 PARTIAL(9) combos in 2-hop; rest skipped (trusted)
#
# Usage:
#   bash experiments/scripts/run/run_heterophilic_gcn_rerun.sh
#   nohup bash experiments/scripts/run/run_heterophilic_gcn_rerun.sh > experiments/logs/heterophilic_gcn/rerun_session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/heterophilic_gcn"
CONFIGS_DIR="${REPO_ROOT}/experiments/configs/reruns/heterophilic_gcn"

mkdir -p "${LOG_DIR}"

CONFIGS=(
    # Full reruns — all reps failed or never ran
    "amazon_ratings_hop1"       # all 8 combos failed (optimizer bug)
    "amazon_ratings_hop2"       # all 8 combos failed (optimizer bug)
    "minesweeper_hop1"          # PARTIAL(3); runner will rerun
    "minesweeper_hop2_rerun"    # fresh dir to bypass stale SKIP_OK results
    "roman_empire_hop1"         # never ran
    "roman_empire_hop2"         # never ran
    # Partial completions — runner skips SKIP_OK combos, reruns PARTIAL(9) ones
    "texas_hop1"                # 1 combo at 9/10 (full_beta10000)
    "texas_hop2"                # 1 combo at 9/10 (diffusion_beta10)
    "wisconsin_hop1"            # all SKIP_OK — completes instantly
    "wisconsin_hop2"            # 2 combos at 9/10 (full_beta10, full_beta10000)
)

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
FAILED_NAMES=()

echo "============================================================"
echo " Heterophilic GCN RERUN  -  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs -> ${LOG_DIR}"
echo "============================================================"

for name in "${CONFIGS[@]}"; do
    config_path="${CONFIGS_DIR}/${name}.yaml"
    log_path="${LOG_DIR}/${name}_rerun.log"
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
