#!/usr/bin/env bash
# Run all pending sweeps sequentially: heterophilic GCN reruns then ablations.
# Ablation configs that don't exist yet are skipped gracefully — fill in the
# YAMLs under experiments/configs/reruns/ablations/ to activate them.
#
# Usage:
#   bash experiments/scripts/run/run_pending_sweeps.sh
#   nohup bash experiments/scripts/run/run_pending_sweeps.sh > experiments/logs/pending_sweeps/session.log 2>&1 &

set -euo pipefail

PYTHON="/home/bosho/.conda/envs/fedgnn/bin/python"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/experiments/logs/pending_sweeps"
HETERO_DIR="${REPO_ROOT}/experiments/configs/reruns/heterophilic_gcn"
ABL_CC_DIR="${REPO_ROOT}/experiments/configs/reruns/ablations/client_count"
ABL_BETA_DIR="${REPO_ROOT}/experiments/configs/reruns/ablations/beta"
ABL_COMM_DIR="${REPO_ROOT}/experiments/configs/reruns/ablations/communication_cost"

mkdir -p "${LOG_DIR}"

# Each entry: "config_path:::log_name"
CONFIGS=(
    # ── Heterophilic GCN reruns (4 ops × 3β × 10 reps = 120 runs each) ───────
    "${HETERO_DIR}/texas_hop1.yaml:::hetero_texas_hop1"          # 120 runs
    "${HETERO_DIR}/texas_hop2.yaml:::hetero_texas_hop2"          # 120 runs
    "${HETERO_DIR}/wisconsin_hop1.yaml:::hetero_wisconsin_hop1"  # 120 runs
    "${HETERO_DIR}/wisconsin_hop2.yaml:::hetero_wisconsin_hop2"  # 120 runs

    # ── Ablation: client count (configs pending) ──────────────────────────────
    "${ABL_CC_DIR}/cora_topup.yaml:::ablation_cc_cora"
    "${ABL_CC_DIR}/citeseer.yaml:::ablation_cc_citeseer"
    "${ABL_CC_DIR}/pubmed.yaml:::ablation_cc_pubmed"

    # ── Ablation: beta (configs pending) ─────────────────────────────────────
    "${ABL_BETA_DIR}/cora.yaml:::ablation_beta_cora"
    "${ABL_BETA_DIR}/citeseer.yaml:::ablation_beta_citeseer"
    "${ABL_BETA_DIR}/texas.yaml:::ablation_beta_texas"
    "${ABL_BETA_DIR}/wisconsin.yaml:::ablation_beta_wisconsin"

    # ── Ablation: communication cost ─────────────────────────────────────────
    "${ABL_COMM_DIR}/communication_cost_t_sweep.yaml:::ablation_comm_cost_t_sweep"
    "${ABL_COMM_DIR}/communication_cost_l1_vs_l2.yaml:::ablation_comm_cost_l1_vs_l2"
)
# Heterophilic total: 480 runs  |  Ablations: pending configs

TOTAL="${#CONFIGS[@]}"
PASSED=0
FAILED=0
SKIPPED=0
FAILED_NAMES=()

echo "============================================================"
echo " Pending sweeps  —  $(date '+%Y-%m-%d %H:%M:%S')"
echo " ${TOTAL} configs  |  logs → ${LOG_DIR}"
echo "============================================================"

for entry in "${CONFIGS[@]}"; do
    config_path="${entry%%:::*}"
    log_name="${entry##*:::}"
    log_path="${LOG_DIR}/${log_name}.log"
    idx=$(( PASSED + FAILED + SKIPPED + 1 ))

    echo ""
    echo "── [${idx}/${TOTAL}] ${log_name}  $(date '+%H:%M:%S') ──"

    if [[ ! -f "${config_path}" ]]; then
        echo "  SKIP: config not found: ${config_path}"
        (( SKIPPED++ )) || true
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
echo " Passed: ${PASSED}  Failed: ${FAILED}  Skipped: ${SKIPPED}  (of ${TOTAL})"
if [[ "${#FAILED_NAMES[@]}" -gt 0 ]]; then
    echo " Failed configs:"
    for name in "${FAILED_NAMES[@]}"; do
        echo "   • ${name}"
    done
fi
echo "============================================================"
