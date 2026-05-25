#!/usr/bin/env bash
# Waits for run_large_gcn.sh to finish, then runs pending sweeps.
cd /home/bosho/FP
echo "[queue] $(date) — waiting for run_large_gcn.sh (PID $(pgrep -f run_large_gcn.sh))..."
while pgrep -f run_large_gcn.sh > /dev/null; do
    sleep 60
done
echo "[queue] $(date) — run_large_gcn.sh done. Starting pending sweeps..."
bash experiments/scripts/run/run_pending_sweeps.sh
