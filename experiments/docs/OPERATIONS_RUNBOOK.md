# FedProp Experiment Infrastructure — Operations Runbook

**Scope:** Scheduler internals, cron jobs, heartbeat system, validity checks, Linear integration, and how to diagnose and fix problems. For the research design (claims, hyperparameters, run matrix), see `docs/FedProp_Experimental_Design_Locked.md`. For per-track sub-task checklists, see `CHECKLIST.md`.

---

## System Overview

The scheduler is a cron-driven pipeline with four moving parts:

```
┌─────────────────────────────────────────────────────┐
│  every 1 min   monitor.py  →  resource_state.json   │
│  every 30 sec  check_heartbeats.py  (×2 cron entries)│
│  every 5 min   task_scheduler.py  (launches jobs)   │
│  every 5 min   update_linear.py  (pushes to Linear) │
└─────────────────────────────────────────────────────┘
```

All four cron jobs are installed under the same user. The scheduler reads `resource_state.json` (written by the monitor) before launching each job. The heartbeat checker runs independently at higher frequency to detect crashes before the scheduler's next tick.

---

## Cron Jobs

Actual installed crontab (check with `crontab -l`):

```cron
# Monitor — every 1 min: writes GPU/CPU/RAM readings to resource_state.json
* * * * * PYTHONPATH=/home/bosho/davout /home/bosho/.conda/envs/fedgnn/bin/python \
    -m experiment_runner.monitor \
    --write /home/bosho/FP/experiments/scheduler/resource_state.json \
    >> /home/bosho/FP/experiments/scheduler/logs/monitor.log 2>&1

# Heartbeat checker — every 30 sec (implemented as two cron entries offset by 30s)
* * * * * cd /home/bosho/FP && /home/bosho/.conda/envs/fedgnn/bin/python \
    experiments/scheduler/check_heartbeats.py \
    >> experiments/scheduler/logs/heartbeat_check.log 2>&1
* * * * * sleep 30 && cd /home/bosho/FP && /home/bosho/.conda/envs/fedgnn/bin/python \
    experiments/scheduler/check_heartbeats.py \
    >> experiments/scheduler/logs/heartbeat_check.log 2>&1

# Scheduler — every 1 min: checks resources, launches N jobs based on GPU headroom
* * * * * cd /home/bosho/FP && /home/bosho/.conda/envs/fedgnn/bin/python \
    experiments/scheduler/task_scheduler.py --once \
    --queue experiments/scheduler/queue.json \
    --status experiments/scheduler/task_status.json \
    --linear-status experiments/scheduler/linear_state.json \
    --resource-state experiments/scheduler/resource_state.json \
    --runs-dir experiments/scheduler/runs \
    --log experiments/scheduler/logs/task_scheduler.log 2>&1

# Linear update — every 5 min, offset 60s after scheduler fires
*/5 * * * * sleep 60 && cd /home/bosho/FP && /home/bosho/.conda/envs/fedgnn/bin/python \
    experiments/scheduler/update_linear.py \
    >> experiments/scheduler/logs/linear_update.log 2>&1
```

**To pause the scheduler** (leaves running jobs alive):
```bash
python experiments/scheduler/scheduler_control.py pause
```

**To resume:**
```bash
python experiments/scheduler/scheduler_control.py resume
```

---

## Key Files

| File | Purpose |
|------|---------|
| `scheduler/queue.json` | Master job list — 484 jobs, 9 tasks, plus `launch_policy` |
| `scheduler/task_status.json` | Per-job `execution_status` (pending / running / completed / blocked) |
| `scheduler/resource_state.json` | Live GPU/CPU/RAM readings, updated every minute |
| `scheduler/linear_state.json` | Sync state between task IDs and Linear issues |
| `scheduler/linear_issue_map.json` | Maps `task_id` → Linear issue identifier (e.g. `BOS-42`) |
| `scheduler/preflight_status.json` | Pre-flight job statuses — must all be complete before main queue runs |
| `scheduler/ANOMALY.md` | Anomaly report written by outer loop; requires human review |
| `scheduler/STATUS.md` | Human-readable summary: running jobs, ETA, last completions |
| `scheduler/STUCK.md` | Written when no job launched in 5 consecutive scheduler ticks |
| `scheduler/logs/` | All log files (see below) |
| `scheduler/runs/<task>/<attempt_job_id>/` | Per-job working directory with heartbeat, stdout, stderr |

### Log files

| Log | Written by | Contents |
|-----|-----------|---------|
| `logs/monitor.log` | monitor (every 1 min) | GPU/CPU/RAM snapshots |
| `logs/heartbeat_check.log` | check_heartbeats.py (every 30 sec) | done/retry/blocked/timeout events |
| `logs/task_scheduler.log` | task_scheduler.py (every 5 min) | launch decisions, resource gate outcomes |
| `logs/linear_update.log` | update_linear.py (every 5 min+60s) | Linear API calls and responses |
| `logs/outer_loop.log` | outer loop (track progression) | track completion events, anomaly triggers |
| `logs/preflight.log` | pre-flight runner | pre-flight job outcomes |

---

## Resource Gating and Multi-Job Launch

The scheduler runs every minute. Each tick has two stages:

### Stage 1 — Hard gate (minimum thresholds)
These must all pass or the tick launches nothing:

| Threshold | Current value | Blocks when |
|-----------|--------------|-------------|
| `gpu_free_gb_min` | 3 GB | less than 3 GB VRAM free |
| `cpu_load_max` | 5.0 | load ratio > 5.0 (raw load / 24 cores) |
| `ram_free_gb_min` | 8 GB | less than 8 GB RAM free |
| `max_parallel_jobs` | 40 | running jobs ≥ 40 |

### Stage 2 — Memory-aware slot calculation
If the gate passes, the scheduler asks nvidia-smi for live per-process VRAM usage, matches those PIDs to our running jobs via heartbeat files, then computes:

```
per_job_gb  = our_total_vram_used / running_count
              (falls back to gpu_per_job_gb_fallback=2.0 if no jobs are running yet)

headroom_gb = max(gpu_headroom_gb=3.0, total_vram * 0.06)

slots = floor((gpu_free - headroom) / per_job_gb)
slots = min(slots, max_parallel_jobs - running_count)
```

The scheduler then launches exactly `slots` jobs in that tick. This means when 2 jobs are using 4 GB total (2 GB each) and 30 GB is free, it will launch ~13 more jobs that tick rather than 1.

Each launch re-reads `resource_state.json` and re-checks the hard gate before the next job, so a sudden GPU spike stops the batch mid-tick.

### Tuning
All values live in `queue.json → launch_policy`. Edit in place — no restart needed:

```json
{
  "gpu_free_gb_min": 3,
  "cpu_load_max": 5.0,
  "ram_free_gb_min": 8,
  "max_parallel_jobs": 40,
  "gpu_per_job_gb_fallback": 2.0,
  "gpu_headroom_gb": 3.0
}
```

Raise `max_parallel_jobs` if GPU utilization is low. Lower `gpu_headroom_gb` to use more of the available VRAM. Raise `gpu_per_job_gb_fallback` if cold-start launches are causing OOM.

---

## Pre-flight Gate

The scheduler checks for a `queue_with_preflight.json` alongside `queue.json`. If it exists, all jobs in `preflight_status.json` must have `execution_status` of `completed` or `done` before the main queue runs. If pre-flight is incomplete, the scheduler logs `Pre-flight check not complete. Skipping main queue.` and does nothing that tick.

To check pre-flight state:
```bash
python3 -c "
import json
s = json.load(open('experiments/scheduler/preflight_status.json'))
for jid, v in s['jobs'].items():
    print(jid, v['execution_status'])
"
```

---

## Heartbeat System

`check_heartbeats.py` runs every 30 seconds. For each job directory under `scheduler/runs/`, it reads `heartbeat.json` and acts:

### Successful completion
Process is dead **and** a `results_*.json` file exists in the job's `result_dir` → marks `execution_status: completed`.

### Timeout
Process is alive but has been running longer than `estimated_minutes × 4` (default: 120 min × 4 = 480 min). The process receives `SIGTERM`, heartbeat is marked `failed/timeout`, and the job goes through the retry logic below.

### Failure classification
When a process dies without producing results, `stderr.log` is classified as:

| Failure type | Trigger string in stderr | Recovery |
|-------------|-------------------------|---------|
| `oom` | `OutOfMemoryError` or `CUDA out of memory` | Kill Ray stragglers (`pkill -9 ray::IDLE`, `raylet`, etc.), then retry |
| `code_error` | `Traceback` + `Error` or `Exception` | Retry |
| `unknown` | anything else | Retry |

### Retry / blocked logic

Each job has `max_retries: 2` (in `queue.json`). On each failure:
- `retry_count < max_retries` → reset `execution_status` to `pending`, increment `retry_count`
- `retry_count >= max_retries` → set `execution_status` to `blocked`, notify Linear once

---

## Validity Rules

After a job completes, `validity_rules.py` classifies the result as **valid** or **inconclusive**. A result must pass all seven rules:

| Rule | Check | Fail reason |
|------|-------|-------------|
| 1 | No anomalies from parser | NaN/inf/out-of-range detected during parsing |
| 2 | `primary_value` exists and is numeric | Metric not written to result file |
| 3 | Not NaN or inf | Explicit NaN/inf guard |
| 4 | Within `valid_range` | Outside [0.0, 1.0] (per job spec) |
| 5 | Above `expected_min` | Below dataset/propagation-specific sanity floor |
| 6 | Diffusion soft floor ≥ 0.1 | Catches unresolved diffusion NaN bug (historically recurring) |
| 7 | `result_dir` exists on disk | Result directory was never created |

A result that passes all rules is counted as **valid** in STATUS.md. An inconclusive result means the job completed (process exited cleanly, file written) but the numbers don't meet the scientific bar — it does not auto-retry.

---

## Linear Integration

### Mapping
`linear_issue_map.json` maps each `task_id` (e.g. `R1_cora`) to a Linear issue identifier (e.g. `BOS-42`). Linear API key is loaded from `/home/bosho/davout/.env` (`LINEAR_API_KEY=...`).

### Automatic state transitions
- **First job in task launches** → issue moved to `In Progress`, comment posted
- **Job becomes blocked** → comment posted once with failure reason and retry count
- **All jobs in task complete** → issue moved to `Done`, comment posted

### Description updates
While a task is `In Progress`, every scheduler tick rewrites the issue description with a markdown checklist grouped by (propagation × beta × hops), showing `[x]` done, `[~]` running, `[!]` failed, `[ ]` pending.

### Manual Linear update
```bash
cd /home/bosho/FP
/home/bosho/.conda/envs/fedgnn/bin/python experiments/scheduler/update_linear.py
```

---

## Queue Structure

`queue.json` has two top-level arrays:

- **`tasks`** — 9 logical tasks, each with a `task_id`, `display_name`, and `children` (propagation groups, each listing their `job_ids`)
- **`jobs`** — 484 flat job entries, each specifying `job_id`, `dataset`, `model`, `propagation`, `beta`, `hops`, `use_pe`, `n_clients`, `config_path`, `result_dir`, `priority`, `estimated_minutes`, `max_retries`, `valid_range`, `expected_min`

Jobs are launched in ascending `priority` order. Lower number = runs sooner.

**Current queue coverage:** R1 (192), R1b (144), R4 (16), R5 (132) = 484 jobs. R6 (24) and R7 (48) are not yet registered in `queue.json`.

---

## Diagnosing Problems

### Check overall status
```bash
python3 -c "
import json
from collections import Counter
raw = json.load(open('experiments/scheduler/task_status.json'))
jobs = raw['jobs']
print(Counter(v['execution_status'] for v in jobs.values()))
"
```

### Find blocked jobs
```bash
python3 -c "
import json
raw = json.load(open('experiments/scheduler/task_status.json'))
for jid, v in raw['jobs'].items():
    if v['execution_status'] == 'blocked':
        print(jid, '|', v.get('failure_reason'), '| retries:', v.get('retry_count'))
"
```

### Read a failed job's stderr
```bash
cat experiments/scheduler/runs/<task_group_id>/attempt_<job_id>/stderr.log
```

Example:
```bash
cat experiments/scheduler/runs/R1_cora/attempt_R1_cora_GCN_diffusion_beta1_hops1_pe0/stderr.log
```

### Manually unblock a job (reset to pending)
Edit `task_status.json` — find the job entry and set:
```json
{
  "execution_status": "pending",
  "retry_count": 0
}
```
The scheduler will pick it up on its next tick (within 5 minutes).

### Check resource state
```bash
python3 -c "import json; print(json.dumps(json.load(open('experiments/scheduler/resource_state.json')), indent=2))"
```

### Check if scheduler is running
```bash
tail -20 experiments/scheduler/logs/task_scheduler.log
```
Each line is one tick. `launch_ok=True launched=1` means a job was dispatched. `launch_ok=False reason=...` means the resource gate blocked it.

### Check heartbeat checker activity
```bash
tail -30 experiments/scheduler/logs/heartbeat_check.log
```
Lines prefixed `[done]`, `[retry N/2]`, `[blocked]`, or `[timeout]`.

### Force-bump a task to top priority
```bash
python experiments/scheduler/scheduler_control.py priority <task_id> 1
```

---

## Procedure: Adding R6 and R7 to the Queue

R6 (Texas, Wisconsin — 24 jobs) and R7 (Amazon Computers, Photo — 48 jobs) are not yet in `queue.json`. To add them:

1. Run the queue builder for those tracks:
   ```bash
   python experiments/scheduler/queue_builder_v2.py --tracks R6 R7
   ```
2. Verify the generated entries look correct (check `job_id` format, `priority` is higher than R5).
3. Append the new jobs and tasks into `queue.json` — do not overwrite the existing `launch_policy` or currently-running jobs.
4. Add corresponding entries to `linear_issue_map.json` for Linear tracking.
5. The scheduler will pick them up automatically on the next tick.

---

## Procedure: Pausing and Resuming

**Pause** (leaves in-flight jobs running to completion):
```bash
python experiments/scheduler/scheduler_control.py pause
```
This comments out the `task_scheduler.py` cron entry. Monitor and heartbeat checker remain active, so running jobs still get tracked and their results recorded.

**Resume:**
```bash
python experiments/scheduler/scheduler_control.py resume
```

**Check scheduler pause state:**
```bash
crontab -l | grep task_scheduler
# If the line starts with "# PAUSED:" the scheduler is paused
```

---

## Source of Truth Hierarchy

When different documents disagree, trust in this order:

1. **`task_status.json`** — actual job completion state (live)
2. **`resource_state.json`** — live hardware readings
3. **`logs/heartbeat_check.log`** — what actually happened to each job
4. **`ANOMALY.md` / `STATUS.md`** — derived summaries, may be one outer-loop tick stale
5. **`EXPERIMENT_DESIGN.md`** (progress table) — manually maintained, often stale; do not trust for live status
