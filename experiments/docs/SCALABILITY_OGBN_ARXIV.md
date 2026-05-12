# Scalability Experiments — OGBN-Arxiv

**Focus:** GCN on OGBN-Arxiv only.  
**Goal:** Establish peak performance per propagation mode, then run the full scalability suite efficiently.  
**Target accuracy (GCN full/centralized):** 70–72%

---

## Overview

| Phase | What | Time estimate |
|---|---|---|
| 1 | Smoke test — verify pipeline runs end-to-end | ~10 min |
| 2 | Peak diagnostic — find best accuracy per mode | ~3–5 h |
| 3 | Efficiency changes — mixed-precision propagation | ~30 min (code) |
| 4 | Full scalability run — paper-quality results | ~12–20 h |

All configs live in `experiments/configs/scalability/`.  
All results land in `experiments/results/scalability/ogbn_arxiv_*/`.

---

## Baseline Target

| Mode | IID (β=10000) target | non-IID (β=1) target |
|---|---|---|
| `full` (ceiling) | 70–72% | 65–70% |
| `adjacency` | ≥68% | ≥62% |
| `diffusion` | ≥68% | ≥62% |
| `zero_hop` (floor) | ~60–63% | ~55–60% |

---

## Step 1 — Smoke Test

**Purpose:** Confirm the pipeline works before spending GPU hours. One config, one rep, 50 rounds.

### 1a. Create the smoke config

Create file: `experiments/configs/scalability/S1_smoke.yaml`

```yaml
# S1-smoke: single quick run to verify ogbn-arxiv pipeline end-to-end.
# One mode (full), one beta (IID), one rep, 50 rounds. Should finish in ~5-10 min.

datasets: [ogbn-arxiv]
num_clients: [10]
num_rounds: 50
beta: [10000]
data_loading: [full]
models: [GCN]
use_pe: [false]

repetitions: 1
experiment_seed: 342
results_dir: experiments/results/scalability/ogbn_arxiv_smoke
save_results: true
resume_completed: false
hop: 2
use_wandb: false
epochs: 3
early_stopping_patience: 10

model_architecture:
  GCN:
    hidden_dim: 256
    num_layers: 3
    dropout: 0.5
    normalization: "batch"

training:
  lr: 0.01
  optimizer: "Adam"
  weight_decay: 0
  epochs: 3
  patience: 10

num_iterations: 50
diffusion_t: 0.1
aggregation: "fedavg_weighted"

device: cuda
feature_prop_device: cuda
keep_data_on_gpu: false
adaptive_device: true
adaptive_time_threshold_sec: 120
max_concurrent_clients: 10
use_amp: true
```

### 1b. Run it

```bash
mkdir -p logs/scalability

python -m src.fedgnn.experiments.run_experiments \
    --config experiments/configs/scalability/S1_smoke.yaml \
    2>&1 | tee logs/scalability/smoke.log
```

### 1c. Check it worked

```bash
# Should see a results JSON with at least 1 round entry
ls experiments/results/scalability/ogbn_arxiv_smoke/
cat experiments/results/scalability/ogbn_arxiv_smoke/*/results_*.json | python -m json.tool | grep -E "average|accuracy"
```

**Pass criteria:** A `results_*.json` exists and contains a numeric accuracy. If this fails, fix the error before proceeding.

---

## Step 2 — Peak Performance Diagnostic

**Purpose:** Find the accuracy ceiling for each propagation mode before committing to the full 5-rep × 1000-round run. Uses 3 reps and 300 rounds — enough signal, not the full cost.

### 2a. Create the peak config

Create file: `experiments/configs/scalability/S1_peak.yaml`

```yaml
# S1-peak: peak performance diagnostic for OGBN-Arxiv.
# All 4 propagation modes x 2 betas, 3 reps, 300 rounds.
# Run this BEFORE the full S1 run to confirm accuracy targets are reachable.

datasets: [ogbn-arxiv]
num_clients: [10]
num_rounds: 300
beta: [10000, 1]
data_loading: [zero_hop, full, adjacency, diffusion]
models: [GCN]
use_pe: [false]

repetitions: 3
experiment_seed: 342
results_dir: experiments/results/scalability/ogbn_arxiv_peak
save_results: true
resume_completed: true
hop: 2
use_wandb: false
epochs: 3
early_stopping_patience: 30

model_architecture:
  GCN:
    hidden_dim: 256
    num_layers: 3
    dropout: 0.5
    normalization: "batch"

training:
  lr: 0.01
  optimizer: "Adam"
  weight_decay: 0
  epochs: 3
  patience: 30

num_iterations: 50
diffusion_t: 0.1
aggregation: "fedavg_weighted"

device: cuda
feature_prop_device: cuda
keep_data_on_gpu: false
adaptive_device: true
adaptive_time_threshold_sec: 120
max_concurrent_clients: 10
use_amp: true
```

### 2b. Run it

```bash
python -m src.fedgnn.experiments.run_experiments \
    --config experiments/configs/scalability/S1_peak.yaml \
    2>&1 | tee logs/scalability/peak.log
```

### 2c. Read the results

```bash
# Print a summary table of all completed results
python experiments/consolidate_results.py \
    --results_dir experiments/results/scalability/ogbn_arxiv_peak \
    --verbose
```

**Pass criteria:**
- `full` mode reaches ≥68% IID — confirms training setup is correct
- `adjacency` or `diffusion` reaches ≥65% IID — confirms propagation is working
- If `full` is below 65%, there is a training bug to fix before continuing

**Decision gate:** If targets are not met, DO NOT run Step 4. Debug first.

---

## Step 3 — Efficiency Changes (Code)

**Purpose:** Make the 12–20 h full run faster and less memory-intensive. OGBN-Arxiv has 169K nodes and 1.17M edges — much larger than Cora. Two targeted changes only.

### Change 3a — Mixed-precision feature propagation

**File:** `src/fedgnn/data/propagation.py`  
**Function:** `propagate_features()`  
**What:** Add a `prop_dtype` config key. When set to `bfloat16`, cast the feature tensor and sparse matrix to bf16 before the 50-iteration SpMM loop, then cast back to float32 afterward.  
**Why:** Halves memory for the feature matrix (169K × 128 = ~86 MB → ~43 MB per client). Runs ~2× faster on L40 Tensor Cores.  
**Risk:** Low. bf16 has the same exponent range as float32. Fallback to float32 on error.

**Where to insert** (after all matrix construction, before the iteration loop):

```python
# --- mixed-precision setup ---
_prop_dtype_str = (config or {}).get("prop_dtype", "float32")
_cast_dtype = None
if _prop_dtype_str in ("float16", "fp16"):
    _cast_dtype = torch.float16
elif _prop_dtype_str in ("bfloat16", "bf16"):
    _cast_dtype = torch.bfloat16

if _cast_dtype is not None and mode not in ("heat_kernel_exact", "page_rank"):
    try:
        out = out.to(_cast_dtype)
        if adj is not None:
            adj = adj.to(_cast_dtype)
        if mode in ("chebyshev_diffusion", "chebyshev_diffusion_operator") and Z_cached is not None:
            Z_cached = Z_cached.to(_cast_dtype)
        if mode == "appnp":
            X0 = X0.to(_cast_dtype)
        x_anchor = x[mask].to(_cast_dtype)
    except Exception as _e:
        print(f"[propagation] prop_dtype={_prop_dtype_str} cast failed ({_e}); using float32")
        out = out.to(torch.float32)
        _cast_dtype = None
        x_anchor = x[mask]
else:
    _cast_dtype = None
    x_anchor = x[mask]
```

**Inside the loop** — replace:
```python
out[mask] = x[mask]
```
with:
```python
out[mask] = x_anchor
```

**After the loop** — add:
```python
if _cast_dtype is not None:
    out = out.to(torch.float32)
```

---

### Change 3b — Convergence check interval

**File:** `src/fedgnn/data/propagation.py`  
**What:** Add a `convergence_check_interval` config key. Instead of calling `out.clone()` every iteration (50×), only clone every N iterations.  
**Why:** For 169K × 128 float32, each `clone()` copies ~86 MB. At 50 iters × 10 clients = 500 clones per round. Setting interval to 5 reduces this to 100.  
**Risk:** Zero on accuracy. Convergence check fires less often but still fires.

**Where:** In the convergence block inside the iteration loop:

```python
# replace:
if prev_out is not None:
    delta = ...
prev_out = out.clone()

# with:
_check_interval = max(1, int((config or {}).get("convergence_check_interval", 1)))
if i % _check_interval == 0:
    if prev_out is not None:
        delta = torch.norm(out.float() - prev_out.float()).item()
        ...  # rest of existing convergence logic unchanged
    prev_out = out.clone()
```

---

## Step 4 — Full Scalability Run

**Purpose:** Paper-quality results. 5 reps × 1000 rounds × 4 modes × 2 betas = 40 configs.

### 4a. Update the full config

Edit `experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml` — add two lines at the bottom:

```yaml
# Efficiency flags (added after Step 3 code changes are in place)
prop_dtype: bfloat16
convergence_check_interval: 5
```

### 4b. Run it

```bash
python -m src.fedgnn.experiments.run_experiments \
    --config experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml \
    2>&1 | tee logs/scalability/S1_full.log
```

Monitor GPU usage in a separate terminal:
```bash
watch -n 30 nvidia-smi
```

Monitor log tail:
```bash
tail -f logs/scalability/S1_full.log
```

---

## Step 5 — Runner Script

**Purpose:** One script to run all phases in order with logging.

Create file: `experiments/run_scalability.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_ROOT/logs/scalability"
mkdir -p "$LOG_DIR"
TS=$(date +"%Y%m%d_%H%M%S")

run_phase() {
    local label="$1"
    local config="$2"
    local log="$LOG_DIR/${label}_${TS}.log"
    echo ""
    echo "========================================"
    echo " Phase: $label"
    echo " Config: $config"
    echo " Log: $log"
    echo "========================================"
    python -m src.fedgnn.experiments.run_experiments --config "$config" 2>&1 | tee "$log"
    echo "[DONE] $label"
}

# Phase 1: smoke
run_phase "smoke"    "experiments/configs/scalability/S1_smoke.yaml"

# Phase 2: peak diagnostic
run_phase "peak"     "experiments/configs/scalability/S1_peak.yaml"

# Phase 4: full run (uncomment after Step 3 code changes are confirmed)
# run_phase "S1_full" "experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml"

echo ""
echo "All phases complete. Results in experiments/results/scalability/"
```

Make it executable:
```bash
chmod +x experiments/run_scalability.sh
```

---

## Execution Order

```
Step 1  →  smoke test          (~10 min)   fix any errors here
Step 2  →  peak diagnostic     (~3–5 h)    confirm accuracy targets
Step 3  →  code changes        (~30 min)   apply before full run
Step 4  →  full S1 run         (~12–20 h)  paper results
```

Do not proceed to the next step if the current one fails.

---

## File Checklist

| # | File | Action |
|---|---|---|
| 1 | `experiments/configs/scalability/S1_smoke.yaml` | Create |
| 2 | `experiments/configs/scalability/S1_peak.yaml` | Create |
| 3 | `src/fedgnn/data/propagation.py` | Modify (Step 3a + 3b) |
| 4 | `experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml` | Modify (+2 lines) |
| 5 | `experiments/run_scalability.sh` | Create |

**No other files are touched.**
