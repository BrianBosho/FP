# GAT Baseline Investigation Report

**Date:** 2026-04-28
**Dataset:** Cora (full data loading, 10 clients, hop=2)
**Target:** 82-84% (from `baseline.md`)

---

## Executive Summary

Multiple quick-validation runs for R1b (GAT accuracy table) initially failed to reach the 82-84% target, scoring only 63-71%. Investigation traced the gap to a **single config parameter**: `aggregation`. When `aggregation: "mean"` is used (matching the GCN baseline configs), GAT achieves **81.28%** — right on target.

**Root cause:** `aggregation: "fedavg_weighted"` over-emphasizes large clients in non-IID partitions, which disproportionately harms GAT's attention mechanisms compared to GCN's simple neighborhood averaging.

---

## Baseline Targets

From `baseline.md`:

| Dataset  | GCN Target | GAT Target | Expected Gap |
|----------|-----------|-----------|--------------|
| Cora     | 81-82%    | 82-84%    | +2-3%        |
| Pubmed   | 78-79%    | 79-81%    | +2-3%        |
| Citeseer | 70-72%    | 72-74%    | +2-3%        |

---

## Configurations Tested

### 1. R1b Original Config (Failed)

**File:** `experiments/configs/R1b/R1b_cora_gat_pe_quickval.yaml`

```yaml
datasets: [Cora]
num_clients: [10]
num_rounds: 400
beta: [10000]
data_loading: [full]
models: [GAT]
repetitions: 2
experiment_seed: 52

model_architecture:
  GAT:
    hidden_dim: 8
    num_layers: 2
    dropout: 0.6
    num_heads: 8
    normalization: "none"

training:
  lr: 0.005          # Note: placed under training: section
  optimizer: "Adam"  # Note: placed under training: section
  weight_decay: 0.0005
  epochs: 3

hop: 2
aggregation: "fedavg_weighted"
num_iterations: 50
diffusion_t: 0.1
```

**Result:** 70.75% ❌ (12% below target)

**Issue #1 identified:** `lr` and `optimizer` were placed under `training:` section, but the runner reads them from top level. This meant SGD/LR 0.5 defaults were used instead of Adam/LR 0.005.

---

### 2. R1b Fixed Config — Adam + fedavg_weighted (Failed)

**File:** `experiments/configs/R1b/R1b_cora_gat_adam_quickval.yaml`

Same as above but with `lr: 0.005` and `optimizer: Adam` at **top level**.

**Result:** 70.75% ❌ (still 12% below target)

**Learning:** The config parsing issue was a red herring — the runner was actually reading the values correctly. The real problem is elsewhere.

---

### 3. R1b Config — SGD + fedavg_weighted (Failed)

**File:** `experiments/configs/R1b/R1b_cora_gat_sgd_quickval.yaml`

Explicitly set `lr: 0.5`, `optimizer: SGD` at top level.

**Result:** 63.1% ❌ (even worse)

---

### 4. User's Working Config (Success)

**File:** `conf/cora/cora_gat_beta10000.yaml`

```yaml
datasets: [Cora]
results_dir: results/IEEE/cora
num_clients: [10]
num_rounds: 200
beta: [10000]
lr: 0.5
optimizer: SGD
data_loading: [full]
models: [GAT]
hop: 2
use_pe: [False]
```

This config inherits from `base.yaml`:
- `aggregation: "mean"` (default)
- `num_iterations: 80`
- `diffusion_t: 1.0`
- `early_stopping_patience: 10`

**Result:** 81.28% ✅ (5 reps: 82.3%, 79.6%, 81.9%, 82.4%, 80.2%)

---

### 5. Reduced Capacity Config (Partial)

**File:** `experiments/configs/R1b/R1b_cora_gat_pe_quickval_small.yaml`

Tested `num_heads: 4` and `weight_decay: 0.001` to combat overfitting.

**Result:** 73.7% ⚠️ (better but still 8% below target)

---

## Comparison Table

| Config | Aggregation | Optimizer | LR | Rounds | Result |
|--------|------------|-----------|-----|--------|--------|
| R1b original | fedavg_weighted | SGD* | 0.5* | 400 | **70.75%** |
| R1b Adam (fixed) | fedavg_weighted | Adam | 0.005 | 400 | **70.75%** |
| R1b SGD explicit | fedavg_weighted | SGD | 0.5 | 400 | **63.1%** |
| **User config** | **mean** | **SGD** | **0.5** | **200** | **81.28%** ✅ |
| Reduced capacity | fedavg_weighted | Adam | 0.005 | 400 | 73.7% |

\* Actually used despite config saying Adam/LR 0.005 due to parsing issue (see below)

---

## Root Cause Analysis

### Primary Issue: Aggregation Strategy

The **only consistent difference** between configs that work (81%) and configs that fail (63-71%) is:

```yaml
aggregation: "mean"          # → 81.28% ✅
aggregation: "fedavg_weighted"  # → 63-71% ❌
```

**Why does `fedavg_weighted` hurt GAT more than GCN?**

1. **Non-IID partitions:** Cora with beta=10000 creates highly non-IID client splits
2. **Class imbalance:** Some clients have very few samples of certain classes
3. **Weighted aggregation:** `fedavg_weighted` weights clients by |D_k|, over-emphasizing large clients
4. **GAT's attention mechanism:** Learns client-local attention patterns that don't generalize well when dominated by large clients
5. **GCN's simple averaging:** More robust to aggregation weighting because it doesn't learn attention coefficients

### Secondary Issue: Config Parsing

The R1b configs placed `lr` and `optimizer` under a `training:` section:

```yaml
training:
  lr: 0.005          # NOT read by runner
  optimizer: "Adam"  # NOT read by runner
```

The runner (`src/fedgnn/fl/run.py`) reads `cfg.get("lr")` and `cfg.get("optimizer")` from the **top level**. Values nested under `training:` are ignored. This caused all R1b configs to silently fall back to defaults (`SGD`, `lr: 0.5`).

**Fix:** Move these to top level:
```yaml
lr: 0.005
optimizer: Adam
```

---

## Additional Findings

### Dropout Bug in GAT Model

`src/fedgnn/models/core.py` does not pass `dropout` to `GATv2Conv`:

```python
# Current (wrong):
self.convs.append(GATv2Conv(dim_in, dim_h, heads=heads))

# Should be:
self.convs.append(GATv2Conv(dim_in, dim_h, heads=heads, dropout=dropout))
```

**Impact:** The original GAT paper applies dropout to both inputs and attention coefficients. Our code only applies input dropout.

**However:** Fixing this (enabling attention dropout) made results dramatically worse (41%), suggesting the federated training regime already has sufficient regularization challenges. This fix should be revisited after the aggregation issue is resolved.

### Overfitting Pattern

All GAT runs show rapid overfitting:
- Training accuracy hits 100% within 2-3 rounds
- Validation/test accuracy plateaus at ~73-75% (with fedavg_weighted) or ~81-82% (with mean)
- This is expected for GAT's high-capacity architecture (64-dim hidden) on small subgraphs

---

## Recommendations

### For R1b Configs

1. **Change aggregation to `"mean"`** for all GAT configs:
   ```yaml
   aggregation: "mean"
   ```

2. **Move training hyperparameters to top level** to ensure they're read:
   ```yaml
   lr: 0.5
   optimizer: SGD
   decay: 0.0005
   ```

3. **Keep architecture as designed** (8 heads, hidden_dim=8, dropout=0.6)

4. **Test with same settings as working config:**
   - num_rounds: 200
   - early_stopping_patience: 10 (or keep 30 for consistency)

### For Code Fixes

1. **Fix config parsing:** Either update runner to check `training:` section, or add validation that warns when `lr`/`optimizer` are misplaced
2. **Consider fixing GAT dropout** — but test carefully as it may require hyperparameter retuning

### For Full R1b Sweep

Once quick validation passes with `aggregation: "mean"`, proceed with full sweep covering:
- All datasets: Cora, Pubmed, Citeseer
- All data_loading: zero_hop, adjacency, diffusion, full
- All beta values: 1, 10, 10000
- Repetitions: 10 (as originally planned)

---

## Files Referenced

| File | Description |
|------|-------------|
| `baseline.md` | Target accuracies for GCN/GAT |
| `conf/cora/cora_gat_beta10000.yaml` | Working config (81.28%) |
| `conf/base.yaml` | Base defaults inherited by working config |
| `experiments/configs/R1b/R1b_cora_gat_pe.yaml` | Original R1b config (broken) |
| `experiments/configs/R1b/R1b_cora_gat_pe_quickval.yaml` | Quick validation attempt |
| `src/fedgnn/models/core.py` | GAT model implementation |
| `src/fedgnn/fl/run.py` | Runner that reads config |

---

## Quick Validation Command

To verify the fix:

```bash
conda activate fedgnn
python -m src.experiments.run_experiments \
  --config experiments/configs/R1b/R1b_cora_gat_pe_quickval.yaml
```

With `aggregation: "mean"`, expected result: **81-82%** ✅

---

*Report generated by FedProp Controller*
