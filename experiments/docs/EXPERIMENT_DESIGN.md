# FedProp Experiment Design & Results Structure

## What is an Experiment?

A single experiment is defined by a unique combination of:
- **Dataset** (Cora, Citeseer, Pubmed, ogbn-arxiv, Texas, Wisconsin)
- **Model** (GCN, GAT) — with dataset-specific hyperparameters
- **Propagation** (zero_hop, adjacency, diffusion, full)
- **Beta** (Dirichlet concentration for non-IID partitioning)
- **Hops** (1-hop or 2-hop neighborhood for feature propagation)
- **PE** (positional encoding: false or true, for R1/R1b only)

Each experiment runs **10 repetitions** (5 for ogbn-arxiv) with shifted seeds for statistical significance. The result is a single row: **mean accuracy +/- std**.

## Execution Constraints & Regime

### Hardware
- **All experiments run on GPU** (48GB L40). Feature propagation and training both execute on CUDA.
- CPU-only fallback exists but is not used for production runs.

### One Job = One Experiment = Ten Repetitions (Sequential)
This is the most critical invariant:

> **A queue job is ONE experiment configuration. All 10 repetitions run sequentially within that single job process. There is exactly ONE queue job per (dataset, model, propagation, beta, hops, use_pe) combination.**

The runner (`run_experiments.py`) contains an internal repetition loop — `for i in range(cfg.get("repetitions", 5))` — that runs all 10 seeds one after another in the same process. The queue job waits for all repetitions to finish before marking complete. This means:

- **NOT** 10 queue jobs × 1 repetition each (that was the old broken regime)
- **YES** 1 queue job × 10 sequential repetitions per job

Why this matters: spinning up 10 separate jobs for the same config wastes resources, causes race conditions where later jobs overwrite earlier results, and breaks statistical tracking. All 10 reps must share a single result file to correctly compute mean + std.

### Prior Regime (Broken — Do Not Repeat)
The original queue_builder generated **seed-level jobs**: for each config, it looped `for rep in range(1, repetitions+1)` and created 10 separate queue jobs, one per seed. This produced:
- R1: 960 jobs (192 configs × 5 seeds) instead of 192
- R1b: 720 jobs instead of 144
- Total: 3760 seed-level jobs instead of 556 config-level jobs

The consequence: 10 near-identical processes raced to write the same result file. Later jobs overwrote earlier ones, causing partial/empty result files. The fix was to remove the repetition loop from the queue builder entirely and rely on the runner's internal repetition loop.

### Current Regime (Correct)
- **556 queue jobs** (one per unique config)
- Each job runs **10 sequential repetitions** in one process
- Seed is fixed per config (e.g., `seed=42` for R1/Cora/GCN), with repetition `i` using `seed + i`
- Results: mean accuracy ± std across all repetitions
- `use_pe: [false, true]` creates two separate job entries for R1/R1b (PE is a config dimension, not a repetition)

### Priority Ordering
Lower priority number = runs earlier. R7 (Amazon datasets) has the highest priority numbers and runs last after all other tracks complete.

## Propagation Methods

| Method | Description |
|--------|-------------|
| `zero_hop` | No propagation — raw node features only (baseline) |
| `adjacency` | 1-step or 2-step adjacency normalization (AGP-like) |
| `diffusion` | Approximate diffusion via Chebyshev polynomials |
| `full` | Oracle baseline — full graph access with 3 local epochs per round |

## Experiment Tracks

### R1: Core GCN Accuracy Table — 192 experiments

**Purpose:** Main accuracy comparison across datasets, propagation methods, and partition heterogeneity.

| Variable | Values |
|----------|--------|
| Datasets | Cora, Citeseer, Pubmed, ogbn-arxiv |
| Model | GCN (dataset-specific HPs) |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 10000 |
| Hops | 1, 2 |
| PE (positional encoding) | false, true |
| Clients | 10 |
| Repetitions | 10 (ogbn-arxiv: 5) |

**Model hyperparameters:**
- Cora/Citeseer/Pubmed GCN: 2 layers, hidden=16, dropout=0.5, no normalization
- ogbn-arxiv GCN: 3 layers, hidden=256, dropout=0.5, BatchNorm

**Breakdown:** 4 datasets × 4 propagations × 3 betas × 2 hops × 2 PE variants = **192 configs**

---

### R1b: GAT Accuracy Table — 144 experiments

**Purpose:** Same sweep as R1 but with GAT instead of GCN. Tests whether attention-based propagation interacts with feature propagation.

| Variable | Values |
|----------|--------|
| Datasets | Cora, Citeseer, Pubmed |
| Model | GAT (8 heads, hidden=8, dropout=0.6) |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 10000 |
| Hops | 1, 2 |
| PE (positional encoding) | false, true |
| Clients | 10 |
| Repetitions | 10 |

**Breakdown:** 3 datasets × 4 propagations × 3 betas × 2 hops × 2 PE variants = **144 configs**

---

### R4: IID vs Non-IID Sweep — 16 experiments

**Purpose:** Finer-grained beta sweep on Cora to characterize the non-IID degradation curve. Adds beta=100 to the standard set.

| Variable | Values |
|----------|--------|
| Datasets | Cora |
| Model | GCN |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 100, 10000 |
| Hops | 1 |
| Clients | 10 |
| Repetitions | 10 |

**Breakdown:** 4 propagations x 4 betas = **16 datapoints**

---

### R5: Client-Count Scaling — 132 experiments

**Purpose:** Test how all 4 propagation methods scale with number of federated clients.

| Variable | Values |
|----------|--------|
| Datasets | Cora |
| Model | GCN |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 10000 |
| Clients | 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 |
| Hops | 1 |
| Repetitions | 10 |

**Breakdown:** 11 client counts × 4 propagations × 3 betas = **132 configs**

---

### R6: Heterophilic Graphs — 24 experiments

**Purpose:** Test FedProp on low-homophily graphs where message-passing assumptions may break down.

| Variable | Values |
|----------|--------|
| Datasets | Texas (homophily=0.11), Wisconsin (homophily=0.20) |
| Model | GCN (2 layers, hidden=32, dropout=0.5) |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 10000 |
| Hops | 1 |
| Clients | 10 |
| Repetitions | 10 |

**Breakdown:** 2 datasets x 4 propagations x 3 betas = **24 datapoints**

---

## Summary

| Track | Configs | Datasets | Model | Question |
|-------|--------|----------|-------|----------|
| R1 | 192 | 4 | GCN | Core accuracy table |
| R1b | 144 | 3 | GAT | Attention + propagation interaction |
| R4 | 16 | 1 | GCN | Non-IID degradation curve |
| R5 | 132 | 1 | GCN | Client-count scaling |
| R6 | 24 | 2 | GCN | Heterophilic graph limitations |
| R7 | 48 | 2 | GCN | Amazon datasets (Computers, Photo) |
| **Total** | **556** | | | |

### Current Progress (2026-04-24)

| Track | Jobs | Done | Running | Status | Valid JSON |
|-------|------|------|---------|--------|------------|
| R1_cora | 48 | 35 | 13 | In Progress | 15 |
| R1_citeseer | 48 | 48 | 0 | Done | 15 |
| R1_pubmed | 48 | 48 | 0 | Done | 15 |
| R1_ogbn_arxiv | 48 | 48 | 0 | Done | 15 |
| R1b_cora | 48 | 48 | 0 | Done | 0 |
| R1b_citeseer | 48 | 48 | 0 | Done | 0 |
| R1b_pubmed | 48 | 48 | 0 | Done | 0 |
| R4 | 16 | 16 | 0 | Done | 0 |
| R5 | 132 | 132 | 0 | Done | 0 |
| R6_texas | 12 | 12 | 0 | Done | 0 |
| R6_wisconsin | 12 | 12 | 0 | Done | 0 |
| R7_computers | 24 | 24 | 0 | Done | 0 |
| R7_photo | 24 | 24 | 0 | Done | 0 |

**Note:** Valid JSON = result files with `average_client_result` recorded (not NaN). Most tracks show 0 valid - training CSVs have per-round accuracy but test metrics were not aggregated into JSON summaries. Only R1 has 15 valid entries (same 15 dirs shared across all R1 tasks due to result_dir not encoding hops/use_pe).

## Results CSV Structure

Each experiment produces one row:

| Column | Type | Description |
|--------|------|-------------|
| dataset | str | Cora, Citeseer, Pubmed, ogbn-arxiv, Texas, Wisconsin |
| model | str | GCN, GAT |
| propagation | str | zero_hop, adjacency, diffusion, full |
| beta | float | 1, 10, 100, 10000 |
| hops | int | 1 or 2 |
| num_clients | int | 1, 5, 10, 20 |
| mean_accuracy | float | Average test accuracy across repetitions |
| std_accuracy | float | Standard deviation across repetitions |
| repetitions | int | Number of repetitions (10 or 5) |
| experiment_seed | int | Base seed for reproducibility |

### R7: Amazon Datasets — 48 experiments

**Purpose:** Extended validation on larger Amazon graphs (Computers, Photo) with the same sweep structure as R1.

| Variable | Values |
|----------|--------|
| Datasets | Computers, Photo |
| Model | GCN (same HPs as Cora/Citeseer/Pubmed: hidden=16, 2 layers) |
| Propagations | zero_hop, adjacency, diffusion, full |
| Betas | 1, 10, 10000 |
| Hops | 1, 2 |
| Clients | 10 |
| Repetitions | 10 |

**Breakdown:** 2 datasets × 4 propagations × 3 betas × 2 hops = **48 configs**

> Note: Amazon dataset files must be present at `/home/shared-space/fedgnn-datasets/amazon/computers` and `.../photo` before R7 jobs can run. Runs last (lowest priority).

```
experiments/configs/
  R1/            # GCN core experiments
  R1b/           # GAT experiments
  R4/            # IID vs non-IID sweep
  R5/            # Client-count scaling
  R6/            # Heterophilic graphs
  R7/            # Amazon datasets (Computers, Photo)
```

Each config YAML specifies: datasets, models, data_loading, beta, hops, repetitions, model architecture, training HPs, and device settings. The scheduler launches one job per unique (dataset, model, propagation, beta, hops, use_pe) combination.

## Scheduler & Queue

- `experiments/scheduler/queue.json` — 556 config-level jobs (one per experiment config, all 10 reps run sequentially in each)
- `experiments/scheduler/task_status.json` — per-job completion tracking
- `experiments/scheduler/task_scheduler.py` — cron-based launcher with resource gating
- Results written to `experiments/results/<track>/`
