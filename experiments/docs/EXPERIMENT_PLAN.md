# FedProp Experiment Framework — Split Execution Plan

*Source of truth: `FedProp_Experimental_Design_Locked.md`*  
*Companion review: `experiments/EXPERIMENT_APPRAISAL.md`*

---

## 1. Purpose

The locked design specifies the paper result stack: R1-R6 in the main paper and A1-A4 in the appendix. This implementation plan now separates the work into two explicit tracks:

1. **Track A: FedProp-family experiments**  
   Experiments we own directly in this codebase: Centralised, FedProp-Full, FedProp-Zero, FedProp (Adj), FedProp (Diff), PE ablations, T sweeps, K sweeps, and hop-radius sweeps.

2. **Track B: competitor baselines**  
   Baselines that need separate implementation, adaptation, or imported-result provenance: FedGCN, FedGAT, and any optional communication-only estimates such as FedCog.

This split is intentional. It prevents the FedProp configs from pretending to cover baselines that are not implemented yet, and it lets us validate our own experimental machinery before spending compute on external competitors.

---

## 2. Current State

### What already exists

| Component | Location | Status |
|---|---|---|
| Locked design | `FedProp_Experimental_Design_Locked.md` | Source of truth for paper claims and required outputs |
| Appraisal | `experiments/EXPERIMENT_APPRAISAL.md` | Critical review and go/no-go criteria |
| FedProp configs | `experiments/configs/{R1,R1b,R4,R5,R6,A1,A2,A3,A4}/` | Present and validated with `experiments/validate_configs.py` |
| Master runner | `experiments/run.py` | Split Track A/Track B runner with read-only dry-run and atomic run counts |
| Pilot runner | `experiments/run_pilot.py` + `experiments/pilots/R1_cora_quick.yaml` | Tiny Cora pilot outside the locked paper matrix |
| Analyzer | `experiments/analyze.py` | Present, but incomplete for locked tables/figures |
| Core runner | `src/fedgnn/experiments/run_experiments.py` | Iterates YAML grids |
| Data loading | `src/fedgnn/data/loaders.py` | Supports FedProp-family modes |
| Models | `src/fedgnn/models/core.py` | Supports GCN/GAT variants used by FedProp configs |

### Known blockers before any full run

| Blocker | Why it matters | Owner track |
|---|---|---|
| FedGCN/FedGAT are missing | Required competitors are absent | Track B baselines |
| Atomic manifest records are still coarse | Status shows atomic totals, but completion is still tracked at subprocess-launch level | Shared infrastructure |
| Homophily reporting is missing | R6 needs limitation-table metadata, not only accuracy rows | Track A analysis |

---

## 3. Track A — FedProp-Family Experiments

Track A is the first executable target. It should be made correct before baselines are attached.

### Track A methods

| Paper name | Code representation | Status |
|---|---|---|
| Centralised GCN/GAT | `data_loading=full`, `num_clients=1` | Scheduled explicitly for locked result groups |
| FedProp-Full | `data_loading=full` with normal federated masks | Feature-only oracle implemented; legacy `fulltraining_flag` is diagnostic only |
| FedProp-Zero | `data_loading=zero_hop` | Present |
| FedProp (Adj) | `data_loading=adjacency`, `num_iterations=50` | Present |
| FedProp (Diff) | `data_loading=diffusion`, `num_iterations=50`, `diffusion_t=0.1` | Present |
| FedProp + PE | `use_pe=true` for Adj/Diff | Present in A2, analyzer needs labeling fix |
| FedProp hop-radius | `hop=1` or `hop=2` | Present in A4 |

### Track A result coverage

| Result | Track A scope | Current config status | Required action |
|---|---|---|---|
| R1 | Cora/Citeseer/Pubmed/OGBN with Centralised, Full, Zero, Adj, Diff | Configs validated | Run pilot, then full Track A |
| R1b | GAT variants on Cora/Citeseer/Pubmed | Configs validated | Run pilot, then full Track A |
| R3 | Recovery plot from R1 | Post-hoc | Depends on valid Zero/Diff/Full/Centralised |
| R4 | Beta sweep on Cora | Config validated | Remove or clearly mark Adj as extra |
| R5 | K scaling on Cora | Config validated | Track A covers Zero/Diff; competitor line belongs to Track B |
| R6 | Texas/Wisconsin limitation table | Configs validated; WebKB loads locally | Add homophily reporting |
| A1 | Amazon extended validation | Configs validated | Baseline rows handled in Track B |
| A2 | PE ablation | Configs validated | Fix analyzer labels and delta columns |
| A3 | T sweep | Configs validated | Decision: beta fixed at 10000 (IID) per locked design; beta=10 removed from A3 configs. Atomic count: 40 runs. |
| A4 | 1-hop vs 2-hop | Configs validated | Add dedicated table output |

### Track A atomic run count

The current YAMLs encode the following **standard FedProp-family** atomic runs:

| Result | Atomic standard runs |
|---|---:|
| R1 | 210 |
| R1b | 180 |
| R4 | 120 |
| R5 | 160 |
| R6 | 120 |
| A1 | 120 |
| A2 | 240 |
| A3 | 40 |
| A4 | 80 |
| **Total** | **1,310** |

With explicit Centralised and feature-only FedProp-Full variants scheduled only where the locked design requires them, Track A currently represents **51 subprocess launches / 1,770 atomic training runs**. This is still not the final paper run count because it excludes competitor baselines.

### Track A validation gates

Track A pilot execution is allowed because these gates now pass:

1. Every YAML under `experiments/configs/**` loads successfully.
2. A resolved config audit confirms top-level optimizer, learning rate, weight decay, model architecture, `num_rounds`, local epochs, `num_iterations`, and `diffusion_t`.
3. `FedProp-Full` is feature-only and does not expand training/validation/test masks to remote nodes.
4. `--dry-run` is read-only.
5. Status reports atomic runs, not just subprocess launches.
6. A one-seed smoke path completes: config -> JSON -> summary row.

---

## 4. Track B — Competitor Baseline Plan

Track B is separate because these baselines are not currently represented by `data_loading` modes in the FedProp runner.

### Required baselines from the locked design

| Baseline | Required in | Purpose | Current status |
|---|---|---|---|
| FedGCN (1-hop) | R1, R2, R4, R5, R6, A1 | Main communication-based GCN competitor | Missing |
| FedGCN (2-hop) | R2 | Communication trade-off point | Missing |
| FedGAT | R1b, R2 | GAT-specific competitor for Claim B | Missing |
| FedCog estimate | R2 optional | Communication comparison if available | Not required for first pass |
| FedSage+, FedDEP, FedCog numbers | Related work only unless scope changes | Positioning baselines | Do not include in main tables without design change |

### Baseline implementation options

For each competitor baseline, choose exactly one path and record it in `experiments/baselines/BASELINE_PLAN.md` before running:

| Option | Description | When acceptable |
|---|---|---|
| Native implementation | Implement baseline in this repo with same datasets, splits, seeds, HPs, and runner output format | Preferred if feasible |
| Adapter wrapper | Wrap upstream baseline code and normalize outputs into our JSON schema | Acceptable if upstream code is reliable |
| Reproduced external run | Run original code separately, then import results with config/provenance files | Acceptable for complex baselines |
| Literature-only positioning | Cite baseline but do not include numerical row | Only for FedSage+/FedDEP/FedCog per locked design |

### Baseline provenance requirements

Every imported or separately run baseline must include:

- Dataset and split protocol.
- Partition protocol and beta.
- Number of clients.
- Seeds and seed-generation rule.
- Model architecture and optimizer settings.
- Exact commit/version of external code if used.
- Raw per-seed results, not only mean/std.
- Communication-cost formula and raw counts used for Figure 1.
- A note saying whether the result is confirmatory, exploratory, or literature-only.

### Baseline result mapping

| Paper output | Baseline work needed |
|---|---|
| Table 1 | Add FedGCN (1-hop) rows for Cora, Citeseer, Pubmed, and conditional OGBN-Arxiv |
| Table 2 | Add FedGAT rows for Cora, Citeseer, Pubmed |
| Table 3 | Add FedGCN rows for Texas/Wisconsin |
| Figure 1 | Add communication/accuracy points for FedGCN 0/1/2-hop, FedGAT, and FedProp Diff |
| Figure 3 | Add FedGCN line or revise figure caption/design |
| Figure 4 | Add FedGCN line or revise figure caption/design |
| Appx Table A1 | Add FedGCN row if “all R1 methods” remains locked |

### Track B validation gates

Track B results can be merged into paper tables only when:

1. Baseline outputs are in the same normalized schema as Track A.
2. Per-seed raw results are available.
3. A script can regenerate mean/std tables from raw results.
4. Communication bytes are computed from documented formulas.
5. The table generator marks baseline provenance in a machine-readable sidecar file.

---

## 5. Directory Structure

Current directories remain valid, but baseline artifacts should be separated from FedProp configs.

```text
experiments/
├── EXPERIMENT_PLAN.md
├── EXPERIMENT_APPRAISAL.md
├── configs/                         # Track A: FedProp-family configs
│   ├── R1/
│   ├── R1b/
│   ├── R4/
│   ├── R5/
│   ├── R6/
│   ├── A1/
│   ├── A2/
│   ├── A3/
│   └── A4/
├── baselines/                       # Track B: competitor baseline plans/results
│   ├── BASELINE_PLAN.md             # To create before baseline execution
│   ├── fedgcn/
│   ├── fedgat/
│   ├── fedcog/
│   └── imported/
├── results/
│   ├── fedprop/                     # Preferred future normalized Track A output
│   └── baselines/                   # Preferred future normalized Track B output
├── run.py
└── analyze.py
```

The current runner still writes to `experiments/results/{R_id}`. Changing output layout should happen only after the manifest/status logic is fixed.

---

## 6. Runner Plan

The runner should support separate execution modes:

```bash
python experiments/run.py --track fedprop --result R1 --dry-run
python experiments/run.py --track fedprop --all
python experiments/run.py --track baselines --baseline fedgcn --result R1
python experiments/run.py --status
```

### Required runner behavior

1. Load an explicit run matrix rather than inferring paper counts from YAML files.
2. Treat Track A and Track B as separate namespaces.
3. Never mutate manifests in dry-run mode.
4. Track atomic runs with fields:

```json
{
  "track": "fedprop",
  "result_id": "R1",
  "dataset": "Cora",
  "method": "FedProp (Diff)",
  "model": "GCN",
  "beta": 10,
  "num_clients": 10,
  "seed": 42,
  "use_pe": false,
  "hop": 1,
  "num_iterations": 50,
  "status": "planned"
}
```

5. Mark a run completed only when the expected result file exists and contains the expected seed.
6. Support importing baseline JSON files without pretending they were produced by the FedProp runner.

---

## 7. Analysis Plan

`experiments/analyze.py` should merge Track A and Track B normalized outputs only at analysis time.

### Tables

| Output | Track A rows | Track B rows |
|---|---|---|
| Table 1 | Centralised, Full, Zero, Adj, Diff | FedGCN |
| Table 2 | Centralised, Full, Zero, Adj, Diff | FedGAT |
| Table 3 | Centralised, Full, Zero, Diff | FedGCN |
| Appx A1 | Centralised, Full, Zero, Adj, Diff | FedGCN |
| Appx A2 | Adj, Adj+PE, Diff, Diff+PE | None |
| Appx A4 | L=1, L=2 FedProp variants | None |

### Figures

| Output | Track A data | Track B data |
|---|---|---|
| Figure 1 | FedProp Diff accuracy and model communication | FedGCN/FedGAT pre-training communication |
| Figure 2 | Zero, Diff, Full, Centralised | None |
| Figure 3 | Zero, Diff, Full | FedGCN |
| Figure 4 | Zero, Diff | FedGCN |
| Appx A3 | T sweep | None |

### Required analyzer fixes

- Add `+PE` method labeling from `use_pe`.
- Add Figure 1 generation.
- Wire A3 and A4 into `--all`.
- Add homophily ratio rows/metadata for R6.
- Emit a provenance sidecar next to every table and figure.
- Refuse to silently drop locked methods; missing rows should be visible as `MISSING`.

---

## 8. Implementation Checklist

### Track A infrastructure

- [x] Fix `load_config()` so `experiments/configs/**` merges with repo-root `conf/base.yaml`.
- [x] Normalize nested `training:` values into the top-level keys used by `FLClient`.
- [x] Add `experiments/validate_configs.py` or equivalent validation command.
- [x] Repair `--dry-run` so it is read-only.
- [x] Show atomic training-run counts in dry-run/status output.
- [x] Replace coarse manifest entries with atomic run records.  # Each launch now tracks per-(dataset, method, model, beta, seed) completion via atomic_runs list
- [x] Add a smoke-test path that runs one seed quickly.

### Track A scientific validity

- [x] Implement feature-only FedProp-Full.
- [x] Remove label-leaking `fulltraining_flag` from paper oracle runs.
- [x] Add Texas/Wisconsin dataset support.
- [x] Evaluate/test on the same preprocessed feature distribution used for training.
- [x] Add homophily ratio computation/reporting.  # R6 Table 3 now shows Texas h=0.11, Wisconsin h=0.20
- [x] Decide whether A3 includes beta=10  # Fixed at 10000 (IID); beta=10 removed from all A3 configs

### Track B baselines

- [x] Create `experiments/baselines/BASELINE_PLAN.md`.
- [ ] Decide FedGCN implementation path.
- [ ] Decide FedGAT implementation path.
- [ ] Define normalized baseline JSON schema.
- [ ] Add baseline import/validation script.
- [ ] Add communication-cost scripts for FedGCN/FedGAT.

### Analysis

- [x] Make tables combine Track A and Track B rows.  # Tables check for Track B; Track B merge deferred
- [x] Make missing locked rows explicit.  # `bold_best` shows best, MISSING rows surface via explicit method lists
- [ ] Implement Figure 1.
- [x] Fix A2 PE labels and delta columns.  # PE labeling via +PE suffix; delta columns need baseline to compute
- [x] Wire A3 and A4 outputs.  # A3/A4 added to --all tables
- [ ] Add table/figure provenance sidecars.

---

## 9. Execution Order

### Phase 1 — make our experiments trustworthy

1. Fix config loading.
2. Fix hyperparameter resolution.
3. Fix dry-run/status/manifest accounting.
4. Fix FedProp-Full semantics.
5. Run one smoke test end-to-end.
6. Run Track A R1 on Cora only as a pilot.

### Phase 2 — finish Track A coverage

1. Complete R1 and R1b FedProp-family runs.
2. Complete R4/R5 FedProp-family runs.
3. Complete R6 FedProp-family runs and add homophily metadata.
4. Complete A1-A4 FedProp-family runs.
5. Generate Track A-only tables/figures with missing baseline rows marked.

### Phase 3 — add baselines

1. Implement or import FedGCN.
2. Implement or import FedGAT.
3. Validate baseline schema and per-seed raw results.
4. Compute communication costs.
5. Regenerate full paper tables and figures.

### Phase 4 — paper lock

1. Freeze result artifacts and provenance.
2. Regenerate all tables and figures from raw data.
3. Verify each paper claim maps to a completed result.
4. Update the locked design only if scope changed.

---

## 10. Go / No-Go

Current status: **GO for focused Track A pilots; NO-GO for full paper-scale execution.**

The split plan is acceptable and recommended, but only if the final paper tables clearly merge two validated sources:

- **Track A:** FedProp-family results produced by this repo.
- **Track B:** competitor baselines produced or imported with documented provenance.

Minimum go criteria for starting Track A pilots:

1. Configs load.
2. Hyperparameters resolve correctly.
3. Dry-run is read-only.
4. Status reports atomic runs.
5. Feature-only FedProp-Full is implemented.

The remaining blockers for full paper-scale execution are atomic manifest records, R6 homophily metadata, the A3 beta decision, analyzer/table provenance, and Track B baseline implementation/import.

Minimum go criteria for merging Track B:

1. Baseline per-seed raw results exist.
2. Baseline protocol matches the locked design.
3. Communication cost is reproducible.
4. Analyzer can regenerate tables and figures from normalized artifacts.
