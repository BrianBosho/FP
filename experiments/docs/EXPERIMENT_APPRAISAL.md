# FedProp Experiment Framework Appraisal

Source design: `FedProp_Experimental_Design_Locked.md`  
Executable surface reviewed: `experiments/EXPERIMENT_PLAN.md`, `experiments/run.py`, `experiments/analyze.py`, `experiments/configs/**`, existing result manifests, and the training/data-loading paths they call.

This appraisal applies the local `autoresearch`, `ml-paper-writing`, and `academic-plotting` skill workflows as a structured review: claim traceability, paper-readiness, experiment validity, result accounting, and figure/table readiness.

## Executive Assessment

The `experiments/` framework is a useful scaffold, but it is not yet safe to use for paper-scale runs. The main risk is not only execution failure; it is producing numbers that appear complete while diverging from the locked experimental design.

Current readiness:

| Area | Status | Assessment |
|---|---:|---|
| Config coverage | Partial | Main result IDs exist, but baseline/method coverage is incomplete. |
| Executability | Blocked | Experiment configs under `experiments/configs` do not currently load through the repo config loader. |
| Paper validity | At risk | Several generated conditions do not match the locked baseline definitions. |
| Result accounting | At risk | Status/dry-run/manifest logic tracks coarse subprocesses, not atomic paper runs. |
| Tables/figures | Partial | Some tables and figures are wired, but Figure 1, A3, A4, FedGCN/FedGAT, and PE labels are incomplete. |

## Critical Blockers

### 1. Configs under `experiments/configs` do not load

`src/fedgnn/utils/config.py` locates `base.yaml` by searching for the substring `conf` in the absolute path. Because `experiments/configs/...` contains `conf` inside `configs`, it resolves the base config as:

```text
/home/bosho/FP/experiments/conf/base.yaml
```

That file does not exist. A direct load check fails with `FileNotFoundError`.

Impact: no experiment config in `experiments/configs/**` is reliably executable until this is fixed.

Required fix: make `load_config()` locate repo-root `conf/base.yaml` by walking upward for `conf/base.yaml`, not by substring matching.

### 2. R6 datasets are not implemented

The locked design requires Texas and Wisconsin for R6. The executable configs include:

```text
experiments/configs/R6/R6_texas.yaml
experiments/configs/R6/R6_wisconsin.yaml
```

But `GraphDataset.SUPPORTED_DATASETS` only includes Planetoid, Facebook, OGB, and Amazon datasets. Texas and Wisconsin will raise `ValueError: Dataset ... not supported`.

Impact: Claim D cannot be tested by the current code.

Required fix: add WebKB/Geom-GCN-style Texas and Wisconsin loading, with the locked random 60/20/20 protocol over 10 seeds, or revise the design.

### 3. Locked competitor baselines are missing

The locked design requires:

| Result | Required competitor baseline | Current executable status |
|---|---|---|
| R1 | FedGCN (1-hop) | Missing |
| R1b | FedGAT | Missing |
| R2 | FedGCN 0/1/2-hop, FedGAT | Missing |
| R4 | FedGCN | Missing |
| R5 | FedGCN | Missing |
| R6 | FedGCN | Missing |

`experiments/run.py` only adds `centralised` and `oracle` variants. The configs only cover `zero_hop`, `adjacency`, and `diffusion`.

Impact: Tables 1 and 2 cannot support the baseline lock, and Claim B specifically loses the FedProp-GAT vs FedGAT comparison.

Required fix: either implement these baselines as executable modes, import verified external baseline results with provenance, or update the locked design and paper claims.

### 4. Locked hyperparameters are not actually applied

The experiment YAMLs store optimizer settings under:

```yaml
training:
  lr: ...
  optimizer: ...
  weight_decay: ...
```

But `FLClient` reads:

```python
optimizer_type = cfg["optimizer"]
lr = cfg["lr"]
weight_decay = cfg["decay"]
```

Those are top-level keys inherited from `conf/base.yaml`, unless explicitly set at the top level.

Impact: many runs would silently use the wrong optimizer and learning rate. The largest risks are GAT, Pubmed, OGBN-Arxiv, Amazon, Texas, and Wisconsin.

Required fix: normalize configs before training or update the training code to honor `training.lr`, `training.optimizer`, and `training.weight_decay`.

### 5. FedProp-Full oracle is currently label-leaking

The locked design defines FedProp-Full as exact remote 1-hop feature access. It should be an oracle for feature availability, not for training labels.

The current runner implements oracle as:

```text
--fulltraining_flag --data_loading full
```

The partitioner warns that `fulltraining_flag=True` includes cross-client label leakage. This means the oracle condition can train/evaluate on masks from expanded remote nodes, not just see their features.

Impact: FedProp-Full numbers would not be an apples-to-apples upper bound for missing-neighbor feature recovery.

Required fix: split the concept into two flags:

| Flag | Meaning |
|---|---|
| `full_remote_features` | Keep remote node features in the k-hop subgraph. |
| `fulltraining_flag` | Use all masks from expanded subgraph. Should not be used for paper baselines. |

## Design Coverage Audit

### Claim A: zero-communication recovery

Locked support: R1, R2, R3.

Current status: partial.

What exists:

- R1 configs cover Cora, Citeseer, Pubmed, and conditional OGBN-Arxiv.
- Zero, Adj, Diff configs exist.
- Centralised and oracle are attempted by runner variants.

What is missing or invalid:

- FedGCN is missing.
- R2 Figure 1 is not implemented.
- Communication cost estimation is present only as a partial helper, not a complete R2 pipeline.
- FedProp-Full oracle currently risks label leakage.
- OGBN-Arxiv run count is 5 seeds, while Gate 1 text asks for stable 10-seed results before inclusion.

Assessment: Claim A should not be reported until FedGCN and communication accounting are fixed.

### Claim B: model-agnosticity

Locked support: R1b GAT table and FedProp-GAT vs FedGAT.

Current status: partial.

What exists:

- R1b configs for Cora, Citeseer, and Pubmed with GAT.
- Zero, Adj, Diff methods are configured.

What is missing or invalid:

- FedGAT is missing.
- GAT optimizer settings are nested and likely not applied.
- Analyzer omits FedGAT from Table 2.

Assessment: Claim B currently demonstrates only that configs exist for a GAT backbone. It does not yet support the locked paper claim against FedGAT.

### Claim C: partition and client-count robustness

Locked support: R4 beta sweep and R5 client scaling.

Current status: partial.

What exists:

- R4 covers beta values `{10000, 100, 10, 1}`.
- R5 covers K values `{1, 5, 10, 20}` and beta `{10000, 10}`.

What is missing or invalid:

- R4 includes Adj but misses FedGCN. The locked method set is Diff, Zero, Full, FedGCN.
- R5 includes Zero and Diff but misses FedGCN.
- The runner adds centralised/oracle variants broadly, creating extra runs that are not part of R5 and may confuse accounting.

Assessment: Claim C can be repaired quickly after baseline coverage and run accounting are fixed.

### Claim D: heterophilic limitation

Locked support: R6 Texas and Wisconsin.

Current status: blocked.

What exists:

- R6 YAML files exist.

What is missing or invalid:

- Texas/Wisconsin data loading is absent.
- FedGCN is missing.
- Analyzer includes Adj in Table 3 even though the locked method set requires Centralised, Full, Zero, Diff, and FedGCN.
- Homophily ratio reporting is not implemented.

Assessment: Claim D is not executable yet.

## Run Accounting Audit

The design states approximately 1,980 committed training runs. The executable framework counts in multiple incompatible ways.

Atomic standard runs encoded directly by YAMLs:

| Result | Atomic standard runs |
|---|---:|
| R1 | 210 |
| R1b | 180 |
| R4 | 120 |
| R5 | 160 |
| R6 | 120 |
| A1 | 120 |
| A2 | 240 |
| A3 | 80 |
| A4 | 80 |
| **Total** | **1,310** |

If the runner's automatic `centralised` and `oracle` variants are applied to every YAML, total scheduled atomic runs become approximately 2,470. That includes many variants that are not part of the locked design, especially for A2/A3/A4.

Runner status currently reports only coarse subprocess launches:

```text
28 configs x 3 variants = 84
```

This is not a paper-relevant run count.

Additional accounting issue: `--dry-run` returns success and then writes `"completed"` manifest entries. Current manifests therefore cannot be trusted as run evidence.

Required fix:

1. Add a true atomic run planner.
2. Make dry-run read-only.
3. Track each atomic run with dataset, method, beta, K, model, seed, PE, T, hop, and variant.
4. Mark completion only when the expected JSON exists and contains the expected number of seed results.

## Table/Figure Readiness

### Main paper

| Paper output | Locked requirement | Current status |
|---|---|---|
| Table 1 | 6 GCN methods incl. FedGCN | Missing FedGCN; oracle invalid until label leakage fixed. |
| Table 2 | 6 GAT methods incl. FedGAT | Missing FedGAT; GAT HPs likely not applied. |
| Table 3 | Heterophilic table + homophily | Dataset support missing; FedGCN missing; homophily missing. |
| Figure 1 | Accuracy vs communication | Not implemented. |
| Figure 2 | Recovery bars | Implemented partially; depends on valid Full/Zero/Diff. |
| Figure 3 | Beta sweep | Implemented partially; method set differs from lock. |
| Figure 4 | Client scaling | Implemented partially; missing FedGCN. |

### Appendix

| Appendix output | Locked requirement | Current status |
|---|---|---|
| A1 | Amazon table with all R1 methods | Missing FedGCN. |
| A2 | Adj, Adj+PE, Diff, Diff+PE with deltas | Config exists, but analyzer does not label `+PE` methods. |
| A3 | T sweep line plot | Configs exist, helper exists, CLI not wired; current configs also sweep beta, doubling locked count. |
| A4 | 1-hop vs 2-hop table | Configs exist, but dedicated table/reporting logic is not implemented in `--all`. |

## Priority Repair Plan

### Phase 0: stop misleading state

- Remove or quarantine current manifest `"completed"` statuses produced by dry-run.
- Make `--dry-run` never call `save_manifest()`.
- Add a status mode that distinguishes planned, launched, file-present, and seed-complete.

### Phase 1: make configs executable

- Fix `load_config()` path resolution.
- Flatten or map nested `training` blocks to top-level keys.
- Add a config validation command that loads every YAML and prints resolved top-level optimizer/lr/decay/model architecture.

### Phase 2: fix scientific validity

- Replace the current oracle mechanism with feature-only FedProp-Full.
- Add Texas/Wisconsin loaders and locked split protocol.
- Decide and implement the FedGCN/FedGAT strategy.

### Phase 3: align result matrix

- Encode the locked design as machine-readable expected matrix, separate from YAML execution convenience.
- Generate planned runs from that matrix.
- Only add centralised/oracle variants where the locked design requires them.
- Reconcile A3: either remove beta=10 from configs or update the locked design and run count.

### Phase 4: complete analysis outputs

- Implement Figure 1 communication-vs-accuracy.
- Add FedGCN/FedGAT rows to tables after baselines exist.
- Fix A2 method labels and delta columns.
- Wire A3 and A4 into `--all`.
- Add caption metadata: dataset, beta, K, seed count.

## Go/No-Go Decision

Current decision: **NO-GO for paper-scale runs.**

Minimum go criteria:

1. All YAML configs load under the same command used by the runner.
2. Resolved hyperparameters match the lock table.
3. R1/R1b/R4/R5/R6 method sets match the locked design or the design is explicitly revised.
4. FedProp-Full no longer leaks labels.
5. R6 datasets load and split correctly.
6. Dry-run/status output reports atomic paper runs and does not mutate state.
7. Analyzer can produce every locked table and figure, even with placeholder/empty rows for missing data.

Once those are satisfied, a smoke test should run one tiny configuration end-to-end and prove:

```text
config -> training JSON -> manifest completion -> table/figure output
```

Only then should the full run matrix be launched.
