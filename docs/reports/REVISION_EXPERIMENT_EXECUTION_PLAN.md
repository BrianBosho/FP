# FedProp TMLR Revision — Reviewed Codebase Execution Plan

Status: reviewed planning artifact. This document does not authorize experiment
runs or manuscript edits. It defines the code, configuration, reproduction, and
analysis work needed before the revised claims can be frozen.

Reviewed against:

- `~/lab/vault/tmlr_fedprop_paper/writing/REVISION_EXPERIMENTAL_TRACKER.md`
- `~/lab/vault/tmlr_fedprop_paper/writing/REVISION_TODO.md`
- `~/lab/vault/tmlr_fedprop_paper/writing/V1_CLAIM_TIGHTENING_PLAN.md`
- `~/lab/vault/tmlr_fedprop_paper/analysis/V1_STATUS_AND_IMPLICATIONS.md`
- `~/lab/vault/tmlr_fedprop_paper/experiments/V1_CLOSURE_ZERO_MEAN_PLAN.md`
- the current section drafts under `writing/manuscript_drafts/`
- the downstream runner, loaders, propagation implementation, configs, result
  registry, and reconstruction-v2 artifacts in this repository.

Repository snapshot reviewed: branch `reorg/experiments-configs-results`, commit
`3cc8772c77321417ed6d0e492ea5bc0ac7a20270` (2026-07-14).

## 1. Executive verdict

The revision trackers correctly identify the scientific problem, but the earlier
codebase plan was not yet safe to execute. The submission-critical work is much
narrower than all 45 tracker items:

1. establish provenance for the legacy tables and stop presenting `zero_hop` as
   same-topology zero imputation;
2. repair the confirmatory runner and freeze one resolved configuration per
   dataset;
3. run the six-method paired V1 closure panel:
   **ZeroHop, ZeroFill, MeanFill, Adj, Diff, Full**;
4. analyze paired effects without test-set operator selection;
5. integrate the already-completed reconstruction-v2 evidence into the paper.

GAT, hop-2, positional encoding, harmonic solves, broad operator sweeps, matched
external implementations, and most heterophily work are strengthening studies.
They must not delay the V1 closure panel.

The present manuscript is not yet supported by its tables. Its “Zero” rows are
legacy `zero_hop` results on owned-only graphs, while the text calls them
zero-filled placeholders on the augmented topology. The current table therefore
measures **pipeline recovery from ZeroHop**, not controlled recovery of missing
features. The new panel must make these effects separately observable.

## 2. Corrections to the previous execution plan

### 2.1 `zero_hop` is the true owned-induced-subgraph baseline

`load_and_split()` calls `partition_data(..., hop=0)`. `create_subgraph()` retains
only edges whose endpoints are both assigned to the client. Therefore Tier-A item
“add a true local induced-subgraph baseline” is not new method code: it is a
terminology/provenance repair. The correct paper name is **ZeroHop** (or
OwnedOnly), not FedProp-Zero.

`data_loading: zero` already constructs the accessible k-hop graph, keeps boundary
edges, and zeroes remote features. That is **ZeroFill**. Add an explicit
`zero_fill` alias and typed metadata, but do not invent a second implementation.

### 2.2 MeanFill is required; other estimator baselines are optional

`client_mean_imputation()` and `known_neighbor_mean_imputation()` exist in the
intrinsic evaluator, but not downstream. Port **ClientMean/MeanFill** into the
downstream data path. MeanFill is required because it answers the central Arxiv
question and is part of the V1 closure specification.

KnownNeighborMean, degree-weighted neighbor means, one-step propagation, and an
exact harmonic solve are optional after closure. They are not required members of
the six-method panel.

The earlier claim that arithmetic KnownNeighborMean and the normalized harmonic
fixed point should coincide at strict L=1 is generally false. With the symmetric
normalized Laplacian, the closed form weights owned neighbors by normalization
degrees (see the current manuscript's one-hop expression). Equality with a plain
arithmetic mean requires additional regular-degree assumptions or an unnormalized
Laplacian. Any equivalence test must state the operator precisely.

### 2.3 The implemented “Diff” is not the Euler step currently described

`diffusion_kernel()` approximates the heat-kernel action `exp(-tL)` (four-term
Taylor on small/sparse graphs). `propagate_features()` then repeatedly applies
that operator and blends it with the current state using `alpha` before boundary
reset. Large/dense client graphs may silently substitute a Chebyshev heat-kernel
action through `resolve_effective_mode()`.

Consequences:

- `diffusion_t` is a heat time, not automatically an Euler step size `h`;
- with `alpha < 1`, the repeated operator is
  `((1-alpha)I + alpha exp(-tL))`, not `I-hL`;
- `tau=hT` is not the exact sweep coordinate for the implemented recurrence;
- Adj and heat-kernel Diff must not be claimed to have the same fixed point
  without a separate proof for the actual boundary-reset operators;
- the manuscript must include the blend parameter and disclose effective
  Taylor/Chebyshev execution.

For V1, preserve and accurately name the implemented operator. Do not replace it
with a new Euler solver unless the team intentionally chooses to define a new
method and rerun all affected results.

### 2.4 A genuine `diffusion_t` sweep is already supported by the main runner

`run_experiments.py` already converts `diffusion_t` to a list and crosses it with
`num_iterations` and `alpha`. No grid-parser patch is needed for that axis.

However, the durable ledger key omits `num_iterations`, `diffusion_t`, `alpha`,
training hyperparameters, aggregation, and effective method. With
`resume_completed: true`, distinct sweep points can be incorrectly treated as the
same completed condition. Fix condition identity before any sweep or confirmatory
run.

### 2.5 Reconstruction-v2 cannot supply every proposed diagnostic without reruns

The stored JSON contains per-client additive sufficient statistics, partition
statistics, and edge hashes. This is sufficient for micro/client-macro summaries,
seed uncertainty, and client quantiles.

It does **not** retain per-remote-node predictions or remote global IDs. Therefore
unique-global-node scoring, cross-client disagreement for duplicated placeholders,
and new boundary-degree bins are not re-derivable from the current JSON alone.
Those extensions require rerunning the intrinsic evaluator with additional
streaming statistics or retained per-node outputs. They are optional.

### 2.6 The old downstream-eval runner must not be used for closure

`src/fedgnn/experiments/run_downstream_eval.py`:

- loads an archived legacy base config instead of the current merged config;
- writes a thin result schema without hashes or resolved configuration;
- sets `fulltraining_flag = (operator == "full")`, which exposes expanded-node
  train/validation/test masks and is explicitly warned about as label leakage by
  `partition_data()`;
- cannot enforce a complete six-method seed bundle.

Build the closure workflow on the current `run_experiments.py`/`main_experiment`
path or a small dedicated runner that calls the same current code. Full must use
true remote **features** but keep loss/evaluation masks restricted to owned nodes;
`fulltraining_flag` must remain false.

### 2.7 The previous run ordering and top-up claim were wrong

A fresh GCN/L1 closure panel does not top up legacy GCN/L2 `n=3` cells. Those
cells should be rerun only if L2 remains a reported confirmatory table.

The recommended scientific order is Cora → OGBN-Arxiv → Pubmed → Citeseer, after
a one-seed smoke test. Arxiv comes early because MeanFill is intrinsically
strongest there and can materially change the paper framing.

## 3. Current reproducibility status

### What works

- Reconstruction-v2 has typed schema-v2 artifacts, persistent partitions,
  partition/edge hashes, sufficient statistics, and summary validation.
- The dedicated `fedgnn` environment runs the current unit suite successfully:
  `70 passed` on 2026-07-14 with
  `/home/bosho/.conda/envs/fedgnn/bin/python -m pytest -q`.
- The current runner records several useful fields, including training time,
  preprocessing timing, per-round history, client-micro/client-macro accuracy,
  and partition statistics.

### What must be fixed or recorded

- Plain `pytest` invokes `/home/bosho/.local/bin/pytest` with Python 3.8 and fails
  collection. All runbooks must use `python -m pytest` from the frozen env.
- The working `fedgnn` environment differs materially from `requirements.txt`
  (for example NumPy 2.4.4 vs 1.26.4, pandas 3.0.2 vs 2.2.2,
  torch-geometric 2.7.0 vs 2.6.1, pytest 9.0.3 vs 8.3.5, and W&B 0.26.0 vs
  0.17.8). Either rebuild exactly from the declared pins or update/freeze the
  environment actually used. Do not call both environments the same release.
- The downstream result schema lacks graph/split/model-initialization hashes and
  explicit topology/feature surfaces.
- Unknown config keys only warn and are silently ignored.
- The training loop tracks best validation values but evaluates the terminal
  model; it does not restore a best-validation checkpoint.
- Patience currently resets when either validation accuracy or validation loss
  improves. The selection metric is therefore ambiguous.
- `label_dirichlet_partition()` is passed labels for all nodes, including
  validation/test nodes. This may be retained as a transductive partition design,
  but must be disclosed and complemented by a label-independent robustness run.
- Legacy tables pool heterogeneous result bundles and unequal seed counts.

## 4. Submission-critical execution phases

### Phase 0 — Freeze the execution environment and repository

Code/doc outputs:

- `docs/reports/REPRODUCIBILITY_MANIFEST.md`
- a machine-readable manifest beside it (JSON or YAML)
- a saved clean-test transcript

Record:

- git commit and dirty-tree status;
- Python, CUDA, GPU, OS, and CPU details;
- exact package versions, including PyTorch/PyG extension build suffixes;
- dataset roots, versions, and checksums where available;
- command used to invoke every runner;
- environment creation instructions.

Acceptance gate:

- the chosen release environment installs reproducibly;
- `python -m pytest -q` passes from a clean shell;
- the manifest says whether it reproduces the legacy environment or defines a
  new confirmatory environment.

### Phase 1 — Audit and freeze legacy evidence

Add a provenance/audit script under `experiments/scripts/parse/`, producing:

- `docs/reports/LEGACY_RUN_CONFIG_AUDIT.md`;
- `experiments/results/current/consolidated/legacy_cell_manifest.csv`;
- a seed-completeness report.

Each paper cell must map to raw `results_*.json` bundles and include:

- dataset, backbone, beta, hop, method, PE;
- **topology surface** and **feature surface**;
- actual repetitions and explicit seeds;
- rounds, local epochs, optimizer, LR, weight decay, aggregation, patience;
- validation/stopping behavior;
- requested/executed propagation iterations when recoverable;
- `diffusion_t`, blend `alpha`, tolerance, initialization;
- requested/effective propagation mode;
- config/training-config hash, source path, and code commit when recoverable.

Do not trust directory names when the raw JSON disagrees.

The existing table pipeline needs a strict confirmatory mode. In particular:

- do not pick the row with the highest mean test accuracy;
- do not fall back silently from one beta to another;
- do not pool bundles with different configs or missing seeds;
- do not label standard deviation over heterogeneous repeats as paired-seed
  uncertainty;
- mechanically generate manuscript tables from an explicit locked manifest.

Legacy decisions after the audit:

- rename every legacy `zero_hop` row to ZeroHop;
- regenerate the GAT Citeseer table at the selected canonical beta (the current
  code-generated GAT table already selects beta=1; reconcile the manuscript);
- report actual `n` for retained legacy tables;
- demote or remove unmatched L2/PE cells rather than top them up automatically;
- investigate the OGBN-Arxiv L2 Full anomaly only if L2 stays in the paper.

Parity check:

- rerun one seeded Cora IID bundle and one seeded Cora non-IID bundle using the
  resolved legacy protocol;
- if legacy runs have `experiment_seed: null`, state that exact seed parity is
  impossible and treat the rerun as a range/smoke check, not replication;
- do not merge the parity rerun into the confirmatory panel.

Acceptance gate:

- every retained legacy number has a source bundle and honest `n`;
- no manuscript table calls ZeroHop zero imputation;
- configuration disagreements are either resolved or explicitly marked
  non-reproducible.

### Phase 2 — Repair the confirmatory downstream protocol

#### 2.1 Method and surface registry

Replace duplicated loose method allow-lists with one registry used by:

- `src/fedgnn/data/loaders.py`;
- `src/fedgnn/fl/run.py`;
- config validation and result serialization.

Required method metadata:

| Paper method | Config name | Topology surface | Remote feature surface |
|---|---|---|---|
| ZeroHop | `zero_hop` | owned-induced | absent |
| ZeroFill | `zero_fill` (alias of current `zero`) | accessible L1 | zero |
| MeanFill | `client_mean` | accessible L1 | owned-client mean |
| FedProp-Adj | `adjacency` | accessible L1 | propagated |
| FedProp-Diff | `diffusion` | accessible L1 | propagated heat-kernel action |
| Full | `full` | accessible L1 | true remote features |

Unknown names must raise an error in confirmatory mode; they must never silently
fall back to zero imputation.

Implement MeanFill without reading remote truth. Add an invariance test that
changes remote truth while holding owned features fixed and proves MeanFill is
unchanged.

#### 2.2 Reproducible seed bundle

Represent one experimental unit as a six-method seed bundle. Store separate:

- partition seed;
- split seed if the dataset split is generated;
- model-initialization seed/hash;
- client training/dropout/minibatch seed;
- PE seed (unused in the primary panel).

All six methods share the assignment, owned masks, data split, optimizer,
training schedule, and model initialization. The five augmented methods share
node ordering, edge hash, owned/remote masks, and evaluation masks. ZeroHop shares
the owned assignment and split but intentionally has a different graph surface.

#### 2.3 Result identity and atomic completeness

Extend the ledger/condition identity to include every result-changing field,
including:

- requested and effective method;
- all seeds;
- dataset/split/partition hashes;
- hop, topology and feature surfaces;
- propagation iterations, `diffusion_t`, blend, tolerance, initialization,
  effective per-client operator;
- architecture and optimizer settings;
- aggregation, rounds, epochs, patience, and selection metric;
- environment/code/config hashes.

Write the six method records to a temporary bundle and publish the bundle only
after all assertions pass. A missing method invalidates the seed for the primary
analysis. Resume logic must operate at `(bundle, method)` granularity without
confusing sweep settings.

#### 2.4 Validation and checkpoint policy

Choose exactly one model-selection policy before the smoke run. Recommended:

- early stopping and checkpoint selection by mean client validation loss;
- save and restore the best server state;
- report best-validation round and terminal round;
- evaluate test data once after selection;
- never reset patience or select an operator using test accuracy.

If terminal-model evaluation is retained for legacy parity, call it terminal
evaluation in the manuscript. Do not claim selected-validation checkpoints.

For propagation in the new panel, use a fixed requested budget unless a
validation-only depth rule is implemented. Record actual executed iterations and
whether early stopping was enabled. A clean fixed-budget `T=50` panel is preferred
for V1 closure; do not mix it with legacy `T=80`/PE/L2 rows.

#### 2.5 Config discipline

Add a strict config mode that:

- rejects unknown fields and invalid method names;
- resolves base + dataset + run overrides into one saved YAML;
- validates scalar/list sweep semantics;
- validates `fulltraining_flag: false` for every primary method;
- validates `use_pe: false`, `hop: 1`, GCN, and ten clients for the primary panel;
- prints and hashes the resolved config before starting.

Expected starting protocol, subject to Phase-1 raw-JSON confirmation:

- Planetoid: GCN, K=10, L1, no PE, three local epochs, FedAvg weighted;
- Cora/Citeseer: SGD, LR 0.5, weight decay 5e-4;
- Pubmed: Adam, LR 0.01, weight decay confirmed from raw runs;
- OGBN-Arxiv: its dataset-specific GCN architecture and Adam recipe;
- beta 10,000 and beta 1 for the consistent primary panel;
- Pubmed beta 10 only as a separately labeled sensitivity condition;
- Adj/Diff requested iterations 50, `diffusion_t=0.1`, blend `alpha=0.5`, zero
  initialization, boundary reset;
- no PE and no V2 estimator/decoder/selector.

No value in this list is final until the resolved configs are written and signed
off. In particular, maximum rounds, patience, selection metric, weight decay, and
large-graph effective Diff must come from the frozen config, not manuscript prose.

Acceptance gate:

- unit tests cover registry aliases, strict config validation, condition identity,
  best-checkpoint restoration, seeds/hashes, MeanFill no-leakage, Full mask safety,
  and complete bundle writes.

### Phase 3 — One-seed closure smoke test

Run one Cora seed, beta 10,000, for all six methods.

Assertions before accepting the smoke artifact:

- ZeroHop contains only owned nodes and owned-owned edges;
- ZeroFill, MeanFill, Adj, Diff, and Full share node ordering and edge hash;
- ZeroFill remote features are exactly zero;
- MeanFill equals the mean of owned features and is remote-truth invariant;
- Full exposes remote features but never remote labels/loss masks;
- owned features are identical across augmented methods;
- model-initialization hash is identical across methods;
- train/validation/test masks are identical on owned nodes;
- effective Diff method is recorded for every client;
- all six records and the resolved config are present;
- no test metric participates in stopping or method selection.

Then run the same smoke seed a second time in a fresh directory and require
deterministic hashes and numerically reproducible results within a declared
tolerance.

### Phase 4 — Primary V1 closure panel

Run matrix:

| Dataset | Betas | Seeds | Methods | GNN runs |
|---|---:|---:|---:|---:|
| Cora | 10,000 and 1 | 10 | 6 | 120 |
| OGBN-Arxiv | 10,000 and 1 | 5 initially | 6 | 60 |
| Pubmed | 10,000 and 1 | 10 | 6 | 120 |
| Citeseer | 10,000 and 1 | 10 | 6 | 120 |
| **Total** | | | | **420** |

Extend Arxiv to ten seeds if paired uncertainty is unstable or conclusions change
across the first five. Run Pubmed beta 10 only after its beta-1 primary panel.

Historical bundle durations suggest approximately 20–30 hours of sequential
single-GPU wall time for this 420-run panel, with substantial machine-dependent
variance. Re-estimate after the smoke run and record the estimate in the manifest.

Do not start GAT or L2 repeats during this phase. If a dataset fails a bundle
assertion, stop that dataset, repair the cause, invalidate affected bundles, and
restart from the last valid bundle.

### Phase 5 — Paired analysis and table generation

Primary estimands, computed per seed:

- Adj − MeanFill;
- Diff − MeanFill;
- Adj − ZeroFill;
- Diff − ZeroFill;
- MeanFill − ZeroFill;
- ZeroFill − ZeroHop;
- Full − ZeroFill.

Report for every contrast:

- paired seed count;
- per-seed values;
- mean paired difference;
- standard deviation of paired differences;
- 95% paired confidence interval;
- a paired t-test as the primary simple test and Wilcoxon signed-rank as a
  sensitivity analysis where sample size permits;
- effect size and the declared multiple-comparison policy.

Accuracy reporting:

- global owned-test-node micro accuracy is primary;
- client-macro, p10, worst-quartile, and worst-client values are diagnostics;
- raw absolute accuracy accompanies every recovery ratio;
- same-topology task recovery uses ZeroFill and Full and is not clipped in source
  tables;
- when Full ≤ ZeroFill, report absolute differences and do not interpret a
  positive recovery percentage;
- Adj and Diff remain separate pre-specified methods. A combined “Best FedProp”
  row is allowed only with a validation-only selection rule fixed before tests.

Generate all tables/figures from the locked bundle manifest. Add validation tests
that reject beta fallback, seed incompleteness, mixed config hashes, graph-hash
mismatch, duplicate seeds, and test-selected operators.

Required outputs:

- primary paired accuracy table;
- paired-effect table;
- per-seed plot;
- ZeroHop → ZeroFill → MeanFill → FedProp → Full decomposition figure;
- method-provenance table;
- a signed V1 decision memo answering whether propagation beats ZeroFill and
  MeanFill for each dataset.

## 5. Reconstruction evidence and manuscript integration

### 5.1 Do not paste `RECONSTRUCTION_ANALYSIS_SECTION_DRAFT.md` as written

That draft is based on the older `propagator_eval` phase artifacts. It reports
mostly three-seed MSE/operator sweeps and omits the strongest required baseline,
ClientMean. It is superseded for the paper's main mechanism claims by:

- `experiments/results/reconstruction_v2/summary/main_table.md`;
- `experiments/results/reconstruction_v2/summary/reconstruction_seed_summary.csv`;
- `experiments/results/reconstruction_v2/summary/reconstruction_long.csv`;
- `docs/reports/RECONSTRUCTION_COMPREHENSIVE_REPORT.md`.

The reconstruction-v2 study has ten partition seeds for Cora/Citeseer/Pubmed and
five for OGBN-Arxiv, with ZeroFill, ClientMean, KnownNeighborMean, Adj, Diff, and
Full identities on canonical graphs.

### 5.2 Core reconstruction evidence is complete

No new intrinsic propagation runs are needed to support the following scoped
claims:

- Cora and Citeseer recover active feature support but suffer off-support leakage;
- their final global feature recovery can be weak or negative even when support AP
  is substantially above ZeroFill prevalence;
- Cora and Citeseer have earlier positive reconstruction windows;
- Pubmed and OGBN-Arxiv have positive final literal and aggregate recovery;
- ClientMean is stronger than propagation on OGBN-Arxiv under squared-error and
  aggregate reconstruction and must be reported.

Main-text presentation should use a compact table with Active Recovery,
false-positive leakage, Support AP where applicable, and Aggregate Recovery.
Put NRMSE, cosine, all checkpoints, structural statistics, and full seed tables in
the appendix.

### 5.3 Required manuscript edits after the table is generated

- Add a main-results subsection such as “What does local propagation
  reconstruct?” before broad mechanism/sensitivity claims.
- Add the full metric definitions, aggregation convention, seed definition, and
  trajectories to the appendix.
- Replace the Limitations paragraph that calls intrinsic reconstruction future
  work; the study is complete.
- Remove “intrinsic reconstruction diagnostics” from Conclusion future work.
- Add intrinsic feature/message analysis to the Introduction contribution list.
- Keep the causal boundary explicit: intrinsic reconstruction does not yet prove
  that reconstructed values caused downstream gain. The same-topology closure
  panel supplies the necessary task control.
- Do not claim that Cora/Citeseer final NRMSE is positive, that convergence implies
  fidelity, or that propagation universally beats simple imputation.
- Join intrinsic and downstream results only after the beta, seed, operator, and
  graph-surface keys match. The new primary Pubmed beta-1 panel removes the current
  beta-10/beta-1 mismatch; beta 10 remains sensitivity-only.

### 5.4 Cheap additions versus true reruns

Re-derivable from existing sufficient statistics:

- client-macro summaries and client quantiles;
- uncertainty across partition seeds;
- structural context already stored in the partition block.

Require intrinsic evaluator reruns or schema changes:

- unique-global-node scoring across duplicated placeholders;
- cross-client reconstruction disagreement for the same remote node;
- new boundary-degree-stratified error bins;
- trained hidden-state/logit/prediction interventions.

Treat the latter as optional strengthening work after the closure panel.

## 6. Post-closure strengthening work

Only begin these items after the V1 decision memo is complete.

### Priority S1

- one label-independent random or METIS partition robustness panel;
- validation-only propagation-depth/time selection, using the actual heat-kernel
  recurrence rather than calling `diffusion_t` an Euler `h`;
- communication ledger separating FedAvg model traffic, one-time topology setup,
  and repeated graph-data traffic;
- client-macro/lower-tail downstream reporting;
- preprocessing/training time and peak-memory table from existing telemetry;
- a reproducibility appendix generated from the frozen manifests.

### Priority S2

- frozen-model message, hidden-state, logit, and prediction interventions;
- sparse thresholding/decoder experiments motivated by Cora/Citeseer leakage;
- random and METIS/community partitions across all primary datasets;
- direct reconstruction bins/disagreement with an extended intrinsic schema;
- GAT same-topology closure panel;
- exactly matched L2 accessibility panel.

### Defer or cut unless specifically needed for a reviewer claim

- harmonic exact solver;
- broad estimator zoo;
- PE reruns (otherwise keep PE exploratory or remove it);
- multi-seed centralized references;
- MLP/features-only and boundary-reset ablations;
- client-count scaling repair;
- heterophily expansion and Minesweeper ROC-AUC;
- matched reimplementations of external FGL systems;
- ExactBoundaryMessage oracle.

These may improve the paper, but none substitutes for the ZeroFill/MeanFill
closure result.

## 7. Manuscript claim gates tied to code outputs

| Claim | Required artifact | Status before this plan |
|---|---|---|
| FedProp pipeline improves over owned-only training | legacy table relabeled ZeroHop with honest provenance | evidence exists; wording wrong |
| Propagation adds value on the same topology | paired Adj/Diff − ZeroFill | missing |
| Graph propagation adds value beyond a simple prior | paired Adj/Diff − MeanFill | missing |
| Local propagation reconstructs withheld signal | reconstruction-v2 feature/support/message table | complete; not integrated |
| Results are reproducible | frozen env, resolved configs, hashes, clean tests | partial |
| Diff is theoretically described correctly | code-faithful heat-kernel recurrence and effective-mode disclosure | missing |
| “No additional graph-data exchange during training” | explicit boundary-topology/setup assumption and comm ledger | partially supported |
| Backbone transfer | corrected GAT beta/provenance or a new same-topology GAT panel | legacy exploratory only |

## 8. Definition of done for the codebase

- [ ] Release environment and repository commit are frozen.
- [ ] Clean tests pass using the documented command.
- [ ] Every retained legacy cell maps to raw bundles and actual seed counts.
- [ ] ZeroHop, ZeroFill, MeanFill, Adj, Diff, and Full are typed and distinct.
- [ ] Full never enables expanded-node labels or loss masks.
- [ ] MeanFill cannot read remote truth.
- [ ] Condition identity contains every result-changing config field.
- [ ] Best/terminal model-selection behavior is explicit and tested.
- [ ] One deterministic six-method smoke bundle passes all hash assertions.
- [ ] The 420-run primary panel is complete or failures are explicitly recorded.
- [ ] Primary analysis uses paired complete seeds and no test-set selection.
- [ ] Tables are regenerated mechanically from one locked manifest.
- [ ] Reconstruction-v2 results, including the ClientMean result, are integrated.
- [ ] Manuscript method/theory describes the implemented blend and Diff operator.
- [ ] The V1 decision memo freezes outcome-specific claims before any V2 work.
