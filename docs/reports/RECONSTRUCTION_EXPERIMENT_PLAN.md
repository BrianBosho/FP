# Reconstruction Experiment Plan

Status: implementation-ready specification for the intrinsic reconstruction
study. Downstream task-utility analysis remains optional and out of the primary
implementation scope.

This plan replaces the legacy intrinsic evaluation with a reproducible test of
two reconstruction questions:

1. How accurately does FedProp reconstruct the feature vectors of remote
   placeholder nodes?
2. How accurately does it reconstruct the cross-boundary message consumed by a
   local GNN?

The first measures literal remote-feature reconstruction. The second measures
whether imperfect nodewise estimates nevertheless reconstruct the normalized
cross-boundary aggregate. Both are intrinsic reconstruction questions and can
be evaluated without GNN training.

The empirical hierarchy for this study is:

1. Feature Recovery and NRMSE measure literal reconstruction fidelity.
2. Cross-boundary aggregate recovery measures reconstruction of the information
   that local message passing would consume.
3. Cosine similarity and sparse-support metrics diagnose the form of recovered
   signal and the causes of reconstruction failure.
4. Structural exposure statistics explain how partition topology changes the
   difficulty of reconstruction.

Downstream accuracy, communication cost, backbone transfer, and correlations
between reconstruction and classification are secondary analyses. They are not
required to establish the reconstruction ability of feature propagation.

## 1. Evaluation Unit and Notation

Let the global graph be `G = (V, E)` with feature matrix `X`. Client `k` owns
nodes `V_k`. For the primary one-hop experiment, define its remote placeholders
as

\[
U_k = \{u \notin V_k : (v,u) \in E \text{ for some } v \in V_k\}.
\]

The local computation graph is `S_k = V_k union U_k`. The estimator sees the
features `X_{V_k}` and the permitted topology of `S_k`, but not `X_{U_k}`. It
produces `Xhat_{U_k}`. The true `X_{U_k}` is held by the evaluator and must not
be read by the propagation method.

The primary statistical unit is a `(client, remote-node)` occurrence. A global
node may be remote for several clients because each occurrence represents a
different local computation problem. We will report the amount of such reuse
and will not treat occurrences as independent experimental seeds.

## 2. Primary Feature Metrics

### 2.1 Feature NRMSE

For one client,

\[
\operatorname{NRMSE}_k =
\frac{\lVert \widehat X_{U_k} - X_{U_k}\rVert_F}
     {\lVert X_{U_k}\rVert_F}.
\]

The primary result is the micro-aggregated score over all client workloads in
one partition seed:

\[
\operatorname{NRMSE}_{\mathrm{micro}} =
\sqrt{
\frac{\sum_k \lVert \widehat X_{U_k} - X_{U_k}\rVert_F^2}
     {\sum_k \lVert X_{U_k}\rVert_F^2}
}.
\]

This is scale-normalized across datasets. Zero imputation always has NRMSE 1,
and an oracle reconstruction has NRMSE 0. We will not average client NRMSEs to
obtain the primary score because clients can have different target energies and
numbers of remote nodes.

### 2.2 Feature Recovery

Define recovery relative to zero imputation as

\[
\operatorname{FeatureRecovery} =
100\left(
1 -
\frac{\sum_k \lVert \widehat X_{U_k} - X_{U_k}\rVert_F^2}
     {\sum_k \lVert X_{U_k}\rVert_F^2}
\right).
\]

Equivalently,

\[
\operatorname{FeatureRecovery} =
100(1 - \operatorname{NRMSE}_{\mathrm{micro}}^2).
\]

The fraction must have propagation error in the numerator and zero-imputation
error in the denominator. The interpretation is:

- `100%`: exact reconstruction.
- `0%`: equal squared error to zero imputation.
- Negative: worse than zero imputation.

NRMSE and Feature Recovery contain the same information. The recommended main
table reports Feature Recovery for readability; NRMSE is reported in the
appendix and retained as the canonical error definition.

### 2.3 Nodewise Cosine Similarity

Let `Q` contain the `(k,u)` remote-node occurrences whose true feature vector
has nonzero norm. For one seed,

\[
\operatorname{Cosine} =
\frac{1}{|Q|}
\sum_{(k,u) \in Q}
\frac{\widehat x_u^\top x_u}
     {\lVert \widehat x_u\rVert_2\lVert x_u\rVert_2}.
\]

If the true vector is nonzero and the prediction is zero, its cosine is defined
as zero. True zero vectors are excluded and counted explicitly. This metric is
important for sparse bag-of-words data because it measures directional signal
without allowing the many zero coordinates to dominate.

## 3. Primary Neighbor-Aggregate Metrics

Let `P_k` be the exact normalized message operator used by the local GNN on
`S_k`. For the GCN analysis, this is the symmetrically normalized adjacency
built from the same canonical client subgraph used by both Full and FedProp.
Let `B_k` be the owned nodes with at least one remote neighbor, and extract the
cross-boundary block `P_k[B_k, U_k]`.

The oracle and reconstructed remote messages are

\[
M_k = P_k[B_k,U_k]X_{U_k}, \qquad
\widehat M_k = P_k[B_k,U_k]\widehat X_{U_k}.
\]

### 3.1 Cross-Boundary Aggregate NRMSE

\[
\operatorname{AggNRMSE} =
\sqrt{
\frac{\sum_k \lVert \widehat M_k-M_k\rVert_F^2}
     {\sum_k \lVert M_k\rVert_F^2}
}.
\]

Report the equivalent aggregate recovery:

\[
\operatorname{AggRecovery} = 100(1-\operatorname{AggNRMSE}^2).
\]

This is the primary mechanistic reconstruction metric because it measures the
cross-boundary message that Full would have supplied to the local GNN.

### 3.2 Remote-Message Share

Aggregate error needs structural context. A poorly reconstructed remote message
may have little downstream effect when the remote component is small. Define
the owned-node contribution

\[
L_k = P_k[B_k,V_k]X_{V_k}
\]

and report the bounded remote-message share

\[
\rho_{\mathrm{remote}} =
\frac{\sum_k \lVert M_k\rVert_F}
     {\sum_k \left(\lVert L_k\rVert_F + \lVert M_k\rVert_F\right)}.
\]

This is an exposure statistic, not a reconstruction-quality metric. Interpret
it jointly with AggRecovery: a large remote share makes aggregate reconstruction
more consequential, while a small share can explain limited downstream impact.
This definition avoids normalizing by `L_k + M_k`, whose norm can become
artificially small through cancellation on signed features such as OGBN-Arxiv.

The normalization and edge convention must be identical for Full, Zero, and
all reconstruction methods. The implementation must use sparse operations and
must not materialize a dense adjacency matrix.

The primary aggregate metric uses the fixed GCN-normalized operator because it
is available before model training and has the same meaning for every feature
reconstruction method. It measures the normalized cross-boundary input
aggregate before the learned transformation `W`, not the complete GCN
pre-activation. A GAT-specific message metric would require learned,
feature-dependent attention weights and should be treated as a separate
downstream analysis rather than mixed into this intrinsic table.

## 4. Sparse-Feature Diagnostics

We will not alter, densify, or normalize Cora and Citeseer only for evaluation.
The main metrics operate on the exact features consumed by the model. Instead,
we add diagnostics that expose sparse-support behavior.

For Cora and Citeseer, report node-macro average precision (AP) for predicting
whether each feature coordinate is active. Use the continuous reconstructed
value as the ranking score. Exclude true zero-support rows from AP, report their
count, and assign zero cosine when only the prediction has zero norm. Use the
term `average precision` rather than ambiguous `AUPRC`, because software
packages can use different curve interpolation conventions.

For Cora, Citeseer, and Pubmed, report on-support error and off-support
false-positive energy, each normalized by total target energy:

\[
E_{\mathrm{on}} =
\frac{\lVert (\widehat X-X)\odot \mathbf{1}[X\neq0]\rVert_F^2}
     {\lVert X\rVert_F^2},
\qquad
E_{\mathrm{off}} =
\frac{\lVert \widehat X\odot \mathbf{1}[X=0]\rVert_F^2}
     {\lVert X\rVert_F^2}.
\]

These satisfy `NRMSE^2 = E_on + E_off` and reveal whether failure comes from
missing active dimensions or spreading small values over inactive coordinates.

Node-macro AP and support decomposition are appendix diagnostics, not
replacements for the common NRMSE, cosine, and aggregate-message metrics. A
micro-AP score and oracle-cardinality top-k support recovery may be retained as
secondary diagnostics, but they should not enter the main table. Do not define
support AP for dense OGBN-Arxiv features.

## 5. Dataset Suite and Feature Handling

Use the four citation datasets already available in the repository:

| Dataset | Nodes | Feature dim. | Feature structure | Nonzero fraction |
|---|---:|---:|---|---:|
| Cora | 2,708 | 1,433 | binary bag-of-words | 1.268% |
| Citeseer | 3,327 | 3,703 | binary bag-of-words | 0.854% |
| Pubmed | 19,717 | 500 | sparse continuous | 10.022% |
| OGBN-Arxiv | 169,343 | 128 | dense signed continuous | approximately 100% |

Rules:

- Evaluate the exact feature representation supplied to the GNN.
- Do not compare raw MSE across datasets; use NRMSE and recovery.
- Record feature range, nonzero fraction, row-norm distribution, and zero
  baseline energy in every run manifest.
- Canonicalize edges consistently: undirected when required by the experiment,
  coalesced, with the same self-loop policy for all methods.

## 6. Partition Protocol

### 6.1 Primary client count

Use `K=10` clients for all primary tables to match the federated experiments.
Do not include `K=1` in a reconstruction sweep because it has no remote
placeholders and the target metrics are undefined.

### 6.2 IID and non-IID conditions

Use label-Dirichlet concentration `beta_part` and never describe it as diffusion
time or Dirichlet energy.

Primary paper conditions:

- `beta_part=10000`: legacy approximately IID condition.
- `beta_part=1`: moderate label non-IID condition used by the current paper.

These match the paper's established partition semantics and make the intrinsic
results comparable with existing experiments. Exact pairing with downstream
training runs is useful metadata but is not a prerequisite for the reconstruction
study.

Optional appendix heterogeneity conditions:

- `beta_part=10`: mild heterogeneity.
- `beta_part=0.1`: strong heterogeneity stress test.

Also run a balanced uniform random partition for three sanity seeds. This is the
literal IID reference and checks whether `beta_part=10000` is an adequate proxy,
but it is not part of the main reconstruction table.

Generate and save each partition once. All methods must load the same assignment
file for a given `(dataset, K, beta_part, seed)`. Store a partition hash and
report actual client sizes, label entropy, and divergence from the global label
distribution. This verifies the realized rather than nominal heterogeneity.

### 6.3 Client-count sensitivity

Keep `K=10` primary. A `K in {5, 10, 20}` sensitivity on Cora and OGBN-Arxiv is
useful but deferred from the core revision. Run it only as a compact appendix
study after the primary intrinsic reconstruction analysis is complete.

### 6.4 Hop depth

Use one-hop remote placeholders for the primary reconstruction claim. It maps
directly to the cross-boundary first-layer message. Treat two-hop expansion as a
separate, compact appendix ablation only where matching two-hop accuracy results
already exist. Do not launch a complete two-hop reconstruction matrix or mix
one-hop and two-hop results in the primary table.

### 6.5 Structural exposure statistics

Dirichlet concentration alone does not determine reconstruction difficulty. For
every saved partition, report:

\[
\operatorname{BoundaryNodeRate} =
\frac{\sum_k |B_k|}{\sum_k |V_k|},
\]

\[
\operatorname{CrossClientEdgeRate} =
\frac{|\{(u,v)\in E : c(u)\neq c(v)\}|}{|E|},
\]

and

\[
\operatorname{RemoteOccurrencesPerOwnedNode} =
\frac{\sum_k |U_k|}{\sum_k |V_k|}.
\]

Report these together with `rho_remote`, client sizes, and realized label
heterogeneity. These quantities explain why partitions with the same nominal
`beta_part` can create different reconstruction burdens.

Count each canonical undirected edge once when computing the cross-client edge
rate, even if the stored message-passing edge index contains both directions.

## 7. Methods and Baselines

Compute these baselines inside the evaluator for every saved partition:

- `Zero`: all remote features are zero.
- `KnownNeighborMean`: one-step average over available owned neighbors.
- `ClientMean`: every remote node receives the mean owned feature vector;
  appendix unless space permits.
- `Full`: true remote features; use only as a sanity oracle and target
  definition because its intrinsic scores are trivially perfect.

Primary propagation methods:

- FedProp-Diffusion, the paper method.
- Normalized adjacency, the simple propagation ablation.

Optional appendix method:

- APPNP, only if it supports a specific finding rather than a broad operator
  ranking.

Defer Chebyshev, asymmetric random walk, and the full exact heat-kernel operator
comparison from this revision. If retained as implementation validation,
Chebyshev must use the same diffusion time and repeated-clamping procedure as
the reference it approximates. Any exact heat-kernel check must likewise use
matched time, iteration count, clamping, and partition.

Define `KnownNeighborMean` explicitly as the unnormalized arithmetic mean over
owned neighbors. This distinguishes it from repeated normalized-adjacency
propagation with boundary resetting.

## 8. Propagation Budget and Hyperparameters

Use a fixed primary budget of `T=50` propagation iterations, consistent with the
locked FedProp design. Record metrics at iterations `0, 1, 5, 10, 25, 50` from a
single run. Fixed iteration checkpoints avoid conflating reconstruction quality
with a dataset-size-dependent stopping rule.

Recommended locked notation and parameters:

- `T=50`: number of repeated propagation and clamping iterations.
- `tau=0.1`: heat-kernel time for each diffusion-operator application in the
  current implementation. Do not call this an Euler step size.
- `lambda=0.5`: blend between the newly propagated and previous features, if
  retained by the implementation.
- `alpha_appnp=0.1`: APPNP teleport probability in an optional appendix run.
- `R=5`: polynomial order in an optional Chebyshev validation. Do not use `K`
  for polynomial order because `K` denotes the number of clients.

If an explicit Euler implementation is evaluated later, use `eta` for its
per-iteration step size and distinguish it from heat-kernel time `tau`. Under a
simple unconstrained Euler process the nominal total time is approximately
`T*eta`; repeated boundary clamping and blending mean that identity must not be
assumed for the current implementation.

Hyperparameters must be frozen before final evaluation. If tuning is needed,
use separate development partitions and do not choose parameters from the final
held-out reconstruction targets.

Record a relative convergence diagnostic,

\[
\frac{\lVert X^{(t)}-X^{(t-1)}\rVert_F}
     {\max(\lVert X^{(t-1)}\rVert_F,\epsilon)},
\]

but do not use it to stop the primary fixed-budget runs.

## 9. Seeds, Aggregation, and Uncertainty

Recommended final seed counts:

- Cora, Citeseer, Pubmed: 10 partition seeds.
- OGBN-Arxiv: 5 partition seeds for the core matrix; extend to 10 if compute
  permits or if conclusions change across the first five.
- Pilot and appendix operator studies: 3 to 5 seeds as specified below.

Keep the roles of repeated observations explicit:

- Aggregation unit: a `(client, remote-node)` occurrence.
- Reconstruction replicate: a partition seed, because reconstruction is
  deterministic conditional on partition and hyperparameters.
- Optional downstream replicate: a partition assignment plus a model-training
  seed, used only in the secondary task-utility analysis.

For each seed, compute one micro score from summed sufficient statistics. Report
the mean and standard deviation of seed-level scores. All method comparisons are
paired by partition seed. Do not use client or node occurrences as independent
replicates for significance tests.

Also report client-macro median and interquartile range in the appendix to show
whether global quality hides badly served clients.

## 10. Secondary Reconstruction-to-Accuracy Analysis

This section is optional and should be performed only after the intrinsic
reconstruction study is complete. It is not part of the primary run gate.

Reconstruction metrics become materially stronger when they explain downstream
behavior. For each condition with a matching classification result, use the
exact same dataset, client assignment, accessible graph, partition seed, method,
and propagation hyperparameters.

Define downstream accuracy-gap recovery as

\[
\operatorname{AccuracyRecovery} =
100\frac{\operatorname{Acc}_{\mathrm{method}}-
          \operatorname{Acc}_{\mathrm{Zero}}}
         {\operatorname{Acc}_{\mathrm{Full}}-
          \operatorname{Acc}_{\mathrm{Zero}}}.
\]

This metric is defined only when Full is better than Zero. Conditions where the
denominator is zero or negative must be reported separately rather than forced
onto the recovery scale. Do not clip negative values or values above `100%`.

When several model-training seeds share one partition, average their downstream
accuracies within that partition before pairing the result with the single
deterministic reconstruction score. When one joint seed controls both partition
and training, record that fact explicitly in the manifest.

Produce paired scatter plots for:

- Feature Recovery versus Accuracy Recovery.
- AggRecovery versus Accuracy Recovery.

Report Spearman rank correlations as descriptive evidence, with conservative
interpretation because there are only four independent graph datasets and
multiple correlated conditions within each graph. The central mechanistic test
is whether aggregate-message recovery tracks downstream recovery more closely
than literal feature recovery.

## 11. Staged Run Matrix

### Stage A: correctness pilot

Run FedProp-Diffusion plus the cheap evaluator baselines on:

- 4 datasets.
- `beta_part in {10000, 1}`.
- `K=10`, one hop.
- Seeds `0, 1, 2`.

This is 24 propagation runs. Do not launch the larger matrix until every sanity
gate in Section 13 passes.

### Stage B: primary reconstruction matrix

Run Diffusion and Adjacency on saved, shared partition assignments:

- Planetoid: 3 datasets x 2 partition levels x 10 seeds x 2 methods = 120 runs.
- OGBN-Arxiv: 1 dataset x 2 partition levels x 5 seeds x 2 methods = 20 runs.

Zero, ClientMean, KnownNeighborMean, and Full are computed in the same evaluator
and do not require separate propagation jobs.

### Stage C: intrinsic reconstruction analysis

Generate the feature-recovery, cosine, aggregate-recovery, sparse-support,
structural-exposure, and client-macro summaries directly from the saved
sufficient statistics. Compare literal feature recovery with aggregate-message
recovery across datasets, methods, partitions, and iteration checkpoints. This
stage adds no propagation runs.

### Stage D: focused appendix validation

- Balanced-uniform IID sanity check on the four datasets with three seeds.
- Node-macro AP and support-error decomposition for sparse datasets.
- Iteration checkpoints, relative residuals, synchronized runtime, and peak
  memory, with OGBN-Arxiv required for the scalability evidence.
- A compact one-hop versus two-hop comparison only where matching downstream
  results already exist.
- On Cora or Citeseer, compare the iterative solution with the corresponding
  harmonic/Dirichlet fixed point obtained from a direct linear solve. This tests
  solver-theory agreement, not reconstruction against true remote features.

Deferred unless needed for a specific claim or reviewer request:

- APPNP as an additional operator family.
- Chebyshev and exact heat-kernel approximation benchmarking.
- Asymmetric random walk.
- `beta_part in {10, 0.1}` heterogeneity curves.
- `K in {5, 20}` client-count sensitivity.
- A complete two-hop reconstruction matrix.

After the intrinsic study is complete, optionally join reconstruction and
downstream results by partition hash for the secondary analysis in Section 10.

## 12. Result Schema and Reproducibility

Each result must save:

- Dataset, method, seed, `K`, hop depth, and partition parameters.
- Full resolved configuration and operator hyperparameters.
- Git commit, dirty-worktree flag, timestamp, device, and software versions.
- Dataset fingerprint and partition assignment hash.
- Feature, label-heterogeneity, and structural-exposure statistics, including
  boundary-node rate, cross-client edge rate, remote occurrences per owned
  node, and remote-message share.
- Per-client counts and sufficient statistics, including feature squared error,
  target energy, cosine sum/count, aggregate squared error/energy, and sparse
  support components.
- Separate setup, propagation, and evaluation times, plus peak CPU/GPU memory.
  CUDA timings must be synchronized.
- Optionally, the downstream result identifier and training seed when a run is
  later used in the secondary reconstruction-to-accuracy analysis.

Store sums rather than only pre-averaged metrics so micro and macro summaries can
be recomputed without rerunning propagation. Predictions need not be saved for
OGBN-Arxiv.

All paper tables and figures must be generated from result files by one analysis
script. No numerical result should be manually embedded in a notebook or figure
script.

## 13. Sanity Gates

The implementation must pass these checks before Stage B:

1. Full gives NRMSE 0, Feature Recovery 100%, cosine 1, AggNRMSE 0, and
   AggRecovery 100% to numerical tolerance.
2. Zero gives NRMSE 1, Feature Recovery 0%, cosine 0, AggNRMSE 1, and
   AggRecovery 0% when denominators are nonzero.
3. `FeatureRecovery = 100(1-NRMSE^2)` and the corresponding aggregate identity
   hold from saved sufficient statistics.
4. Every method uses the same dataset fingerprint and partition hash.
5. The estimator cannot access `X_{U_k}`; only the evaluator receives it.
6. Sparse and dense implementations of aggregate error agree on a toy graph.
7. CPU and GPU metrics agree within a declared tolerance on one Cora run.
8. Boundary counts, duplicate occurrence counts, client sizes, and realized
   label heterogeneity are recorded and plausible.
9. A matched exact heat-kernel test agrees with its approximation on a small
   graph before either is described as an approximation experiment.
10. The summary script exactly regenerates metrics from per-client sufficient
    statistics and includes the number of seeds in every table.
11. Total feature and aggregate target energies are nonzero before relative
    metrics are computed; undefined cases are counted rather than silently
    stabilized into plausible values.
12. If the optional reconstruction-to-accuracy analysis is performed, every
    point has matching dataset, partition hash, accessibility graph, method,
    and propagation parameters.
13. The direct harmonic/Dirichlet fixed-point check is labeled as numerical
    solver validation rather than true-feature reconstruction.

## 14. Recommended Paper Presentation

The reconstruction study should first be written as a self-contained intrinsic
evaluation. Its central question is whether feature propagation reconstructs
hidden remote features and cross-boundary aggregates better than simple local
imputation baselines.

Main reconstruction table:

- Rows: Zero, KnownNeighborMean, FedProp-Adj, and FedProp-Diffusion.
- Columns: Feature Recovery, cosine, and AggRecovery.
- Two panels: approximately IID (`beta_part=10000`) and non-IID
  (`beta_part=1`).
- Full defines the oracle target but is omitted because its intrinsic values are
  trivially `100%`, `1`, and `100%`.
- ClientMean appears in the appendix unless it materially changes the finding.

Main figure:

- Feature Recovery versus AggRecovery across datasets, methods, and partitions.
- A second panel may show reconstruction trajectories over iterations.
- Error bars and reported uncertainty are across partition seeds, not client
  occurrences.

Main context table or compact companion columns:

- Cross-client edge rate.
- Boundary-node rate.
- Remote-message share.

Appendix:

- NRMSE, client-macro distributions, node-macro AP, and sparse error
  decomposition.
- Balanced-IID sanity check, convergence checkpoints, fixed-point agreement,
  runtime, and peak memory.
- Any compact two-hop or optional APPNP result that supports a specific claim.

The focused claim is:

> Feature propagation recovers measurable information about hidden remote
> features and their normalized cross-boundary aggregates, although literal
> reconstruction remains challenging for sparse bag-of-words features.

Feature Recovery measures literal fidelity. AggRecovery determines whether
nodewise errors cancel or compound in the cross-boundary aggregate. Cosine and
sparse-support diagnostics explain the form of the recovered signal. Downstream
accuracy may later test whether these intrinsic quantities predict task utility,
but that is secondary to the present study.

## 15. Implementation Work Breakdown

The implementation should extend existing experiment infrastructure rather than
introduce a second runner stack.

### 15.1 Code ownership

1. Add `src/fedgnn/analysis/reconstruction.py` containing pure functions for:
   feature sufficient statistics, cosine statistics, aggregate-message
   statistics, remote-message share, sparse support diagnostics, and micro/macro
   aggregation. These functions must not perform file I/O.
2. Extend `src/fedgnn/experiments/run_intrinsic_eval.py` to construct shared
   partitions, run baselines and propagation methods, invoke the metric
   functions at checkpoints, and write schema-versioned results.
3. Add optional checkpoint reporting to
   `src/fedgnn/data/propagation.py`. Use an evaluator callback after boundary
   clamping so propagation never reads the held-out `X_{U_k}` directly. Preserve
   the existing final-output behavior for callers that do not request
   checkpoints.
4. Reuse `src/fedgnn/experiments/ledger.py` for condition status and resume
   behavior. A condition key must include dataset, method, `beta_part`, client
   count, hop, propagation budget, and seed.
5. Add `src/fedgnn/analysis/summarize_reconstruction.py` as the only path from
   result JSON files to CSV, Markdown, and plot-ready summaries.
6. Add `experiments/configs/reconstruction/pilot.yaml` and
   `experiments/configs/reconstruction/main.yaml`. Config files must contain the
   complete method grid and output root rather than rely on manually edited
   values between runs.

### 15.2 Canonical client graph

For every client and method, construct one canonical accessible graph:

1. Build `S_k = V_k union U_k` with one-hop expansion and relabeled local IDs.
2. Convert required citation graphs to undirected form and coalesce duplicate
   edges.
3. Remove existing self-loops to obtain the canonical structural edge set
   `E_k`. This prevents loader-specific loops from changing the experiment.
4. Compute `B_k` and `KnownNeighborMean` from `E_k`.
5. Derive the evaluation operator `P_k` by adding exactly one self-loop per node
   to `E_k`, then applying GCN normalization with subgraph degrees. Use the same
   `P_k` for Zero, Full, and every reconstructed aggregate.
6. Derive each propagation operator separately from `E_k` using its locked
   method semantics. Do not add GCN evaluation loops to diffusion unless the
   FedProp method itself specifies them.
7. Store owned and remote global node IDs, the canonical edge hash, and the
   mapping to local IDs in the run manifest.

`KnownNeighborMean` is the unweighted arithmetic mean of owned, non-self
neighbors. A remote node with no owned neighbor receives zero and increments an
explicit uncovered-node counter.

### 15.3 Partition persistence

Use the existing `label_dirichlet_partition` implementation to generate owned
node assignments. Persist the ordered global node lists once under the result
root and compute a SHA-256 hash from their canonical serialization. Every method
must load the persisted assignment rather than redraw it. Refuse to combine
results with different partition or canonical-edge hashes.

### 15.4 Metric computation

At iterations `0, 1, 5, 10, 25, 50`, the evaluator callback receives the current
reconstructed tensor and immediately accumulates sufficient statistics. It must
not retain full checkpoint predictions after the client is scored.

Per client and checkpoint, save at least:

- `feature_sse` and `feature_target_energy`.
- `cosine_sum`, `cosine_count`, predicted-zero count, and true-zero count.
- `aggregate_sse` and `aggregate_target_energy`.
- owned-message and remote-message Frobenius norms.
- on-support error, off-support error, support-positive count, and support-zero
  count where applicable.
- nodewise AP sum/count for Cora and Citeseer.
- owned, remote, boundary-owned, edge, and uncovered-remote counts.

Derive NRMSE, Feature Recovery, cosine, AggNRMSE, AggRecovery, and
`rho_remote` only from these saved sums. Store derived values for convenience,
but treat sufficient statistics as authoritative.

### 15.5 Result format

Write one JSON document per condition with `schema_version: 2`. Its top-level
sections are:

- `run`: condition, effective config, code/environment provenance, timings, and
  memory.
- `dataset`: fingerprint and feature statistics.
- `partition`: assignment path/hash, canonical-edge hash, realized label and
  structural exposure statistics.
- `clients`: per-client counts and checkpoint sufficient statistics.
- `aggregate`: seed-level micro metrics and client-macro summaries by
  checkpoint.

Do not overwrite legacy intrinsic JSON files. Use a new result root such as
`experiments/results/reconstruction_v2/`.

### 15.6 Tests

Add `tests/test_reconstruction_metrics.py` for:

- Full and Zero identities.
- Feature Recovery/NRMSE identity.
- Aggregate Recovery/AggNRMSE identity.
- cosine zero-vector conventions.
- sparse on/off-support decomposition.
- node-macro AP edge cases.
- remote-message share bounds.
- direct dense versus sparse aggregate agreement on a toy graph.

Add `tests/test_reconstruction_eval.py` for:

- deterministic partition hashes.
- canonical self-loop and edge handling.
- method isolation from held-out remote features.
- checkpoint collection without retaining predictions.
- schema-v2 serialization and exact reaggregation from sufficient statistics.
- one selected client from a `K=10` Cora partition as a CPU smoke case, with
  optional CPU/GPU agreement when CUDA is available.

### 15.7 Execution order

1. Implement and pass the pure metric unit tests.
2. Implement canonical graph and partition persistence tests.
3. Extend the runner and pass the Cora smoke condition.
4. Run one Cora condition with Full, Zero, ClientMean, KnownNeighborMean,
   Adjacency, and Diffusion; inspect every checkpoint and identity.
5. Run the 24-condition Stage A pilot.
6. Generate summaries exclusively through the analysis script.
7. Review the pilot before launching Stage B.

### 15.8 Ready-to-launch acceptance criteria

The Stage A pilot is ready only when:

- all new tests pass;
- every sanity gate in Section 13 passes;
- no relative metric has a silent zero denominator or non-finite value;
- all methods in one condition share partition and canonical-edge hashes;
- aggregation regenerated from client statistics exactly matches stored
  seed-level metrics;
- Cora sparse diagnostics expose both on-support error and off-support leakage;
- OGBN-Arxiv completes one smoke condition without retaining checkpoint tensors
  or materializing dense adjacency;
- synchronized setup, propagation, evaluation, and peak-memory measurements are
  present; and
- the summary script produces the pilot table without hardcoded result values.
