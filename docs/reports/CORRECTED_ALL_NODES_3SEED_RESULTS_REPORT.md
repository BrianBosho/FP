# Corrected All-Node Three-Seed Results

**Generated:** 2026-07-28  
**Status:** complete corrected-protocol panel; suitable for manuscript drafting with the
three-seed limitation stated explicitly  
**Headline metric:** equal-client mean test accuracy
(`metrics.evaluation.client_test.client_macro_accuracy`)  
**Units:** percentage points  
**Uncertainty:** sample standard deviation across three paired experiment seeds  
**Partition policy:** ownership-first `all_nodes` Dirichlet partitioning  
**Checkpoint policy:** best client-macro validation loss with patience 30  
**Backbones:** two-layer GCN and two-layer, eight-head GAT; no positional encoding

## Executive summary

The corrected result package contains **450/450 successful condition-level runs** and
**75 complete paired seed groups**. Each condition evaluates ten clients, so the package
represents 4,500 client executions. All six methods share the split, ownership partition,
and initial-model hashes inside every paired group. Graph and resolved-config hashes remain
recorded per run because accessible topology intentionally differs between ZeroHop and the
augmented-topology methods.

Adjacency propagation is the strongest incomplete-feature method in
**22/25 aggregate cells**. It exceeds
ZeroHop in **25/25** cells, ZeroFill in
**24/25**, and Diff in
**23/25**. Full falls below Adj in
**6/25** cells, confirming that Full is a privileged
empirical reference rather than a guaranteed optimization upper bound.

The central result is consistent across backbones: structure-aware adjacency propagation
usually improves on local-only and naive imputation controls. The magnitude is
dataset-dependent, Diff is strongest in two OGBN-Arxiv IID cells, and ClientMean is strongest
in the strict-L1 Citeseer non-IID cell. These exceptions should remain visible rather than be
hidden by selecting one operator on test accuracy.

## Coverage

| Panel | Datasets and regimes | Conditions | Paired groups |
|---|---|---:|---:|
| L1-GCN | Cora/Citeseer/OGBN-Arxiv: β=10,000,1; Pubmed: β=10,000,10,1 | 162 | 27 |
| L2-GCN | Cora/Citeseer/OGBN-Arxiv: β=10,000,1; Pubmed: β=10,000,10,1 | 162 | 27 |
| L2-GAT | Cora/Citeseer: β=10,000,1; Pubmed: β=10,000,10,1 | 126 | 21 |
| **Total** | — | **450** | **75** |

GAT transfer intentionally covers Cora, Citeseer, and Pubmed. No validated
OGBN-Arxiv GAT configuration was part of this panel.

## Table 1. Primary strict-L1 GCN results

Values are client-macro test accuracy, mean ± sample standard deviation over seeds 0–2.
Bold marks the strongest incomplete-feature method. Full uses privileged true remote
features.

| Dataset | β | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full | Adj recovery (%) |
|---|---|---|---|---|---|---|---|---|---|
| Cora | 1 | 3 | 68.59 ± 0.06 | 71.67 ± 0.82 | 73.24 ± 2.54 | **77.78 ± 1.09** | 76.34 ± 0.85 | 82.19 ± 1.08 | 58.1 |
| Citeseer | 1 | 3 | 63.51 ± 1.79 | 65.17 ± 0.85 | **68.81 ± 0.61** | 68.14 ± 1.02 | 67.19 ± 0.81 | 71.38 ± 0.56 | 47.8 |
| Pubmed | 10 | 3 | 66.76 ± 3.26 | 72.15 ± 5.00 | 73.69 ± 2.08 | **77.72 ± 0.92** | 76.04 ± 0.06 | 77.93 ± 1.44 | 96.4 |
| OGBN-Arxiv | 1 | 3 | 61.35 ± 0.79 | 69.04 ± 0.96 | 58.83 ± 1.77 | **70.54 ± 0.57** | 70.52 ± 0.22 | 69.98 ± 0.41 | 159.7 |


## Table 2. Primary cross-panel comparison

This table compares the declared primary non-IID setting for each dataset. GAT excludes
OGBN-Arxiv. L1/L2 and GCN/GAT comparisons are descriptive because changing accessibility or
backbone changes the scientific condition.

| Panel | Dataset | β | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full | Δ Adj−ZeroHop | Δ Adj−ZeroFill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1-GCN | Cora | 1 | 3 | 68.59 ± 0.06 | 71.67 ± 0.82 | 73.24 ± 2.54 | **77.78 ± 1.09** | 76.34 ± 0.85 | 82.19 ± 1.08 | +9.20 | +6.12 |
| L1-GCN | Citeseer | 1 | 3 | 63.51 ± 1.79 | 65.17 ± 0.85 | **68.81 ± 0.61** | 68.14 ± 1.02 | 67.19 ± 0.81 | 71.38 ± 0.56 | +4.63 | +2.97 |
| L1-GCN | Pubmed | 10 | 3 | 66.76 ± 3.26 | 72.15 ± 5.00 | 73.69 ± 2.08 | **77.72 ± 0.92** | 76.04 ± 0.06 | 77.93 ± 1.44 | +10.97 | +5.58 |
| L1-GCN | OGBN-Arxiv | 1 | 3 | 61.35 ± 0.79 | 69.04 ± 0.96 | 58.83 ± 1.77 | **70.54 ± 0.57** | 70.52 ± 0.22 | 69.98 ± 0.41 | +9.19 | +1.50 |
| L2-GCN | Cora | 1 | 3 | 68.59 ± 0.06 | 71.51 ± 1.23 | 69.73 ± 1.93 | **79.39 ± 1.18** | 75.46 ± 0.92 | 81.54 ± 1.38 | +10.81 | +7.89 |
| L2-GCN | Citeseer | 1 | 3 | 63.51 ± 1.79 | 64.71 ± 0.39 | 68.03 ± 0.65 | **69.09 ± 1.09** | 66.51 ± 0.34 | 70.75 ± 0.76 | +5.58 | +4.37 |
| L2-GCN | Pubmed | 10 | 3 | 66.82 ± 3.15 | 70.90 ± 3.80 | 72.46 ± 0.16 | **77.94 ± 0.65** | 75.22 ± 2.57 | 79.66 ± 1.13 | +11.12 | +7.03 |
| L2-GCN | OGBN-Arxiv | 1 | 3 | 61.35 ± 0.86 | 68.50 ± 0.41 | 53.37 ± 3.26 | **70.35 ± 0.38** | 70.30 ± 0.53 | 69.78 ± 0.30 | +9.00 | +1.85 |
| L2-GAT | Cora | 1 | 3 | 67.87 ± 0.85 | 70.62 ± 0.99 | 69.54 ± 3.00 | **80.13 ± 0.82** | 75.09 ± 1.94 | 82.54 ± 0.30 | +12.26 | +9.51 |
| L2-GAT | Citeseer | 1 | 3 | 62.25 ± 1.30 | 62.50 ± 0.72 | 66.57 ± 2.99 | **69.19 ± 0.68** | 65.13 ± 0.44 | 69.07 ± 0.97 | +6.94 | +6.69 |
| L2-GAT | Pubmed | 10 | 3 | 51.67 ± 2.55 | 51.29 ± 3.09 | 71.37 ± 0.65 | **76.18 ± 1.16** | 74.60 ± 1.44 | 78.83 ± 0.86 | +24.51 | +24.90 |


## Pooled paired effects

Each effect is computed within the same dataset, β, and seed before pooling within a panel.
The positive column reports the fraction of paired seed conditions with a positive
difference. With only three seeds per aggregate cell, effect sizes are more informative than
p-values.

| Panel | Adj−ZeroHop | Positive | Adj−ZeroFill | Positive | Adj−ClientMean | Positive |
|---|---:|---:|---:|---:|---:|---:|
| L1-GCN | +8.65 pp | 100.0% | +4.57 pp | 96.3% | +5.19 pp | 88.9% |
| L2-GCN | +8.75 pp | 100.0% | +5.73 pp | 92.6% | +7.66 pp | 96.3% |
| L2-GAT | +16.38 pp | 100.0% | +16.46 pp | 100.0% | +9.70 pp | 95.2% |

## Table 3. Complete strict-L1 GCN matrix

| Dataset | β | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---|---|---|---|---|---|---|---|
| Cora | 10,000 | 3 | 62.00 ± 1.13 | 66.89 ± 2.14 | 65.90 ± 1.92 | **72.68 ± 1.65** | 71.36 ± 1.68 | 80.78 ± 0.96 |
| Cora | 1 | 3 | 68.59 ± 0.06 | 71.67 ± 0.82 | 73.24 ± 2.54 | **77.78 ± 1.09** | 76.34 ± 0.85 | 82.19 ± 1.08 |
| Citeseer | 10,000 | 3 | 61.06 ± 1.32 | 61.46 ± 0.40 | 60.88 ± 0.94 | **64.92 ± 1.03** | 63.92 ± 0.65 | 69.77 ± 0.82 |
| Citeseer | 1 | 3 | 63.51 ± 1.79 | 65.17 ± 0.85 | **68.81 ± 0.61** | 68.14 ± 1.02 | 67.19 ± 0.81 | 71.38 ± 0.56 |
| Pubmed | 10,000 | 3 | 69.71 ± 1.48 | 70.55 ± 1.77 | 74.85 ± 1.87 | **77.21 ± 2.44** | 76.72 ± 1.55 | 79.31 ± 0.76 |
| Pubmed | 10 | 3 | 66.76 ± 3.26 | 72.15 ± 5.00 | 73.69 ± 2.08 | **77.72 ± 0.92** | 76.04 ± 0.06 | 77.93 ± 1.44 |
| Pubmed | 1 | 3 | 66.37 ± 3.23 | 71.48 ± 2.94 | 74.87 ± 6.68 | **79.00 ± 1.28** | 76.39 ± 2.77 | 76.84 ± 2.63 |
| OGBN-Arxiv | 10,000 | 3 | 59.91 ± 0.30 | 67.59 ± 0.24 | 59.38 ± 4.04 | 69.15 ± 1.54 | **69.25 ± 0.23** | 71.32 ± 0.12 |
| OGBN-Arxiv | 1 | 3 | 61.35 ± 0.79 | 69.04 ± 0.96 | 58.83 ± 1.77 | **70.54 ± 0.57** | 70.52 ± 0.22 | 69.98 ± 0.41 |


## Table 4. Complete L2 GCN matrix

| Dataset | β | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---|---|---|---|---|---|---|---|
| Cora | 10,000 | 3 | 62.00 ± 1.13 | 65.55 ± 1.94 | 64.12 ± 1.78 | **73.99 ± 2.15** | 69.27 ± 1.48 | 81.58 ± 1.14 |
| Cora | 1 | 3 | 68.59 ± 0.06 | 71.51 ± 1.23 | 69.73 ± 1.93 | **79.39 ± 1.18** | 75.46 ± 0.92 | 81.54 ± 1.38 |
| Citeseer | 10,000 | 3 | 61.06 ± 1.32 | 61.18 ± 0.40 | 60.45 ± 0.30 | **65.60 ± 0.84** | 63.13 ± 0.54 | 71.10 ± 0.54 |
| Citeseer | 1 | 3 | 63.51 ± 1.79 | 64.71 ± 0.39 | 68.03 ± 0.65 | **69.09 ± 1.09** | 66.51 ± 0.34 | 70.75 ± 0.76 |
| Pubmed | 10,000 | 3 | 69.86 ± 1.37 | 68.65 ± 1.25 | 73.95 ± 0.81 | **77.22 ± 2.46** | 76.29 ± 1.08 | 80.45 ± 0.13 |
| Pubmed | 10 | 3 | 66.82 ± 3.15 | 70.90 ± 3.80 | 72.46 ± 0.16 | **77.94 ± 0.65** | 75.22 ± 2.57 | 79.66 ± 1.13 |
| Pubmed | 1 | 3 | 66.19 ± 3.11 | 68.42 ± 4.44 | 73.78 ± 2.40 | **78.71 ± 2.02** | 75.01 ± 4.18 | 76.59 ± 2.63 |
| OGBN-Arxiv | 10,000 | 3 | 59.90 ± 0.31 | 66.97 ± 0.41 | 53.14 ± 8.66 | 65.70 ± 2.55 | **69.01 ± 0.32** | 71.29 ± 0.30 |
| OGBN-Arxiv | 1 | 3 | 61.35 ± 0.86 | 68.50 ± 0.41 | 53.37 ± 3.26 | **70.35 ± 0.38** | 70.30 ± 0.53 | 69.78 ± 0.30 |


## Table 5. Complete L2 GAT matrix

| Dataset | β | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---|---|---|---|---|---|---|---|
| Cora | 10,000 | 3 | 62.13 ± 1.55 | 61.96 ± 3.13 | 53.96 ± 8.73 | **75.45 ± 1.91** | 66.79 ± 1.81 | 82.66 ± 0.27 |
| Cora | 1 | 3 | 67.87 ± 0.85 | 70.62 ± 0.99 | 69.54 ± 3.00 | **80.13 ± 0.82** | 75.09 ± 1.94 | 82.54 ± 0.30 |
| Citeseer | 10,000 | 3 | 58.22 ± 0.32 | 57.65 ± 3.05 | 47.98 ± 10.73 | **65.15 ± 1.82** | 59.95 ± 3.63 | 68.98 ± 1.19 |
| Citeseer | 1 | 3 | 62.25 ± 1.30 | 62.50 ± 0.72 | 66.57 ± 2.99 | **69.19 ± 0.68** | 65.13 ± 0.44 | 69.07 ± 0.97 |
| Pubmed | 10,000 | 3 | 53.88 ± 3.40 | 49.51 ± 0.75 | 69.32 ± 1.16 | **76.80 ± 1.66** | 75.42 ± 2.37 | 79.20 ± 1.52 |
| Pubmed | 10 | 3 | 51.67 ± 2.55 | 51.29 ± 3.09 | 71.37 ± 0.65 | **76.18 ± 1.16** | 74.60 ± 1.44 | 78.83 ± 0.86 |
| Pubmed | 1 | 3 | 48.70 ± 1.42 | 50.65 ± 6.72 | 72.69 ± 7.30 | **76.47 ± 5.36** | 70.09 ± 4.74 | 75.03 ± 2.79 |


## Interpretation

1. **The corrected Cora anomaly is resolved.** ZeroHop is 62.00% under IID-like
   partitioning and 68.59% under β=1, rather than the suspicious approximately 79% produced
   by the invalid `train_only`/BFS ownership protocol.
2. **Adj is a strong control-relative method, not a universal winner.** Adj beats ZeroHop in
   every aggregate cell and ZeroFill in all but L2-GCN OGBN-Arxiv β=10,000. Diff is slightly
   stronger on L1-GCN OGBN-Arxiv β=10,000 and materially stronger on L2-GCN OGBN-Arxiv
   β=10,000.
3. **GAT supports backbone transfer.** Adj remains strongest across all seven GAT cells, but
   the unusually weak Pubmed ZeroHop/ZeroFill values enlarge the apparent recovery gap and
   should be discussed rather than used as the sole headline.
4. **L2 is method-dependent.** More accessible topology improves Adj in many small-graph
   conditions but does not improve every operator or dataset. The paper should not claim
   monotonic benefit from additional hops.
5. **Full is not an upper bound.** Adj exceeds Full in several non-IID cells, particularly
   Pubmed and OGBN-Arxiv. This is compatible with finite optimization and regularization but
   prevents interpreting recovery percentages as literal fractions above 100%.

## Statistical and manuscript cautions

- Every cell has exactly **n=3** paired seeds. These tables do not support an “exactly ten
  runs” statement.
- Sample standard deviations with three observations are unstable. Paired confidence
  intervals and hypothesis tests are provided for completeness but should not carry the main
  argument.
- The prior 1,380-run client-macro tables used `train_only`/BFS ownership and are explicitly
  invalid for the intended all-node protocol. Do not combine their runs with this package.
- Report client-macro accuracy explicitly. Global full-graph accuracy remains available in
  `all_runs_client_metrics.csv` but is not the headline metric.
- Pubmed β=10 is the declared primary non-IID condition; β=1 remains a useful extreme
  diagnostic.
- OGBN-Arxiv GAT and heterophilic/scope-diagnostic datasets are outside this result package.

## Integrity and provenance

- Result count: **450/450 successful**.
- Pairing: **75 complete groups**, each containing all six methods.
- Aggregate cells: **25**, each using seeds 0, 1, and 2.
- Shared hashes within every paired group: split, ownership partition, and model
  initialization. Graph and resolved-config hashes are retained per run.
- Protocol checks enforced by the generator: `all_nodes`, client-macro validation-loss
  checkpointing, ten clients, no PE, and nonmissing client-macro test accuracy.
- Provenance qualification: L1-GCN spans three recorded commits and includes 36
  dirty-worktree Cora L1 pilot records. L2-GCN spans three clean recorded commits. L2-GAT is
  clean and comes from one recorded commit. The manifest retains exact per-run commits and
  resolved-config hashes.
- Execution qualification: GCN contains both Ray and sequential conditions because
  OGBN-Arxiv used the memory-safe sequential-client exception. Executor choice affects
  scheduling, while all scientific pairing fields remain verified.
- W&B is an audit mirror; local `result.json` and `config.yaml` bundles are authoritative.

Source stores:

- **L1-GCN:** `/home/bosho/lab/experiment_store/fedprop/cora_all_nodes_3seed_audit_v1` (L=1)<br>`/home/bosho/lab/experiment_store/fedprop/gcn_l1_l2_all_nodes_3seed_v1` (L=1)
- **L2-GCN:** `/home/bosho/lab/experiment_store/fedprop/cora_l2_all_nodes_3seed_v1` (L=2)<br>`/home/bosho/lab/experiment_store/fedprop/gcn_l1_l2_all_nodes_3seed_v1` (L=2)
- **L2-GAT:** `/home/bosho/lab/experiment_store/fedprop/gat_l2_all_nodes_3seed_v1` (L=2)

## Generated artifacts

- `all_runs_client_metrics.csv`: one row per condition-level run.
- `aggregate_cells.csv`: one row per panel/dataset/β/method aggregate.
- `paired_comparisons.csv`: paired effect estimates, confidence intervals, and tests.
- `pooled_panel_effects.csv`: pooled within-condition effects by panel.
- Tables 1–5 in CSV, Markdown, and LaTeX.
- `manifest.json`: source counts, protocol metadata, table paths, and SHA-256 checksums.
- `generate_tables.py`: reproducible extraction and rendering script.
