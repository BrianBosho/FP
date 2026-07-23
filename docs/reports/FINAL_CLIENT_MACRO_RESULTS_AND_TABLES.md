# Final Client-Macro Results and Tables

> **INVALID FOR THE INTENDED ALL-NODE DIRICHLET PROTOCOL.**
> The 1,380 runs summarized below used `partition_label_policy=train_only`,
> which assigned validation/test ownership by graph BFS and reduced Cora's
> cross-client edge fraction from roughly 80–91% to roughly 33%.  The resulting
> tables answer a different, graph-coherent partition question and must not be
> copied into the manuscript as IID/non-IID all-node results.  See
> `CORA_ALL_NODES_3SEED_AUDIT.md` for the confirming audit.

**Generated:** 2026-07-23  
**Status:** all planned L1-GCN, L2-GCN, and L2-GAT conditions complete  
**Headline metric:** equal-client mean test accuracy (`metrics.evaluation.client_test.client_macro_accuracy`)  
**Units:** percentage points (pp)

This document is the self-contained codebase copy of the final results report and all five manuscript tables. The authoritative analysis was generated from the local result bundles in `/home/bosho/lab/experiment_store/fedprop`; W&B summaries were not used to compute these aggregates.

## Executive summary

The completed experiments support five manuscript result tables:

1. Primary strict-L1 GCN results on the four declared non-IID settings.
2. A compact comparison of L1-GCN, L2-GCN, and L2-GAT.
3. The complete L1-GCN matrix.
4. The complete L2-GCN matrix.
5. The complete L2-GAT matrix.

Tables 1 and 2 are suitable for the main results narrative, subject to the paper's table budget. Tables 3–5 provide the complete appendix results.

The analysis contains 1,380 successful condition-level runs:

| Panel | Successful runs | Paired seed-condition groups | Datasets |
|---|---:|---:|---|
| L1-GCN | 480/480 | 80 | Cora, Citeseer, Pubmed, OGBN-Arxiv |
| L2-GCN | 480/480 | 80 | Cora, Citeseer, Pubmed, OGBN-Arxiv |
| L2-GAT | 420/420 | 70 | Cora, Citeseer, Pubmed |
| **Total** | **1,380/1,380** | **230** | — |

Each paired seed-condition group contains the same six methods: ZeroHop, ZeroFill, ClientMean, Adj, Diff, and Full. Every group passed exact pairing checks for the data split, client partition, and model initialization hashes.

## Evaluation policy

Every reported value is the unweighted mean of the selected server model's client test accuracies. Every nonempty client contributes equally regardless of its test-set size. The table entries report the mean and sample standard deviation across experiment seeds.

The headline metric is not:

- full-graph global test accuracy;
- client-micro accuracy, which weights clients by test-set size;
- the mean performance of independently retained local client models.

Planetoid cells contain ten experiment seeds. OGBN-Arxiv cells contain five. Each condition-level run evaluates ten clients; those ten client evaluations are aggregated into one client-macro value before seed-level summarization. Therefore, the 1,380 records are condition-level runs rather than 13,800 independent experimental replicates.

`L1` and `L2` denote the accessible graph-hop setting (`hop=1` and `hop=2`), not the number of GNN layers. ZeroHop intentionally uses `hop=0` in both panels.

## Table 1: Primary strict-L1 GCN results

The primary non-IID settings are beta=1 for Cora, Citeseer, and OGBN-Arxiv, and beta=10 for Pubmed.

| Dataset | beta | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full | Adj recovery (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 1 | 10 | 79.42 ± 0.71 | 77.82 ± 1.17 | 78.00 ± 1.03 | **79.82 ± 0.85** | 79.48 ± 0.71 | 81.82 ± 0.85 | 49.9 |
| Citeseer | 1 | 10 | 66.46 ± 1.61 | 64.45 ± 2.29 | 64.27 ± 2.43 | **67.05 ± 1.64** | 66.82 ± 1.60 | 69.49 ± 1.38 | 51.7 |
| Pubmed | 10 | 10 | 79.38 ± 1.38 | 76.71 ± 2.86 | 79.17 ± 1.41 | **79.60 ± 1.89** | 78.64 ± 2.13 | 79.57 ± 1.75 | 100.9 |
| OGBN-Arxiv | 1 | 5 | 59.11 ± 0.81 | 61.45 ± 0.34 | 55.39 ± 1.18 | **62.96 ± 0.63** | 62.47 ± 0.33 | 65.98 ± 0.30 | 33.2 |

Bold marks the strongest incomplete-feature method. Full is excluded from this selection because it uses privileged true remote features. Recovery is

`100 × (Adj − ZeroFill) / (Full − ZeroFill)`.

A value above 100% is possible because Full is an empirical privileged reference rather than a mathematical upper bound. On Pubmed, Adj exceeds Full by 0.03 pp at the primary setting.

## Table 2: Cross-panel primary comparison

| Panel | Dataset | beta | n | ZeroHop | ZeroFill | Adj | Diff | Full | Adj−ZeroHop | Adj−ZeroFill |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1-GCN | Cora | 1 | 10 | 79.42 ± 0.71 | 77.82 ± 1.17 | **79.82 ± 0.85** | 79.48 ± 0.71 | 81.82 ± 0.85 | +0.39 | +1.99 |
| L1-GCN | Citeseer | 1 | 10 | 66.46 ± 1.61 | 64.45 ± 2.29 | **67.05 ± 1.64** | 66.82 ± 1.60 | 69.49 ± 1.38 | +0.59 | +2.60 |
| L1-GCN | Pubmed | 10 | 10 | 79.38 ± 1.38 | 76.71 ± 2.86 | **79.60 ± 1.89** | 78.64 ± 2.13 | 79.57 ± 1.75 | +0.21 | +2.89 |
| L1-GCN | OGBN-Arxiv | 1 | 5 | 59.11 ± 0.81 | 61.45 ± 0.34 | **62.96 ± 0.63** | 62.47 ± 0.33 | 65.98 ± 0.30 | +3.85 | +1.51 |
| L2-GCN | Cora | 1 | 10 | 79.45 ± 0.74 | 77.62 ± 1.25 | **79.73 ± 0.74** | 78.64 ± 1.35 | 81.22 ± 0.76 | +0.28 | +2.11 |
| L2-GCN | Citeseer | 1 | 10 | 67.07 ± 1.48 | 63.50 ± 2.52 | **67.31 ± 1.56** | 66.80 ± 1.73 | 70.23 ± 1.36 | +0.24 | +3.81 |
| L2-GCN | Pubmed | 10 | 10 | 79.02 ± 1.68 | 77.41 ± 2.57 | **79.30 ± 1.99** | 78.24 ± 2.29 | 79.64 ± 2.22 | +0.28 | +1.89 |
| L2-GCN | OGBN-Arxiv | 1 | 5 | 59.09 ± 0.81 | 62.16 ± 0.73 | **62.98 ± 0.32** | 62.96 ± 0.64 | 66.39 ± 0.48 | +3.89 | +0.82 |
| L2-GAT | Cora | 1 | 10 | **79.13 ± 1.67** | 75.60 ± 1.63 | 79.08 ± 1.33 | 77.87 ± 1.28 | 80.95 ± 1.08 | -0.06 | +3.48 |
| L2-GAT | Citeseer | 1 | 10 | 66.39 ± 2.00 | 59.06 ± 3.73 | **66.93 ± 2.18** | 65.02 ± 2.43 | 68.34 ± 2.03 | +0.54 | +7.87 |
| L2-GAT | Pubmed | 10 | 10 | **77.58 ± 1.86** | 74.27 ± 2.33 | 77.44 ± 2.62 | 75.60 ± 1.64 | 78.54 ± 2.78 | -0.14 | +3.16 |

## Table 3: Complete L1-GCN matrix

| Dataset | beta | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 10,000 | 10 | 79.44 ± 0.89 | 78.41 ± 0.84 | 78.31 ± 0.78 | **79.97 ± 0.87** | 79.60 ± 0.80 | 81.97 ± 0.89 |
| Cora | 1 | 10 | 79.42 ± 0.71 | 77.82 ± 1.17 | 78.00 ± 1.03 | **79.82 ± 0.85** | 79.48 ± 0.71 | 81.82 ± 0.85 |
| Citeseer | 10,000 | 10 | 67.04 ± 1.16 | 64.96 ± 1.73 | 64.41 ± 1.84 | **67.24 ± 1.32** | 66.92 ± 1.45 | 70.18 ± 0.98 |
| Citeseer | 1 | 10 | 66.46 ± 1.61 | 64.45 ± 2.29 | 64.27 ± 2.43 | **67.05 ± 1.64** | 66.82 ± 1.60 | 69.49 ± 1.38 |
| Pubmed | 10,000 | 10 | **80.11 ± 2.21** | 78.47 ± 3.06 | 79.35 ± 1.79 | 80.09 ± 1.91 | 79.39 ± 1.89 | 80.53 ± 2.03 |
| Pubmed | 10 | 10 | 79.38 ± 1.38 | 76.71 ± 2.86 | 79.17 ± 1.41 | **79.60 ± 1.89** | 78.64 ± 2.13 | 79.57 ± 1.75 |
| Pubmed | 1 | 10 | **74.82 ± 3.38** | 72.62 ± 3.55 | 74.11 ± 3.47 | 74.35 ± 4.07 | 73.78 ± 3.82 | 74.77 ± 4.02 |
| OGBN-Arxiv | 10,000 | 5 | 59.82 ± 0.49 | 62.20 ± 0.62 | 59.94 ± 0.62 | **64.38 ± 0.49** | 63.11 ± 0.97 | 66.68 ± 0.42 |
| OGBN-Arxiv | 1 | 5 | 59.11 ± 0.81 | 61.45 ± 0.34 | 55.39 ± 1.18 | **62.96 ± 0.63** | 62.47 ± 0.33 | 65.98 ± 0.30 |

## Table 4: Complete L2-GCN matrix

| Dataset | beta | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 10,000 | 10 | 79.72 ± 0.78 | 78.32 ± 1.18 | 77.98 ± 0.86 | **80.23 ± 0.79** | 79.32 ± 0.61 | 81.39 ± 0.89 |
| Cora | 1 | 10 | 79.45 ± 0.74 | 77.62 ± 1.25 | 77.35 ± 0.95 | **79.73 ± 0.74** | 78.64 ± 1.35 | 81.22 ± 0.76 |
| Citeseer | 10,000 | 10 | 67.43 ± 1.11 | 63.56 ± 1.77 | 63.48 ± 1.48 | **67.67 ± 1.32** | 66.61 ± 1.27 | 70.71 ± 1.11 |
| Citeseer | 1 | 10 | 67.07 ± 1.48 | 63.50 ± 2.52 | 63.34 ± 2.73 | **67.31 ± 1.56** | 66.80 ± 1.73 | 70.23 ± 1.36 |
| Pubmed | 10,000 | 10 | 79.87 ± 2.05 | 78.39 ± 1.89 | 78.52 ± 1.50 | **79.87 ± 1.68** | 79.09 ± 1.75 | 80.60 ± 1.60 |
| Pubmed | 10 | 10 | 79.02 ± 1.68 | 77.41 ± 2.57 | 78.36 ± 1.73 | **79.30 ± 1.99** | 78.24 ± 2.29 | 79.64 ± 2.22 |
| Pubmed | 1 | 10 | **74.72 ± 3.77** | 72.32 ± 3.22 | 73.45 ± 3.11 | 74.22 ± 3.85 | 73.57 ± 3.40 | 75.24 ± 4.05 |
| OGBN-Arxiv | 10,000 | 5 | 59.87 ± 0.47 | 62.39 ± 0.44 | 57.41 ± 0.71 | **64.72 ± 0.63** | 63.35 ± 0.49 | 66.62 ± 0.43 |
| OGBN-Arxiv | 1 | 5 | 59.09 ± 0.81 | 62.16 ± 0.73 | 50.82 ± 1.92 | **62.98 ± 0.32** | 62.96 ± 0.64 | 66.39 ± 0.48 |

## Table 5: Complete L2-GAT matrix

| Dataset | beta | n | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 10,000 | 10 | 79.57 ± 1.13 | 76.09 ± 1.72 | 77.00 ± 2.46 | **79.80 ± 1.02** | 78.13 ± 1.46 | 81.26 ± 1.00 |
| Cora | 1 | 10 | **79.13 ± 1.67** | 75.60 ± 1.63 | 76.64 ± 1.69 | 79.08 ± 1.33 | 77.87 ± 1.28 | 80.95 ± 1.08 |
| Citeseer | 10,000 | 10 | 66.18 ± 1.44 | 58.80 ± 3.11 | 59.58 ± 3.46 | **66.57 ± 1.85** | 64.71 ± 2.20 | 68.72 ± 1.37 |
| Citeseer | 1 | 10 | 66.39 ± 2.00 | 59.06 ± 3.73 | 60.38 ± 4.30 | **66.93 ± 2.18** | 65.02 ± 2.43 | 68.34 ± 2.03 |
| Pubmed | 10,000 | 10 | 78.41 ± 2.16 | 75.95 ± 2.67 | 76.94 ± 2.10 | **78.77 ± 1.52** | 77.02 ± 1.95 | 79.02 ± 2.19 |
| Pubmed | 10 | 10 | **77.58 ± 1.86** | 74.27 ± 2.33 | 76.71 ± 2.36 | 77.44 ± 2.62 | 75.60 ± 1.64 | 78.54 ± 2.78 |
| Pubmed | 1 | 10 | **71.93 ± 4.00** | 69.04 ± 3.24 | 69.96 ± 3.25 | 71.76 ± 4.37 | 70.24 ± 3.73 | 72.47 ± 4.50 |

In all five tables, bold identifies the strongest deployable incomplete-feature method among ZeroHop, ZeroFill, ClientMean, Adj, and Diff. Full is excluded from the bold selection because it uses privileged true remote features.

## Main findings

### Adjacency propagation robustly repairs naive imputation

Across all paired dataset, partition, and seed conditions, Adj improves over ZeroFill by:

| Panel | Mean Adj−ZeroFill | Conditions with Adj > ZeroFill |
|---|---:|---:|
| L1-GCN | +2.06 pp | 95.0% |
| L2-GCN | +2.35 pp | 93.8% |
| L2-GAT | +4.50 pp | 100.0% |

Adj also improves over ClientMean by 2.06 pp, 3.20 pp, and 3.31 pp in the three panels. The evidence supports the scoped claim that structure-aware propagation is preferable to naive fill strategies when remote neighbor features are unavailable.

### ZeroHop is the critical strong baseline

The pooled Adj advantage over ZeroHop is +0.71 pp for L1-GCN, +0.68 pp for L2-GCN, and +0.16 pp for L2-GAT. Adj beats ZeroHop in 70.0%, 67.5%, and 60.0% of paired conditions, respectively.

The results do not support the claim that FedProp always outperforms local-only learning. They support the narrower conclusion that Adj is a competitive incomplete-feature strategy whose incremental benefit over excluding remote context is dataset dependent.

The largest primary improvement over ZeroHop occurs on OGBN-Arxiv: +3.85 pp for L1-GCN and +3.89 pp for L2-GCN. Conversely, ZeroHop is slightly better than Adj for primary L2-GAT Cora (0.06 pp) and Pubmed (0.14 pp).

### Adjacency is consistently stronger than diffusion

Relative to ZeroHop, pooled Diff changes accuracy by +0.16 pp for L1-GCN, -0.17 pp for L2-GCN, and -1.52 pp for L2-GAT. Diff remains better than ZeroFill on average, but it does not match the robustness of Adj. The two operators should remain empirically and mathematically distinct in the paper.

### GAT demonstrates architecture transfer, not a new accuracy maximum

The usefulness of Adj over naive fills transfers to GAT and becomes especially visible on Citeseer, where Adj exceeds ZeroFill by 7.87 pp. L2-GAT does not improve absolute accuracy over L2-GCN at the primary settings. The supported conclusion is robustness across a different backbone, not superiority of GAT.

### L2 is not uniformly better than L1

L1-GCN and L2-GCN are close at the primary settings. L2 does not establish a monotonic “more accessible hops is better” result.

This is not a clean one-factor comparison:

- L1 checkpoints were selected using full-graph validation loss.
- L2 checkpoints were selected using client-macro validation loss.

The manuscript may report the cross-panel observation but must not attribute differences causally to hop depth unless a matched checkpoint-policy experiment is run.

### Full is a privileged empirical reference

Full generally achieves the highest accuracy because it uses true remote features. It is not guaranteed to be an upper bound under finite optimization and sampling. This distinction explains why the tables identify the strongest deployable method separately and why recovery can exceed 100%.

## Paired statistical interpretation

All comparisons use shared seeds within exactly matched split, partition, and initialization groups. The full statistical output contains mean paired differences, 95% paired t confidence intervals, raw paired t-test p-values, exact sign-test p-values, and Holm-adjusted p-values over the complete comparison family.

The primary L1 comparisons illustrate the distinction between naive and strong baselines:

| Dataset | Adj−ZeroHop, pp (95% CI) | Adj−ZeroFill, pp (95% CI) |
|---|---:|---:|
| Cora | +0.39 [-0.24, 1.03] | +1.99 [1.28, 2.71] |
| Citeseer | +0.59 [0.25, 0.94] | +2.60 [1.50, 3.71] |
| Pubmed | +0.21 [-0.51, 0.93] | +2.89 [1.20, 4.57] |
| OGBN-Arxiv | +3.85 [3.39, 4.32] | +1.51 [0.85, 2.16] |

The broad corrected comparison family is intentionally conservative. The paper should emphasize effect sizes and paired confidence intervals, avoid binary significance language, and use the full statistical CSV for multiplicity-adjusted results.

## Recommended manuscript placement

- Use Table 1 for the principal GCN result and lead with the improvement over naive fills. Immediately qualify that result using the smaller advantage over ZeroHop and highlight OGBN-Arxiv.
- Use Table 2, or a shortened version, for backbone transfer and accessible-hop analysis. Describe GAT as architecture transfer and L1/L2 differences as cross-protocol observations.
- Place Tables 3–5 in the experimental appendix.
- The communication-complexity section requires analytical or separately measured communication results; these 1,380 classification runs do not by themselves produce a new communication table.

## Manuscript-ready summary paragraph

> We report client-macro test accuracy, assigning every nonempty client equal weight. Across paired dataset, partition, and seed conditions, adjacency propagation improves over zero filling by 2.06 percentage points for strict one-hop GCN, 2.35 points for two-hop GCN, and 4.50 points for two-hop GAT. Its advantage over the stronger ZeroHop control is more modest—0.71, 0.68, and 0.16 points, respectively—showing that propagation primarily corrects the weakness of naive remote-feature imputation rather than universally outperforming true-local learning. The strongest improvement over ZeroHop occurs on OGBN-Arxiv, where adjacency gains 3.85 points for one-hop GCN and 3.89 points for two-hop GCN. Adjacency is consistently more robust than diffusion, and its advantage over naive fills transfers to GAT, although GAT does not improve absolute accuracy over GCN in these experiments.

## Supported and unsupported claims

The completed results support the following claims:

- Adj consistently improves client-macro accuracy over ZeroFill and ClientMean.
- Adj is more robust than Diff across the completed panels.
- The advantage of Adj over naive fills transfers from GCN to GAT.
- ZeroHop is a strong control, and the gain from adding propagated context is condition dependent.
- OGBN-Arxiv shows a substantial Adj improvement over ZeroHop.
- Full generally performs best but is an empirical privileged reference rather than a guaranteed upper bound.

The results do not support the following claims:

- FedProp universally outperforms ZeroHop.
- Diff and Adj have equivalent finite-time behavior.
- L2 universally improves over L1.
- The observed L1/L2 differences are caused solely by accessible-hop depth.
- GAT improves absolute accuracy over GCN.
- Full-graph accuracy and equal-client accuracy are interchangeable.

## Provenance qualifications

- All 1,380 result records report success.
- All 230 paired groups contain all six methods.
- Split, partition, and model-initialization hashes match within every paired group.
- L1-GCN spans three recorded commits and contains 14 records marked as produced from a dirty worktree.
- L2-GCN spans four recorded commits and contains one dirty-worktree record.
- L2-GAT is clean and comes from one recorded commit.
- L2-GCN contains 430 Ray-backed and 50 sequentially executed runs. Executor choice changes scheduling rather than the scientific condition, and all recorded pairing invariants pass.

The mixed-commit and dirty-worktree records are audit qualifications rather than evidence of numerical mismatch. Their exact paths and commits are retained in the machine-readable analysis. A journal requirement for a single-clean-commit reproduction panel would require a separate reproducibility rerun; it would not represent missing values in the present analysis.

## Source artifacts

The reproducible analysis package is stored outside the tracked codebase at:

`/home/bosho/lab/vault/tmlr_fedprop_paper/experiments/results/final_client_macro`

It contains:

- `generate_tables.py` — extraction, validation, aggregation, statistical testing, and table rendering;
- `manifest.json` — counts, panel provenance, pairing verdict, and SHA-256 checksums;
- `all_runs_client_metrics.csv` — one row per condition-level run;
- `aggregate_cells.csv` — one row per panel/dataset/beta/method aggregate;
- `paired_comparisons.csv` — complete paired tests and multiplicity adjustments;
- `pooled_panel_effects.csv` — pooled matched-condition effect summaries;
- all five tables in Markdown, CSV, and LaTeX.

The result stores used for this snapshot are:

- L1-GCN: `/home/bosho/lab/experiment_store/fedprop/revision_full_480`
- L2-GCN: `/home/bosho/lab/experiment_store/fedprop/l2_gcn_gat_client_macro_v1/l2_gcn`
- L2-GAT: `/home/bosho/lab/experiment_store/fedprop/l2_gcn_gat_client_macro_v1/gat_l2`

The complete machine-readable table copies and the manuscript working report remain in the untracked paper vault. This codebase document is a human-readable, self-contained snapshot for repository review.
