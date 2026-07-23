# Corrected Cora L1/L2 Client-Macro Results

**Status:** complete  
**Generated:** 2026-07-23  
**Protocol:** ownership-first `all_nodes` partitioning  
**Backbone:** two-layer GCN, no positional encoding  
**Seeds:** 0, 1, 2  
**Clients:** 10 Ray clients per condition, trained concurrently on CUDA  
**Metric:** equal-client mean test accuracy, reported as percentage points  
**Uncertainty:** sample standard deviation across the three paired seeds

This report compares the two corrected Cora panels. L1 and L2 denote the
accessible graph-hop setting (`hop: 1` and `hop: 2`); they do not denote the
number of GCN layers. The model has two GCN layers in both panels. The only
scientific configuration difference between the panels is `hop`.

The authoritative result stores are:

- L1: `/home/bosho/lab/experiment_store/fedprop/cora_all_nodes_3seed_audit_v1`
- L2: `/home/bosho/lab/experiment_store/fedprop/cora_l2_all_nodes_3seed_v1`

Both stores contain `2 beta values × 3 seeds × 6 methods = 36` successful
condition-level runs. Each condition evaluates ten clients and contributes one
client-macro value to the seed-level aggregate.

## Table 1. Primary Cora results by accessible hop

Values are client-macro test accuracy in percent, mean ± sample standard
deviation over seeds 0–2. `Full` uses privileged true remote features and is
not an incomplete-feature method.

| Hop | β | Regime | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 10,000 | IID-like | 62.00 ± 1.13 | 66.89 ± 2.14 | 65.90 ± 1.92 | **72.68 ± 1.65** | 71.36 ± 1.68 | 80.78 ± 0.96 |
| 2 | 10,000 | IID-like | 62.00 ± 1.13 | 65.55 ± 1.94 | 64.12 ± 1.78 | **73.99 ± 2.15** | 69.27 ± 1.48 | 81.58 ± 1.14 |
| 1 | 1 | non-IID | 68.59 ± 0.06 | 71.67 ± 0.82 | 73.24 ± 2.54 | **77.78 ± 1.09** | 76.34 ± 0.85 | 82.19 ± 1.08 |
| 2 | 1 | non-IID | 68.59 ± 0.06 | 71.51 ± 1.23 | 69.73 ± 1.93 | **79.39 ± 1.18** | 75.46 ± 0.92 | 81.54 ± 1.38 |

Bold marks the strongest incomplete-feature method within each row.

## Table 2. Change from L1 to L2

Entries are `L2 − L1` in percentage points, computed within each seed before
forming the mean and sample standard deviation.

| β | Method | L2 − L1 |
|---:|---|---:|
| 10,000 | ZeroHop | +0.00 ± 0.00 |
| 10,000 | ZeroFill | −1.33 ± 0.23 |
| 10,000 | ClientMean | −1.78 ± 0.15 |
| 10,000 | Adj | **+1.31 ± 1.07** |
| 10,000 | Diff | −2.09 ± 0.49 |
| 10,000 | Full | +0.80 ± 0.79 |
| 1 | ZeroHop | +0.00 ± 0.00 |
| 1 | ZeroFill | −0.16 ± 0.43 |
| 1 | ClientMean | −3.51 ± 1.57 |
| 1 | Adj | **+1.61 ± 0.32** |
| 1 | Diff | −0.88 ± 0.62 |
| 1 | Full | −0.65 ± 0.87 |

ZeroHop is unchanged by construction because it intentionally uses no remote
graph features. L2 improves Adj over L1 in both regimes, while the other
incomplete-feature methods are not uniformly improved.

## Table 3. Method gaps within each hop

These paired differences use the same seed, partition, and initialization in
each comparison.

| Hop | β | Adj − ZeroHop | Adj − ZeroFill | Adj − Diff | Full − Adj |
|---:|---:|---:|---:|---:|---:|
| 1 | 10,000 | +10.68 ± 0.77 | +5.80 ± 0.98 | +1.33 ± 0.16 | +8.09 ± 1.45 |
| 2 | 10,000 | +11.99 ± 1.03 | +8.44 ± 0.31 | +4.73 ± 0.71 | +7.59 ± 1.62 |
| 1 | 1 | +9.20 ± 1.07 | +6.12 ± 1.33 | +1.45 ± 0.32 | +4.41 ± 0.96 |
| 2 | 1 | +10.81 ± 1.19 | +7.89 ± 1.53 | +3.94 ± 0.74 | +2.15 ± 0.66 |

## Table 4. Seed-level values

The following values are the raw client-macro test accuracies used to produce
Tables 1–3. They are included to make the three-seed aggregates auditable.

### β = 10,000

| Method | L1 seed 0 | L1 seed 1 | L1 seed 2 | L2 seed 0 | L2 seed 1 | L2 seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| ZeroHop | 62.42 | 60.72 | 62.86 | 62.42 | 60.72 | 62.86 |
| ZeroFill | 67.78 | 64.45 | 68.43 | 66.24 | 63.37 | 67.05 |
| ClientMean | 66.91 | 63.68 | 67.11 | 65.01 | 62.07 | 65.27 |
| Adj | 72.52 | 71.13 | 74.41 | 75.00 | 71.52 | 75.46 |
| Diff | 71.37 | 69.68 | 73.03 | 69.76 | 67.60 | 70.44 |
| Full | 79.76 | 80.90 | 81.68 | 81.05 | 80.80 | 82.89 |

### β = 1

| Method | L1 seed 0 | L1 seed 1 | L1 seed 2 | L2 seed 0 | L2 seed 1 | L2 seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| ZeroHop | 68.52 | 68.61 | 68.63 | 68.52 | 68.61 | 68.63 |
| ZeroFill | 72.60 | 71.07 | 71.33 | 72.93 | 70.73 | 70.87 |
| ClientMean | 75.38 | 70.43 | 73.91 | 70.06 | 67.65 | 71.46 |
| Adj | 77.63 | 76.78 | 78.94 | 79.60 | 78.13 | 80.46 |
| Diff | 76.44 | 75.44 | 77.14 | 76.23 | 74.44 | 75.70 |
| Full | 81.12 | 82.18 | 83.29 | 80.99 | 80.52 | 83.11 |

## Interpretation for the manuscript

The corrected results support a restrained claim: increasing accessible graph
context from one hop to two improves the Adj reconstruction method on Cora by
about 1.3–1.6 percentage points, while the effect is method-dependent. Adj is
the strongest incomplete-feature method in all four hop/regime rows.

The results do not support a claim that more hops universally improve accuracy:

- ZeroHop is unchanged, as expected.
- ZeroFill and ClientMean decline under L2, especially ClientMean at β=1.
- Diff declines under L2 in both regimes.
- Full improves slightly at β=10,000 but declines at β=1.

The earlier approximately 79% ZeroHop Cora result should not be compared with
these tables; it came from the invalid `train_only`/BFS ownership protocol.
These tables use ownership over all nodes before train/validation/test masks.

## Integrity status

- L1 store: 36/36 successful, six complete method groups.
- L2 store: 36/36 successful, six complete method groups.
- All result-store checks passed, including CUDA execution, ten-client
  concurrency, client records, checkpoint metadata, and early-stopping fields.
- All 72 condition-level results were uploaded to their corresponding W&B
  projects.
- The raw pairing checker must be run over condition directories only because
  W&B creates nested `config.yaml` directories; a clean condition-directory
  audit passed with 36/36 successful L2 runs and no shared-field mismatches.
