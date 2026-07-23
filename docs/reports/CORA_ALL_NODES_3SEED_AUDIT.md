# Cora All-Node Partition Audit

**Date:** 2026-07-23  
**Status:** passed  
**Purpose:** verify the ownership-first, all-node Dirichlet protocol before rerunning the full revision panels

## Protocol

The audit assigns every Cora node to exactly one client using label-Dirichlet
partitioning before applying the existing training, validation, and test masks
to each owned subgraph.

- Dataset/backbone: Cora, two-layer GCN
- Clients: 10
- Regimes: beta in {1, 10,000}
- Methods: ZeroHop, ZeroFill, ClientMean, Adj, Diff, Full
- Paired seeds: 0, 1, 2
- Conditions: 2 regimes x 6 methods x 3 seeds = 36
- Partition policy: `all_nodes`
- Checkpoint: lowest client-macro validation loss
- Early stopping: patience 30, maximum 400 rounds
- Aggregation: training-sample-weighted FedAvg
- Execution: 10 concurrent CUDA Ray clients per condition
- Headline metric: client-macro test accuracy

Configuration:

`configs/revision/cora_all_nodes_3seed_audit.yaml`

Result store:

`/home/bosho/lab/experiment_store/fedprop/cora_all_nodes_3seed_audit_v1`

## Preflight verification

All six partition draws passed:

- all 2,708 nodes assigned exactly once;
- every client has nonempty training, validation, and test masks;
- split masks do not affect all-node ownership;
- beta=1 cross-client edge fraction: 80.24–83.90%;
- beta=10,000 cross-client edge fraction: 90.39–90.53%.

These boundary rates recover the intended difficult partition regime.  The
invalid training-only/BFS panel had a cross-client edge fraction of only about
33%, which explained its inflated ZeroHop accuracy.

## Client-macro results

Values are mean ± sample standard deviation over three paired seeds.

| Beta | ZeroHop | ZeroFill | ClientMean | Adj | Diff | Full |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68.59 ± 0.06 | 71.67 ± 0.82 | 73.24 ± 2.54 | **77.78 ± 1.09** | 76.34 ± 0.85 | 82.19 ± 1.08 |
| 10,000 | 62.00 ± 1.13 | 66.89 ± 2.14 | 65.90 ± 1.92 | **72.68 ± 1.65** | 71.36 ± 1.68 | 80.78 ± 0.96 |

Bold marks the strongest incomplete-feature method. Full uses privileged true
remote features and is therefore excluded from the bold selection.

### ZeroHop seed values

| Beta | Seed 0 | Seed 1 | Seed 2 |
|---:|---:|---:|---:|
| 1 | 68.52 | 68.61 | 68.63 |
| 10,000 | 62.42 | 60.72 | 62.86 |

The corrected ZeroHop values are consistent with the historical Cora results
of approximately 66.9% at beta=1 and 60.4% at beta=10,000.  This confirms that
the earlier approximately 79% ZeroHop values resulted from the graph-coherent
BFS ownership protocol rather than table aggregation.

## Integrity checks

- Successful result records: 36/36
- Complete six-method paired groups: 6/6
- Missing or duplicate conditions: 0
- Split-hash mismatches: 0
- Partition-hash mismatches: 0
- Model-initialization-hash mismatches: 0
- Checkpoint surface: client macro for all 36 runs
- Partition policy: all nodes for all 36 runs
- Strict result-store validation: passed
- Concurrent-client CUDA validation: passed

## Execution note

Repeated creation and destruction of independent Ray clusters eventually left
enough transient CUDA allocator state to cause two initialization-time OOMs.
Both failures occurred before training, were followed by explicit Ray cleanup,
and were retried through the resumable sweep.  The final store contains one
successful record for every condition and no failed or duplicate paired cell.
This is an execution-lifecycle issue, not a scientific-input difference.

## Conclusion

The ownership-first all-node protocol produces the expected Cora difficulty
and restores historically plausible ZeroHop performance.  The previous
1,380-run training-only/BFS panel is not valid evidence for the intended
IID/non-IID tables.  Full revision reruns should use the audit protocol,
including `partition_label_policy: all_nodes` and client-macro checkpoint
selection.
