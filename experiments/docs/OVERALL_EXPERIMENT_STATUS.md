# Overall Experiment Status

Generated: 2026-05-04

This document consolidates the current state of experiments under `experiments/`.
It covers both result trees:

- `experiments/results/`: top-level downstream FedGNN experiments, baselines, ablations, and reruns.
- `experiments/propagator_eval/results/`: the newer propagator-evaluation campaign with intrinsic and downstream phases.

## Executive Summary

The propagator-evaluation campaign is complete: `521/521` tracked phase jobs finished, with `518` clean result files and `3` known NaN outputs in Phase 3 Cora downstream at numerically unstable beta/operator settings.

The strongest completed top-level tables are:

- `R1`: GCN hop-1 Cora/Citeseer/Pubmed tables are mostly consolidated in `experiments/output/R1_consolidated.csv`.
- `R1b`: GAT hop-2 Cora/Citeseer/Pubmed tables are consolidated in `experiments/output/R1b_consolidated.csv`.
- `R5`: Cora client-count scaling is complete across all `88` dataset/method/beta/client-count conditions, with two duplicate result files.
- `baseline` and `ablation`: all YAML configs in these folders have corresponding top-level result artifacts.

The main remaining top-level experiment suites are:

- `scalability`: focused downstream scalability configs for `ogbn-arxiv`, `Computers`, and `ogbn-products`.
- `R6`: no top-level result artifacts found, although propagator_eval Phase 6 has a narrower overlapping heterophily study.
- `A2`, `A3`, `A4`: no top-level result artifacts found.
- Root-level test configs in `experiments/configs/*.yaml`: no result artifacts found; these look like ad hoc validation configs rather than paper-table runs.

## Current Result Inventory

### Top-Level Results

`experiments/results/` currently contains `418` parsed `results_*.json` files.
The populated areas are mostly:

- `R1_*`: GCN Cora/Citeseer/Pubmed runs, plus reruns/topups.
- `R1b_*`: GAT Cora/Citeseer/Pubmed runs, plus quick validations and reruns.
- `R5`: Cora client-count scaling.
- `baseline_*`: baseline comparison runs.
- `ablation_*`: aggregation/gap ablations.

No top-level result files were found for:

- `ogbn-arxiv`
- `Texas`
- `Wisconsin`
- `Computers`
- `Photo`
- `ogbn-products`
- top-level `R4`, `R6`, or `R7` result directories

### Propagator-Eval Results

`experiments/propagator_eval/results/` is complete according to `experiments/propagator_eval/SEQUENTIAL_RUNNER_STATUS.md`.

| Phase | Dataset(s) | Type | Planned | On Disk | Clean | Notes |
|---|---|---:|---:|---:|---:|---|
| Phase 1 | Cora | Intrinsic heat-kernel reference | 1 | 46 | - | Directory includes broader historical runs. |
| Phase 2 | Cora | Intrinsic APPNP alpha sweep | 30 | 30 | 30 | Complete. |
| Phase 3 | Cora | Downstream | 140 | 140 | 137 | 3 known NaN files. |
| Phase 4 | Citeseer, Pubmed | Downstream | 280 | 280 | 280 | Complete. |
| Phase 5 | OGBN-Arxiv | Intrinsic scalability | 30 | 30 | 30 | Intrinsic only, no downstream accuracy. |
| Phase 6 | Texas, Wisconsin | Downstream heterophily | 40 | 40 | 40 | GCN only, beta `10000` only. |

See `experiments/propagator_eval/RESULTS_SUMMARY.md` for the full phase-specific summary.

## Top-Level Result Highlights

### R1: GCN Core Table

Source summary: `experiments/output/R1_consolidated.csv`.

Current consolidated rows: `33`.

Best observed rows by dataset:

| Dataset | Best setting | Reps | Mean accuracy |
|---|---|---:|---:|
| Cora | `full`, beta `1`, hop `1`, no PE | 10 | 0.8112 |
| Citeseer | `full`, beta `10`, hop `1`, no PE | 10 | 0.6982 |
| Pubmed | `full`, beta `10000`, hop `1`, no PE | 10 | 0.7792 |

Known incomplete rows in the consolidated table:

- Cora, GCN, `diffusion`, beta `10`, hop `1`, no PE: `8/10` reps.
- Citeseer, GCN, `zero_hop`, beta `1`, hop `1`, no PE: `3/10` reps.

Known missing rows from `experiments/output/completeness_R1.txt`:

- Cora, GCN, `diffusion`, beta `1`, hop `1`, no PE.
- Citeseer, GCN, `diffusion`, beta `1`, hop `1`, no PE.
- Pubmed, GCN, `zero_hop`, beta `1`, hop `1`, no PE.

Important caveat: top-level `R1` also contains OGBN-Arxiv configs. Those have no top-level downstream result artifacts at the moment. Propagator_eval Phase 5 covers OGBN-Arxiv intrinsic feature quality, not downstream node classification.

### R1b: GAT Core Table

Source summary: `experiments/output/R1b_consolidated.csv`.

Current consolidated rows: `54`.
All consolidated rows have `10/10` reps.

Best observed rows by dataset:

| Dataset | Best setting | Reps | Mean accuracy |
|---|---|---:|---:|
| Cora | `adjacency`, beta `1`, hop `2`, PE | 10 | 0.8178 |
| Citeseer | `full`, beta `1`, hop `2`, no PE | 10 | 0.6914 |
| Pubmed | `adjacency`, beta `10000`, hop `2`, no PE | 10 | 0.7936 |

`experiments/output/completeness_R1b.txt` lists missing PE rows for `zero_hop` and `full`. Those are likely not meaningful PE conditions because `zero_hop` and `full` do not use propagated positional encodings in the same way as `adjacency` and `diffusion`. Treat the `54` consolidated rows as the useful R1b table unless the experimental design explicitly requires those redundant PE labels.

### R5: Cora Client-Count Scaling

Configs:

- `experiments/configs/R5/R5_cora.yaml`
- `experiments/configs/R5/R5a_cora_adj_zero.yaml`
- `experiments/configs/R5/R5b_cora_diff_full.yaml`

Status: complete.

Expected unique conditions: `88`.
Observed unique conditions: `88`.
Observed result files: `90`.

There are two duplicate result files:

- Cora, `adjacency`, beta `10000`, clients `8`, hop `1`.
- Cora, `zero_hop`, beta `1`, clients `8`, hop `1`.

Mean accuracy ranges by method/beta across client counts:

| Method | Beta | Files | Mean | Min | Max |
|---|---:|---:|---:|---:|---:|
| `adjacency` | 1 | 11 | 0.7701 | 0.7314 | 0.8072 |
| `adjacency` | 10000 | 12 | 0.7264 | 0.6684 | 0.8072 |
| `diffusion` | 1 | 11 | 0.7564 | 0.7108 | 0.8072 |
| `diffusion` | 10000 | 11 | 0.7138 | 0.6574 | 0.8072 |
| `full` | 1 | 11 | 0.8070 | 0.8014 | 0.8128 |
| `full` | 10000 | 11 | 0.8017 | 0.7946 | 0.8078 |
| `zero_hop` | 1 | 12 | 0.6788 | 0.6238 | 0.8072 |
| `zero_hop` | 10000 | 11 | 0.6392 | 0.5762 | 0.8072 |

The `0.8072` max appearing for several methods is from the `num_clients=1` condition, where partitioning differences collapse and several methods become effectively comparable.

### Baselines and Ablations

All YAML configs under these folders have matching top-level result artifacts:

- `experiments/configs/baseline/`: `49/49` configs have results.
- `experiments/configs/ablation/`: `11/11` configs have results.
- `experiments/configs/rerun/`: rerun/topup configs have result artifacts; one Cora diffusion topup condition remains partial at `8/10` reps according to the current consolidated R1 table.

## Remaining Top-Level Experiments

This section treats `experiments/configs/` as the source of truth for top-level jobs that still need to run or be explicitly retired.

### High Priority: Scalability Suites

| Suite | Configs | Remaining conditions | Reps per condition | Notes |
|---|---|---:|---:|---|
| `S1` OGBN-Arxiv downstream | `scalability/S1_ogbn_arxiv_iid_noniid.yaml` | 8 | 5 | Hop `2`, `num_rounds=1000`, early-stopping patience `30`; beta `{10000,1}` with `{zero_hop,full,adjacency,diffusion}`. Propagator_eval Phase 5 is intrinsic only, so this is still needed for downstream accuracy. |
| `S2` Amazon Computers downstream | `scalability/S2_amazon_computers_iid_noniid.yaml` | 8 | 5 | Hop `2`, `num_rounds=1000`, early-stopping patience `30`; beta `{10000,1}` with `{zero_hop,full,adjacency,diffusion}`. |
| `S3` OGBN-Products downstream | `scalability/S3_ogbn_products_iid_noniid.yaml` | 8 | 5 | Hop `2`, `num_rounds=1000`, early-stopping patience `30`; beta `{10000,1}` with `{zero_hop,full,adjacency,diffusion}`. In code this dataset is `ogbn-products`; Amazon `Photo` is separate and is not part of the current scalability queue. |
| `R6` Texas/Wisconsin heterophily | `R6_texas.yaml`, `R6_wisconsin.yaml` | 24 | 10 | Top-level target includes beta `{10000,10,1}` and `full`; propagator_eval Phase 6 only covers beta `10000` and no `full`. |

### Covered or Probably Redundant

| Suite | Configs | Status | Notes |
|---|---|---|---|
| `R4` Cora IID/non-IID sweep | deleted from active configs | Retired | We are not running beta `100`. The remaining R4 grid is covered by `R1`/`R1b` for the main Cora IID/non-IID points. |
| `R7` Amazon Computers/Photo | `R7_*.yaml` | Superseded for scalability | The new `scalability/` configs keep Amazon Computers, drop Amazon Photo, and add OGBN-Products. |

### Medium Priority: Analysis/Ablation Suites

| Suite | Configs | Remaining conditions | Reps per condition | Notes |
|---|---:|---:|---:|---|
| `A2` PE ablation | 3 | 36 | 10 | Cora, Citeseer, Pubmed; adjacency/diffusion; PE on/off. |
| `A3` diffusion-t sweep | 2 | 2 | 5 | Cora and Pubmed diffusion sweep configs. Check whether these configs encode all intended t values before launching. |
| `A4` hop-depth sweep | 4 | 48 | 10 | Cora/Citeseer, hop 1/2, four methods, three betas. |

### Low Priority: Root Test Configs

There are 11 root-level YAML configs directly under `experiments/configs/`, mostly named `test_*`.
No result artifacts were found for these configs.

These look like validation or exploratory configs rather than paper-table experiments. Before spending GPU time on them, decide whether they should be:

- retired,
- moved into a separate `experiments/configs/archive/` area,
- or included in a formal queue with clear expected outputs.

## Overlap Notes

There is config-level overlap between top-level plans and propagator_eval, but not always result-level overlap.

### OGBN-Arxiv

- `scalability/S1_ogbn_arxiv_iid_noniid.yaml` wants downstream GCN accuracy for OGBN-Arxiv.
- Propagator_eval Phase 5 has intrinsic feature-quality results only.
- These should not be treated as duplicates.

### Amazon Computers and OGBN-Products

- `scalability/S2_amazon_computers_iid_noniid.yaml` covers Amazon Computers.
- `scalability/S3_ogbn_products_iid_noniid.yaml` covers Products as `ogbn-products`.
- Existing `R7` configs cover Amazon Computers and Amazon Photo, but the active scalability queue now targets Computers plus Products instead.

### Texas and Wisconsin

- Top-level `R6` wants downstream GCN accuracy over beta `{10000,10,1}` and methods `{zero_hop,adjacency,diffusion,full}`.
- Propagator_eval Phase 6 has downstream GCN accuracy for beta `10000` and methods `{zero_hop,adjacency,diffusion,appnp}`.
- The overlapping subset is useful evidence, but it does not fully satisfy top-level `R6`.

### Cora, Citeseer, Pubmed

There are real overlapping result concepts between top-level `R1`/`R1b` and propagator_eval Phases 3/4 for homophilic datasets.
The propagator_eval campaign adds operators not present in the original top-level tables, especially:

- `asymmetric_random_walk`
- `chebyshev_diffusion`
- `appnp`

Use the top-level consolidated CSVs for the original GCN/GAT paper tables.
Use `propagator_eval/RESULTS_SUMMARY.md` and phase raw files for the expanded operator comparison.

## Suggested Run Queue

If the goal is to finish every meaningful remaining experiment under `experiments/configs/`, use this order:

1. `scalability/S1_ogbn_arxiv_iid_noniid.yaml`.
2. `scalability/S2_amazon_computers_iid_noniid.yaml`.
3. `scalability/S3_ogbn_products_iid_noniid.yaml`.
4. `R6` Texas/Wisconsin top-level configs, if heterophily remains part of the paper story.
5. `A2`, `A3`, and `A4`, after confirming they are still part of the intended analysis.
6. Root `test_*` configs only if they are still useful.

Do not run `R4`; we are not using beta `100`, and the remaining Cora points are already covered.

Before launching, decide whether to treat the known R1 partial/missing rows as still required:

- Cora diffusion beta `10`: needs 2 more reps to reach `10/10`.
- Citeseer zero-hop beta `1`: needs 7 more reps to reach `10/10`.
- Cora diffusion beta `1`, Citeseer diffusion beta `1`, Pubmed zero-hop beta `1`: currently listed as missing in `completeness_R1.txt`.

## Files to Use

Primary status files:

- `experiments/OVERALL_EXPERIMENT_STATUS.md`
- `experiments/propagator_eval/RESULTS_SUMMARY.md`
- `experiments/propagator_eval/SEQUENTIAL_RUNNER_STATUS.md`
- `experiments/output/R1_consolidated.csv`
- `experiments/output/R1b_consolidated.csv`
- `experiments/output/completeness_R1.txt`
- `experiments/output/completeness_R1b.txt`

Primary result roots:

- `experiments/results/`
- `experiments/propagator_eval/results/`

