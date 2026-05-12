# GCN Experimental Settings Across Datasets

This file records the dataset-wise GCN settings used by the FedProp Track A
experiments.

## Source Of Values

The values come from two local sources:

1. `FedProp_Experimental_Design_Locked.md`, especially Section 5,
   **Hyperparameter Lock**. This is the scientific source of truth for the
   architecture, optimizer, learning rate, weight decay, early-stopping
   patience, and stated justification.
2. `experiments/configs/**.yaml`, which is the executable implementation of
   those locked values. The configs are loaded through
   `src/fedgnn/utils/config.py`, which merges each experiment YAML with
   `conf/base.yaml` and normalizes nested `training:` values into the top-level
   fields used by the trainer.

No values in this file should be treated as tuned post hoc. If a value changes,
the locked design and all affected executable configs should be updated
together, and affected runs should be rerun.

## Important Epoch/Round Interpretation

The locked design's Section 5 table lists max training epochs for the
non-federated backbone setting, for example `600 max + ES patience 10` for
Planetoid GCN. The executable federated configs use the federated protocol from
the locked design:

- `num_rounds: 200`
- `epochs: 1` local epoch per communication round
- early-stopping patience as listed per dataset

So the executable setting is not `600` local epochs. It is `200` global FL
rounds with `1` local epoch per round.

## Dataset-Wise GCN Settings

| Dataset | Role | Executable model key | Layers | Hidden | Dropout | Normalization | Optimizer | LR | WD | Local epochs / round | FL rounds | ES patience | Source config(s) |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| Cora | Main + sweeps/appendix | `GCN` | 2 | 16 | 0.5 | none | SGD | 0.5 | 0.0005 | 1 | 200 | 10 | `experiments/configs/R1/R1_cora.yaml`; reused by R4/R5/A2/A3/A4 Cora configs |
| Citeseer | Main + appendix | `GCN` | 2 | 16 | 0.5 | none | SGD | 0.5 | 0.0005 | 1 | 200 | 10 | `experiments/configs/R1/R1_citeseer.yaml`; reused by A2/A4 Citeseer configs |
| Pubmed | Main + appendix | `GCN` | 2 | 16 | 0.5 | none | Adam | 0.01 | 0.0005 | 1 | 200 | 10 | `experiments/configs/R1/R1_pubmed.yaml`; reused by A2/A3 Pubmed configs |
| OGBN-Arxiv | Main conditional | `GCN_arxiv` | 3 | 256 | 0.5 | batch | Adam | 0.01 | 0 | 1 | 200 | 20 | `experiments/configs/R1/R1_ogbn_arxiv.yaml` |
| Amazon-Computers | Appendix A1 | `GCN` | 2 | 64 | 0.5 | none | Adam | 0.01 | 0.0005 | 1 | 200 | 10 | `experiments/configs/A1/A1_amazon_computers.yaml` |
| Amazon-Photo | Appendix A1 | `GCN` | 2 | 64 | 0.5 | none | Adam | 0.01 | 0.0005 | 1 | 200 | 10 | `experiments/configs/A1/A1_amazon_photos.yaml` |
| Texas | Main limitation R6 | `GCN` | 2 | 32 | 0.5 | none | Adam | 0.01 | 0.0005 | 1 | 200 | 20 | `experiments/configs/R6/R6_texas.yaml` |
| Wisconsin | Main limitation R6 | `GCN` | 2 | 32 | 0.5 | none | Adam | 0.01 | 0.0005 | 1 | 200 | 20 | `experiments/configs/R6/R6_wisconsin.yaml` |

## Locked Design Justifications

These justifications are copied conceptually from
`FedProp_Experimental_Design_Locked.md` Section 5:

| Dataset | Locked-design justification |
|---|---|
| Cora | Kipf & Welling-style GCN architecture; SGD/lr=0.5 from the original codebase. |
| Citeseer | Same as Cora for Planetoid-family consistency. |
| Pubmed | Kipf & Welling defaults, with Adam/lr=0.01 for the larger Pubmed scale. |
| OGBN-Arxiv | OGB baseline-style GCN: 3 layers, hidden 256, BatchNorm, Adam/lr=0.01, wd=0. |
| Amazon-Computers | Community-standard GCN setting for dense co-purchase graphs. |
| Amazon-Photo | Same protocol as Amazon-Computers. |
| Texas | Geom-GCN-style heterophilic reference setting; small graph with moderate hidden size. |
| Wisconsin | Same protocol as Texas. |

## Shared GCN Federated Protocol

These settings are common unless a specific experiment sweeps the value:

| Setting | Value | Notes |
|---|---|---|
| Primary clients | `10` | R5 additionally sweeps `K in {1, 5, 10, 20}` on Cora. |
| Primary partitions | `beta in {10000, 10}` | IID-like and non-IID. R4 additionally includes `100` and `1`. |
| Aggregation | `fedavg_weighted` | Weighted by client training sample count. |
| Main methods | `zero_hop`, `adjacency`, `diffusion` | Centralised and FedProp-Full are scheduled as explicit runner variants where needed. |
| FedProp iterations | `num_iterations: 50` | Main locked setting. A3 sweeps `T in {10, 25, 50, 100}`. |
| Diffusion step | `diffusion_t: 0.1` | Main FedProp Diff setting. |
| Positional encoding | `use_pe: false` for main GCN rows | A2 explicitly compares PE variants. |
| Evaluation surface | `client_test_graphs` for multi-client runs | The aggregated model is tested on the same preprocessed feature distribution as training. Centralised/single-client runs use the full graph. |
| Result seeds | Usually `10` repetitions | OGBN-Arxiv uses `5` repetitions per the locked conditional run matrix. |

## Current Verification

The following command validates that the executable configs resolve these values:

```bash
/home/bosho/.conda/envs/fedgnn/bin/python experiments/validate_configs.py --strict-datasets
```

Current status: all 28 Track A configs validate with `0` errors and `0`
warnings.
