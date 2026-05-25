# Heterophilic GCN Reruns

## Table A — Main FedProp heterophily limitation runs (paper tables)

Datasets: **Texas** and **Wisconsin** (Geom-GCN 60/20/20 split).

| Key | Value |
|---|---|
| model | GCN, 2 layers, hidden 32, no norm, dropout 0.5 |
| optimizer | Adam, lr 0.01, WD 5e-4 |
| FedProp | FedAvg weighted, K=10, 1 local epoch/round, 200 rounds |
| beta | 10 (non-IID), 10000 (IID) |
| early stop | 10 rounds patience |
| seeds | 10 |
| PE | disabled |
| Split | Geom-GCN 60/20/20 |

Configs: `texas_hop1.yaml`, `wisconsin_hop1.yaml`

## Table B — Optional appendix stress-test runs (Platonov et al.)

Datasets: **Minesweeper**, **Roman-empire**, **Amazon-ratings** (Platonov benchmark splits).

| Key | Value |
|---|---|
| model | GCN, 5 layers, hidden 512, LayerNorm, dropout 0.2 |
| optimizer | AdamW, lr 3e-5, WD 0 |
| FedProp | FedAvg weighted, K=10, 1 local epoch/round, 200 rounds |
| beta | 10 (non-IID), 10000 (IID) |
| early stop | 10 rounds patience |
| seeds | 10 |
| PE | disabled |

Configs: `minesweeper_hop1.yaml`, `roman_empire_hop1.yaml`, `amazon_ratings_hop1.yaml`

## FedProp shared settings (all runs)

| Component | Setting |
|---|---|
| Aggregation | FedAvg weighted by local node count |
| Clients | K=10 |
| Local epochs/round | 1 |
| Global rounds | 200 |
| FedProp-Adj | Normalized adjacency, T=50 (`num_iterations: 50`) |
| FedProp-Diff | I − hL, h=0.1, T=50 (`diffusion_t: 0.1`, `num_iterations: 50`) |
| Boundary reset | Enabled |
| Accessible radius | L=1 (`hop: 1`) |
| PE | Disabled (`use_pe: [false]`) |
| Report | mean ± std |

Results land under:

```text
experiments/results/current/heterophilic/<dataset>/gcn/<hop>/
```