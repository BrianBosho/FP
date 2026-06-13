# FedProp vs FedGCN — Settings Comparison

Per-dataset tables showing which settings match and which differ.
Legend: ✓ = same, ✗ = different, ? = value not reported in paper.

Sources:
- FedGCN: Yao et al. arXiv 2201.12433v7 — settings verified from ar5iv HTML (Section 6.1 + Appendix C.2)
- FedProp: `experiments/configs/planetoid/` and `experiments/configs/large/`

---

## Cora

| Setting | FedGCN | FedProp | Match |
|---------|--------|---------|-------|
| Graph (nodes / edges / feat / classes) | 2708 / 5429 / 1433 / 7 | same | ✓ |
| Dataset split (train / val / test) | 140 / 500 / 1000 (Planetoid public) | same | ✓ |
| Partitioning scheme | Dirichlet Dir(β) | Dirichlet Dir(β) | ✓ |
| β values tested | 1, **100**, 10000 | 1, **10**, 10000 | ✗ middle β |
| Num clients | 10 | 10 | ✓ |
| Model | 2-layer GCN | 2-layer GCN | ✓ |
| Hidden dim | 16 | 16 | ✓ |
| Activation | ReLU (layer 1), Softmax (layer 2) | ReLU | ✓ |
| Normalization | Local adjacency normalised | Local adjacency normalised | ✓ |
| Dropout | 0.5 | 0.5 | ✓ |
| Optimizer | **SGD** | **SGD** | ✓ |
| Learning rate | **0.5** | **0.5** | ✓ |
| Weight decay | L2 stated; value not in paper | 0.0005 | ? |
| Global rounds | **300** | **400** | ✗ |
| Local steps / round | **3** | **3** | ✓ |
| Total local steps | **900** | **1200** | ✗ |
| Aggregation | FedAvg | FedAvg (weighted by local size) | ✓ |
| Runs averaged | 10 | 10 | ✓ |
| Early stopping patience | not reported | 30 | ? |

**Key differences:** middle β (100 vs 10); training budget (300 vs 400 rounds = 900 vs 1200 total local steps).

---

## Citeseer

| Setting | FedGCN | FedProp | Match |
|---------|--------|---------|-------|
| Graph (nodes / edges / feat / classes) | 3327 / 4732 / 3703 / 6 | same | ✓ |
| Dataset split (train / val / test) | 120 / 500 / 1000 (Planetoid public) | same | ✓ |
| Partitioning scheme | Dirichlet Dir(β) | Dirichlet Dir(β) | ✓ |
| β values tested | 1, **100**, 10000 | 1, **10**, 10000 | ✗ middle β |
| Num clients | 10 | 10 | ✓ |
| Model | 2-layer GCN | 2-layer GCN | ✓ |
| Hidden dim | 16 | 16 | ✓ |
| Activation | ReLU (layer 1), Softmax (layer 2) | ReLU | ✓ |
| Normalization | Local adjacency normalised | Local adjacency normalised | ✓ |
| Dropout | 0.5 | 0.5 | ✓ |
| Optimizer | SGD | SGD | ✓ |
| Learning rate | 0.5 | 0.5 | ✓ |
| Weight decay | L2 stated; value not in paper | 0.0005 | ? |
| Global rounds | 300 | 400 | ✗ |
| Local steps / round | 3 | 3 | ✓ |
| Total local steps | 900 | 1200 | ✗ |
| Aggregation | FedAvg | FedAvg (weighted) | ✓ |
| Runs averaged | 10 | 10 | ✓ |
| Early stopping patience | not reported | 20 | ? |

**Key differences:** same as Cora — middle β and training budget.

---

## Pubmed

Pubmed is **absent from the original FedGCN paper**. Any FedGCN-on-Pubmed numbers
come from Ambekar et al. (FedGAT) re-running FedGCN under their own protocol.
The comparison below is FedProp vs that re-run.

| Setting | FedGCN (Ambekar re-run) | FedProp | Match |
|---------|------------------------|---------|-------|
| Graph (nodes / edges / feat / classes) | 19717 / 44338 / 500 / 3 | same | ✓ |
| Dataset split (train / val / test) | 60 / 500 / 1000 (Planetoid public) | same | ✓ |
| Partitioning scheme | Dirichlet Dir(β) | Dirichlet Dir(β) | ✓ |
| β values tested | 1, 10000 (FedGAT protocol) | 1, **10**, 10000 | ✗ FedGAT uses β=1/10000 only |
| Num clients | 10 | 10 | ✓ |
| Model | 2-layer GCN (assumed same as Cora/Citeseer) | 2-layer GCN | ✓ |
| Hidden dim | 16 (assumed) | 16 | ✓ |
| Optimizer | SGD lr=0.5 (assumed, Ambekar re-run) | **Adam lr=0.01** | ✗ |
| Weight decay | not reported | 0.0005 | ? |
| Global rounds | not reported | 400 | ? |
| Local steps / round | not reported | 3 | ? |
| Aggregation | FedAvg | FedAvg (weighted) | ✓ |
| Runs averaged | 10 | 10 | ✓ |

**Key notes:** FedProp uses Adam lr=0.01 for Pubmed (different from SGD lr=0.5 on Cora/Citeseer).
The FedGCN-on-Pubmed baseline settings are not independently stated by Ambekar et al.,
so the optimizer match is uncertain. Cite as Ambekar et al., not Yao et al.

---

## OGBN-ArXiv

| Setting | FedGCN | FedProp | Match |
|---------|--------|---------|-------|
| Graph (nodes / edges / feat / classes) | 169343 / 1166243 / 128 / 40 | same | ✓ |
| Dataset split | OGB standard split | OGB standard split | ✓ |
| Partitioning scheme | Dirichlet Dir(β) | Dirichlet Dir(β) | ✓ |
| β values tested | 1, **100**, 10000 | 1, **10**, 10000 | ✗ middle β |
| Num clients | 10 | 10 | ✓ |
| Model | 3-layer GCN, 256 hidden, BatchNorm | 3-layer GCN, 256 hidden, BatchNorm | ✓ |
| Dropout | follows OGB/Hu et al. | 0.5 | ? |
| Optimizer | follows OGB/Hu et al. | Adam lr=0.01 | ? |
| Weight decay | follows OGB/Hu et al. | 0 | ? |
| Global rounds | **600** | **200** | ✗ |
| Local steps / round | not stated | 3 | ? |
| Aggregation | FedAvg | FedAvg (weighted) | ✓ |
| Runs averaged | 10 | **5** | ✗ |

**Key differences:** FedProp uses 3× fewer rounds (200 vs 600); 5 runs vs 10; middle β differs.

---

## Summary of differences

| Dimension | FedGCN | FedProp | Status |
|-----------|--------|---------|--------|
| Optimizer (Cora/Citeseer) | SGD lr=0.5 | SGD lr=0.5 | ✓ Resolved — they match |
| Optimizer (Pubmed) | SGD lr=0.5 (assumed) | Adam lr=0.01 | ✗ Different; note in paper |
| Middle β (all datasets) | β=100 | β=10 | ✗ Not directly comparable |
| Rounds (Cora/Citeseer) | 300 | 400 | ✗ FedProp trains 33% longer |
| Rounds (OGBN-ArXiv) | 600 | 200 | ✗ FedProp trains 3× shorter |
| Runs (OGBN-ArXiv) | 10 | 5 | ✗ Higher variance on FedProp |
| Weight decay | stated but value not in paper | 0.0005 (Cora/Citeseer/Pubmed), 0 (ArXiv) | ? Cannot confirm match |
| Pubmed source | absent from FedGCN paper | present | Must cite Ambekar et al. |
