# Baseline Experimental Settings and Results

Canonical reference for constructing Table 1 (communication summary) and the
main accuracy tables. All numbers sourced directly from the papers cited.

---

## β convention — IMPORTANT

| β value | Partition regime | Used by |
|---------|-----------------|---------|
| β = 1 | **non-IID** (highly heterogeneous label distribution) | FedProp (primary), FedGCN, FedGAT |
| β = 100 | Mild non-IID | FedGCN only |
| β = 10,000 | **IID** (near-uniform label distribution) | FedProp, FedGCN, FedGAT |

**Note:** FedProp primary results use β=1 for all datasets **except Pubmed**. β=1 is therefore the
valid comparison point against FedGCN and FedGAT. Pubmed comparison should be noted separately.

---

## Folder contents

```
baselines/
├── README.md
├── configs/
│   ├── fedgcn_cora_citeseer.yaml
│   ├── fedgcn_ogbn_arxiv.yaml
│   ├── fedgat_cora_citeseer.yaml
│   └── fedgat_pubmed.yaml
└── results/
    ├── fedgcn_planetoid.csv         ← Cora/Citeseer from paper Table 2 (COMPLETE)
    ├── fedgcn_ogbn_arxiv.csv        ← OGBN-Arxiv from paper Table 2 (COMPLETE)
    ├── fedgcn_ogbn_products.csv     ← OGBN-Products from paper Table 2 (COMPLETE)
    └── fedgat_planetoid.csv         ← FedGAT results from paper Table 1 (COMPLETE)
```

---

## 1. FedGCN — verified settings and results

**Source:** Yao et al., arXiv 2201.12433v7, NeurIPS 2023. Numbers taken directly
from paper Table 2. Averaged over 10 runs.

### Datasets

FedGCN tests on **Cora, Citeseer, OGBN-Arxiv, OGBN-Products only**.
**Pubmed is not in the FedGCN paper.** Any FedGCN number on Pubmed in our
draft comes from Ambekar et al. (FedGAT) and must be cited accordingly.

### Partition settings

β ∈ {1, 100, 10000} for all datasets. **FedGCN never uses β=10.**
Our FedProp non-IID condition (β=10) has no directly comparable FedGCN row;
the closest match is FedGCN at β=1.

### Model and training

| Dataset | Model | Notes |
|---------|-------|-------|
| Cora, Citeseer | 2-layer GCN, 16 hidden, dropout 0.5 | Hyperparams: "Kipf & Welling (2016)" — see discrepancy note below |
| OGBN-Arxiv | 3-layer GCN, 256 hidden, BatchNorm | K=10 clients |
| OGBN-Products | 2-layer GraphSAGE, 256 hidden | **K=5 clients** (not 10) |

### Optimizer and training schedule — VERIFIED

Verified from ar5iv HTML (Section 6.1 + Appendix C.2): FedGCN uses **SGD lr=0.5**
for Cora and Citeseer. Global rounds = **300**, local steps/round = **3** (900 total
local steps). Weight decay is stated as L2 regularisation but the numeric value is
not rendered in the HTML. FedProp uses SGD lr=0.5 with 400 rounds (1200 total steps),
so **optimizer and LR match; training budget does not**.

### Cora results (Table 2)

| Method | β=1 (non-IID) | β=100 | β=10000 (IID) |
|--------|--------------|-------|--------------|
| Centralized GCN | 0.8069 ± 0.0065 | — | — |
| FedGCN-0hop | 0.6502 ± 0.0127 | 0.5958 ± 0.0176 | 0.5992 ± 0.0226 |
| BDS-GCN | 0.7598 ± 0.0143 | 0.7467 ± 0.0117 | 0.7479 ± 0.0180 |
| FedSage+ | 0.8026 ± 0.0054 | 0.7942 ± 0.0075 | 0.7960 ± 0.0075 |
| FedGCN-1hop | 0.8100 ± 0.0066 | 0.8009 ± 0.0070 | 0.8009 ± 0.0077 |
| FedGCN-2hop | 0.8064 ± 0.0043 | 0.8084 ± 0.0051 | 0.8087 ± 0.0061 |

### Citeseer results (Table 2)

| Method | β=1 (non-IID) | β=100 | β=10000 (IID) |
|--------|--------------|-------|--------------|
| Centralized GCN | 0.6914 ± 0.0051 | — | — |
| FedGCN-0hop | 0.6170 ± 0.0118 | 0.5841 ± 0.0168 | 0.5841 ± 0.0138 |
| BDS-GCN | 0.6709 ± 0.0184 | 0.6596 ± 0.0128 | 0.6582 ± 0.0100 |
| FedSage+ | 0.6977 ± 0.0097 | 0.6856 ± 0.0121 | 0.6880 ± 0.0086 |
| FedGCN-1hop | 0.7006 ± 0.0071 | 0.6891 ± 0.0067 | 0.6930 ± 0.0069 |
| FedGCN-2hop | 0.6933 ± 0.0067 | 0.6953 ± 0.0069 | 0.6948 ± 0.0032 |

### OGBN-Arxiv results (Table 2)

| Method | β=1 (non-IID) | β=100 | β=10000 (IID) |
|--------|--------------|-------|--------------|
| Centralized GCN | 0.7000 ± 0.0082 | — | — |
| FedGCN-0hop | 0.5981 ± 0.0094 | 0.5809 ± 0.0017 | 0.5804 ± 0.0015 |
| BDS-GCN | 0.6769 ± 0.0086 | 0.6689 ± 0.0024 | 0.6688 ± 0.0015 |
| FedSage+ | 0.7053 ± 0.0073 | 0.6921 ± 0.0014 | 0.6918 ± 0.0024 |
| FedGCN-1hop | 0.7101 ± 0.0078 | 0.6989 ± 0.0038 | 0.7004 ± 0.0031 |
| FedGCN-2hop | 0.7120 ± 0.0075 | 0.6972 ± 0.0075 | 0.7017 ± 0.0081 |

### OGBN-Products results (Table 2) — K=5 clients

| Method | β=1 (non-IID) | β=100 | β=10000 (IID) |
|--------|--------------|-------|--------------|
| Centralized GCN | 0.7058 ± 0.0008 | — | — |
| FedGCN-0hop | 0.6789 ± 0.0031 | 0.6580 ± 0.0008 | 0.6580 ± 0.0008 |
| BDS-GCN | 0.6996 ± 0.0019 | 0.6952 ± 0.0012 | 0.6952 ± 0.0009 |
| FedSage+ | 0.7044 ± 0.0017 | 0.7047 ± 0.0009 | 0.7051 ± 0.0006 |
| FedGCN-1hop | 0.7049 ± 0.0016 | 0.7057 ± 0.0003 | 0.7057 ± 0.0004 |
| FedGCN-2hop | 0.7053 ± 0.0020 | 0.7057 ± 0.0009 | 0.7055 ± 0.0006 |

---

## 2. FedGAT — settings (results still needed)

**Source:** Ambekar et al., arXiv 2412.16144. Evaluates Cora, Citeseer, Pubmed.

| Dataset | Partition | Model | Optimizer | Approx |
|---------|-----------|-------|-----------|--------|
| Cora, Citeseer | β=1/10000; K=10 main | 2-layer GAT, 8×8 heads, dropout 0.6 | Adam lr≈0.005, wd=5e-4 | Chebyshev degree 16 |
| Pubmed | β=1/10000; K=10 main | GAT, **8-head output** | Adam lr≈0.01, wd=5e-4 | Chebyshev degree 16 |

Results in `results/fedgat_planetoid.csv` are complete — populated from
FedGAT paper Table 1 (Ambekar et al. arXiv 2412.16144).

---

## 3. Sourcing map

| Dataset | FedGCN original (Yao et al.) | FedGAT (Ambekar et al.) | For our Table 2 (GCN) | For our Table 3 (GAT) |
|---------|:-:|:-:|---|---|
| Cora | ✓ (complete) | ✓ | Use FedGCN original | Use FedGAT |
| Citeseer | ✓ (complete) | ✓ | Use FedGCN original | Use FedGAT |
| Pubmed | **absent** | ✓ | Mark as "FedGAT protocol" | Use FedGAT |
| OGBN-Arxiv | ✓ (complete) | absent | Use FedGCN original | N/A |
| OGBN-Products | ✓ (K=5) | absent | Note K=5 mismatch | N/A |

---

## 4. Open issues for the paper draft

### ~~Issue 1 — β mismatch between FedProp and FedGCN~~ RESOLVED
FedProp primary results use **β=1** (non-IID) — same condition as FedGCN and FedGAT —
so direct comparison is valid. **Exception: Pubmed** uses a different β; do not
compare FedProp Pubmed results against FedGCN/FedGAT β=1 rows without noting this.

### ~~Issue 2 — FedGCN optimizer unverified~~ RESOLVED
Verified from ar5iv HTML: FedGCN uses **SGD lr=0.5** for Cora/Citeseer, 300 rounds,
3 local steps/round. Weight decay value still not rendered in HTML but L2 is stated.
FedProp also uses SGD lr=0.5 — **optimizer and LR match**.

### Issue 3 — FedGCN Pubmed provenance
Any "FedGCN on Pubmed" number in our draft comes from Ambekar et al. (FedGAT),
not from the original FedGCN paper. The citation must reflect this.

### ~~Issue 4 — FedGAT results entirely missing~~ RESOLVED
`results/fedgat_planetoid.csv` now populated from FedGAT paper Table 1 for
Cora, Citeseer, and Pubmed × {Centralized GAT/GCN, FedGAT, DistGAT, FedGCN-1hop}
× β={1, 10000}. Centralized models have peak accuracy only (no std in paper).
