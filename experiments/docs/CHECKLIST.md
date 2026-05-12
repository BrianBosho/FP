# FedProp Experiment Checklist

## Environment & Prerequisites

### Conda Environment
All experiments must be run inside the `fedgnn` conda environment.
```bash
conda activate fedgnn
# Or use the full path if conda init is not configured:
/home/bosho/.conda/envs/fedgnn/bin/python <script>
```
- **Env path:** `/home/bosho/.conda/envs/fedgnn/`
- **Python:** 3.12.13
- **PyTorch:** 2.4.1+cu121

### GPU (Shared)
This machine has a **shared** NVIDIA L40-48Q GPU (47.7 GB VRAM, CUDA 12.4).
- The GPU is shared with other users — expect some VRAM to be in use already.
- Currently ~19 GB is used by another process. Plan experiments accordingly and check available memory before launching large runs.
- Check GPU status before runs: `nvidia-smi`
- GPU access is confirmed working from the `fedgnn` env (`torch.cuda.is_available() = True`).

### Datasets
Datasets live at `/home/bosho/FP/datasets/`. Status:

| Dataset | Location | Status | Action Needed |
|---------|----------|--------|---------------|
| Cora | `datasets/cora/Cora/` | ✅ Ready (raw + processed) | None |
| Citeseer | `datasets/citeseer/Citeseer/` | ✅ Ready (raw + processed) | None |
| Pubmed | `datasets/pubmed/` | ❌ Empty | Will auto-download on first run via PyG |
| OGBN-Arxiv | `datasets/ogbn_arxiv/` | ❌ Empty | Will auto-download on first run via OGB |
| Amazon-Computers | `datasets/amazon/computers/` | ❌ Empty | Will auto-download on first run via PyG |
| Amazon-Photo | `datasets/amazon/photo/` | ❌ Empty | Will auto-download on first run via PyG |

**Note:** Pubmed, OGBN-Arxiv, and Amazon datasets will be downloaded automatically by PyTorch Geometric / OGB on first use. Ensure the machine has internet access on first run.

---

**Source of truth:** `FedProp_Experimental_Design_Locked.md` | `experiments/docs/FedGCN_params_hyperparams.md` | `experiments/docs/GAT_FedGAT_params_hyperparams.md`
**Config validation:** ✅ All 35 configs validated (0 errors) — 7 new 2-hop configs added

---

## 🟢 R1 — Core GCN Accuracy Table

**Claim:** A (zero-communication recovery)  
**Datasets:** Cora, Citeseer, Pubmed + OGBN-Arxiv (conditional)  
**Methods:** Centralised, FedProp-Full, FedProp-Zero, FedProp (Adj), FedProp (Diff), FedGCN  
**Hop variants:** 1-hop and 2-hop  
**Beta:** β=10000 (IID) and β=10 (non-IID) — **NOT β=1** (β=1 is R4 only)  
**Paper placement:** Table 1 (main paper)

### How each config produces its atomic runs

For Cora/Citeseer/Pubmed (10 seeds per config):
```
Standard variant (FedProp methods):
  3 methods (zero_hop, adjacency, diffusion)
  × 3 betas (10000, 10, 1)
  × 10 seeds = 90

Centralised variant (1 client, full data):
  3 betas × 10 seeds = 30

FedProp-Full variant (feature oracle):
  3 betas × 10 seeds = 30

Per-hop subtotal: 90 + 30 + 30 = 150
```

For OGBN-Arxiv (5 seeds per config):
```
  3 methods × 3 betas × 5 seeds = 45 (standard)
  3 betas × 5 seeds = 15 (centralised)
  3 betas × 5 seeds = 15 (fedprop_full)
Per-hop subtotal: 45 + 15 + 15 = 75
```

### R1 Sub-tasks

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | R1 Cora GCN (L=1) | `configs/R1/R1_cora.yaml` | 150 (90+30+30) | ⏳ PARTIAL — zero_hop ✅ all betas; adjacency ❌; diffusion ❌; full ❌ |
| 2 | R1 Cora GCN (L=2) | `configs/R1/R1_cora_2hop.yaml` | 150 | ⬜ NOT STARTED |
| 3 | R1 Citeseer GCN (L=1) | `configs/R1/R1_citeseer.yaml` | 150 | ⏳ PARTIAL — zero_hop ✅ all betas; full ❌ (L=1); adjacency ✅ β=10000; diffusion ❌ |
| 4 | R1 Citeseer GCN (L=2) | `configs/R1/R1_citeseer_2hop.yaml` | 150 | ⏳ PARTIAL — zero_hop ✅ all betas; full ✅ all betas; adjacency ❌; diffusion ❌ |
| 5 | R1 Pubmed GCN (L=1) | `configs/R1/R1_pubmed.yaml` | 150 | ⬜ NOT STARTED |
| 6 | R1 Pubmed GCN (L=2) | `configs/R1/R1_pubmed_2hop.yaml` | 150 | ⬜ NOT STARTED |
| 7 | R1 OGBN-Arxiv GCN (L=1) | `configs/R1/R1_ogbn_arxiv.yaml` | 75 | ⬜ NOT STARTED |
| 8 | R1 OGBN-Arxiv GCN (L=2) | `configs/R1/R1_ogbn_arxiv_2hop.yaml` | 75 | ⬜ NOT STARTED |
| 9 | FedGCN (1-hop) baseline | `baselines/fedgcn/` | — | ⬜ NOT IMPLEMENTED |

**R1 Total:** 1,050 atomic runs (Track A) + FedGCN (Track B)

**R1 Launch:**
```bash
python experiments/run.py --track fedprop --result R1
```

---

## 🟢 R1b — Core GAT Accuracy Table

**Claim:** B (model-agnosticity)  
**Datasets:** Cora, Citeseer, Pubmed  
**Methods:** Centralised GAT, FedProp-GAT-Full/Zero/Adj/Diff, FedGAT  
**Hop variants:** 1-hop and 2-hop  
**Beta:** β=10000 (IID) and β=10 (non-IID)  
**Paper placement:** Table 2 (main paper)

### R1b Sub-tasks

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | R1b Cora GAT (L=1) | `configs/R1b/R1b_cora.yaml` | 150 | ⬜ NOT STARTED |
| 2 | R1b Cora GAT (L=2) | `configs/R1b/R1b_cora_2hop.yaml` | 150 | ⬜ NOT STARTED |
| 3 | R1b Citeseer GAT (L=1) | `configs/R1b/R1b_citeseer.yaml` | 150 | ⬜ NOT STARTED |
| 4 | R1b Citeseer GAT (L=2) | `configs/R1b/R1b_citeseer_2hop.yaml` | 150 | ⬜ NOT STARTED |
| 5 | R1b Pubmed GAT (L=1) | `configs/R1b/R1b_pubmed.yaml` | 150 | ⬜ NOT STARTED |
| 6 | R1b Pubmed GAT (L=2) | `configs/R1b/R1b_pubmed_2hop.yaml` | 150 | ⬜ NOT STARTED |
| 7 | FedGAT baseline | `baselines/fedgat/` | — | ⬜ NOT IMPLEMENTED |

**R1b Total:** 900 atomic runs (Track A) + FedGAT (Track B)

**R1b Launch:**
```bash
python experiments/run.py --track fedprop --result R1b
```

---

## 🔵 R2 — Accuracy vs. Communication (Figure 1)

Post-hoc from R1/R1b runs — no new runs needed.

| Task | Data source | Status |
|------|-------------|--------|
| Plot Cora accuracy vs comm | R1 Cora (L=1) | ⬜ |
| Plot OGBN-Arxiv accuracy vs comm | R1 OGBN-Arxiv (L=1) | ⬜ |
| Add FedGCN 0/1/2-hop points | Track B | ⬜ |

---

## 🟡 R3 — Recovery / Gap-Closed Bar Plot (Figure 2)

Post-hoc from R1 runs — no new runs needed.

| Task | Data source | Status |
|------|-------------|--------|
| Bar plot: Zero → Diff → Full → Centralised | R1 Cora/Citeseer/Pubmed | ⬜ |

---

## 🟡 R4 — IID ↔ Non-IID Sweep (Figure 3)

**Claim:** C (partition robustness)  
**Dataset:** Cora only  
**Beta sweep:** β ∈ {10000, 100, 10, 1}  
**Methods:** FedProp (Diff), FedProp-Zero, FedProp-Full, FedGCN

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | R4 Cora β sweep | `configs/R4/R4_cora.yaml` | 160 (4 betas × 4 methods × 10 seeds) | ⬜ |

**⚠️ Note:** R4 sweeps β ∈ {10000, 100, 10, 1} on Cora only. R1/R1b use all 3 betas for all datasets.

**R4 Launch:**
```bash
python experiments/run.py --track fedprop --result R4
```

---

## 🟡 R5 — Client-Count Scaling (Figure 4)

**Claim:** C (partition robustness)  
**Dataset:** Cora only  
**K sweep:** K ∈ {1, 5, 10, 20}  
**Methods:** FedProp (Diff), FedProp-Zero, FedGCN

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | R5 Cora K scaling | `configs/R5/R5_cora.yaml` | 240 (2 methods × 3 betas × 4 K values × 10 seeds) | ⬜ |

**R5 Launch:**
```bash
python experiments/run.py --track fedprop --result R5
```

---

## 🟠 R6 — Heterophilic Limitation (Table 3)

**Claim:** D (homophily-dependent limitation)  
**Datasets:** Texas (h=0.11), Wisconsin (h=0.20)  
**Methods:** Centralised GCN, FedProp-Full/Zero/Diff, FedGCN

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | R6 Texas | `configs/R6/R6_texas.yaml` | 150 (3 betas × 3 methods × 10 seeds, per hop) | ⬜ |
| 2 | R6 Wisconsin | `configs/R6/R6_wisconsin.yaml` | 150 | ⬜ |
| 3 | FedGCN baseline | `baselines/fedgcn/` | — | ⬜ |

**R6 Note:** Homophily ratio must be reported in table header.

---

## 🟣 Appendix Experiments

### A1 — Amazon Extended Validation

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | A1 Amazon-Computers | `configs/A1/A1_amazon_computers.yaml` | 150 per config (90+30+30) | ⬜ |
| 2 | A1 Amazon-Photos | `configs/A1/A1_amazon_photos.yaml` | 150 | ⬜ |

### A2 — Positional Encoding Ablation

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | A2 Cora | `configs/A2/A2_cora.yaml` | 120 per config (3 betas × 2 loaders × 2 PE × 10 seeds) | ⬜ |
| 2 | A2 Citeseer | `configs/A2/A2_citeseer.yaml` | 120 | ⬜ |
| 3 | A2 Pubmed | `configs/A2/A2_pubmed.yaml` | 120 | ⬜ |

### A3 — Propagation Depth Sensitivity

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | A3 Cora T∈{10,25,50,100} | `configs/A3/A3_cora_*.yaml` | 20 | ⬜ |
| 2 | A3 Pubmed T∈{10,25,50,100} | `configs/A3/A3_pubmed_*.yaml` | 20 | ⬜ |

**⚠️ A3 beta:** Configs include β=10000 (IID) only. Locked design says IID only. OK.

### A4 — 1-hop vs 2-hop (Privacy Discussion)

**Note:** Hop variants covered inside R1/R1b. A4 is for privacy discussion (diffusion only, both hops).

| # | Task | Config | Atomic Runs | Status |
|---|------|--------|-------------|--------|
| 1 | A4 Cora L=1, L=2 | `configs/A4/A4_cora*.yaml` | 60 total (30 per hop: 3 betas × 1 loader × 10 seeds) | ⬜ |
| 2 | A4 Citeseer L=1, L=2 | `configs/A4/A4_citeseer*.yaml` | 60 total | ⬜ |

---

## 📋 Track B — Competitor Baselines (Required for paper)

| Baseline | Required in | Status | Notes |
|----------|-------------|--------|-------|
| FedGCN (1-hop) | R1, R2, R4, R5, R6, A1 | ⬜ Not implemented | Main competitor |
| FedGCN (2-hop) | R2 only | ⬜ Not implemented | Communication trade-off |
| FedGAT | R1b, R2 | ⬜ Not implemented | GAT-specific competitor |
| FedCog estimate | R2 (optional) | ⬜ Not required | Communication comparison |

---

## ✅ Completion Criteria

Before declaring R1/R1b complete, ALL must pass:

- [ ] All 8 R1 configs run to completion (1,050 atomic runs)
- [ ] All 6 R1b configs run to completion (900 atomic runs)
- [ ] FedGCN baseline implemented and runs
- [ ] FedGAT baseline implemented and runs
- [ ] Per-seed raw results saved (not just mean/std)
- [ ] Table 1 and Table 2 generated with provenance sidecar
- [ ] Missing rows explicit as `MISSING` if any
- [ ] Communication costs computed for Figure 1

---

## 🚀 Quick Start

**Validate all configs:**
```bash
/home/bosho/.conda/envs/fedgnn/bin/python experiments/validate_configs.py
```

**Check current status:**
```bash
/home/bosho/.conda/envs/fedgnn/bin/python experiments/run.py --status
```

**Analyze results (after running):**
```bash
/home/bosho/.conda/envs/fedgnn/bin/python experiments/analyze.py --status
/home/bosho/.conda/envs/fedgnn/bin/python experiments/analyze.py --result R1
/home/bosho/.conda/envs/fedgnn/bin/python experiments/analyze.py --result R1b
/home/bosho/.conda/envs/fedgnn/bin/python experiments/analyze.py --figure 2
```

**Run R1 (full):**
```bash
python experiments/run.py --track fedprop --result R1
```

**Run R1b (full):**
```bash
python experiments/run.py --track fedprop --result R1b
```
