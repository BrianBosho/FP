# Preflight Checklist: OGBN-Arxiv, Amazon-Computers, OGBN-Products

> Run these checks in order before committing to full experiment runs.
> Status column: ✅ done · ⚠️ needs attention · ❌ blocker · 🔲 not yet run

---

## Dataset Scale Reference

| Dataset         | Nodes      | Edges       | Features | Classes | Size on disk | Status             |
|-----------------|------------|-------------|----------|---------|-------------|---------------------|
| OGBN-Arxiv      | 169,343    | 1,166,243   | 128      | 40      | 183 MB      | ✅ Downloaded       |
| Amazon-Computers| 13,752     | 491,722     | 767      | 10      | 79 MB       | ✅ Downloaded       |
| OGBN-Products   | 2,449,029  | 61,859,140  | 100      | 47      | ~8 GB       | ❌ Not downloaded   |

---

## 0. Environment Baseline (run once, record results)

- [ ] **0.1 GPU inventory** — `nvidia-smi` → record total VRAM per GPU and count  
- [ ] **0.2 CPU RAM** — `free -h` → record available RAM (need ≥32 GB for Products)  
- [ ] **0.3 Disk space** — `df -h /home/shared-space` → need ≥15 GB free for Products download  
- [ ] **0.4 PyTorch / CUDA version** — `python -c "import torch; print(torch.__version__, torch.version.cuda)"`  
- [ ] **0.5 OGB / PyG versions** — `pip show ogb torch-geometric` → confirm compatibility  
- [ ] **0.6 Ray version** — `python -c "import ray; print(ray.__version__)"` → confirm ≥2.x  
- [ ] **0.7 wandb auth** — `wandb status` → confirm logged in, project `FGL4` accessible  

---

## 1. Dataset Download & Integrity

### OGBN-Arxiv (already downloaded)
- [ ] **1.1** Verify raw files exist: `ls /home/shared-space/fedgnn-datasets/ogbn_arxiv/ogbn_arxiv/raw/`
- [ ] **1.2** Verify processed files exist: `ls /home/shared-space/fedgnn-datasets/ogbn_arxiv/ogbn_arxiv/processed/`
- [ ] **1.3** Quick load smoke: `python -c "from ogb.nodeproppred import PygNodePropPredDataset; d=PygNodePropPredDataset('ogbn-arxiv', root='/home/shared-space/fedgnn-datasets/ogbn_arxiv'); print(d[0])"`

### Amazon-Computers (already downloaded)
- [ ] **1.4** Verify files: `ls /home/shared-space/fedgnn-datasets/amazon/computers/Computers/raw/`
- [ ] **1.5** Quick load smoke: `python -c "from torch_geometric.datasets import Amazon; d=Amazon('/home/shared-space/fedgnn-datasets/amazon/computers','Computers'); print(d[0])"`
- [ ] **1.6** Confirm split masks are created (Amazon has no official splits — our `_load_amazon` generates 60/20/20 splits; verify determinism with fixed seed)

### OGBN-Products (NOT downloaded)
- [ ] **1.7** Check free disk: need ≥10 GB. `df -h /home/shared-space`
- [ ] **1.8** Download: `python -c "from ogb.nodeproppred import PygNodePropPredDataset; PygNodePropPredDataset('ogbn-products', root='/home/shared-space/fedgnn-datasets/ogbn_products')"` — this takes 10–30 min
- [ ] **1.9** Add `products` path to `conf/base.yaml` paths.ogbn (already present as `ogbn_products`)
- [ ] **1.10** Verify processed file size ≈ 5–8 GB total

---

## 2. Graph Loading & Stats Check

Run a standalone load script — DO NOT use `run_experiments.py` for this step.

```python
# experiments/preflight/check_load.py
from src.fedgnn.data.datasets import GraphDataset
for name in ["ogbn-arxiv", "Computers", "ogbn-products"]:
    ds = GraphDataset(device="cpu")
    data = ds.load(name, device="cpu")
    print(f"{name}: nodes={data.num_nodes}, edges={data.edge_index.shape[1]}, "
          f"feat={data.x.shape[1]}, classes={data.y.max()+1}, "
          f"train={data.train_mask.sum()}, val={data.val_mask.sum()}, test={data.test_mask.sum()}")
```

- [ ] **2.1 OGBN-Arxiv**: nodes=169343, edges≈1.17M, feat=128, classes=40, train=90941, val=29799, test=48603
- [ ] **2.2 Amazon-Computers**: nodes=13752, edges≈491K, feat=767, classes=10 — masks sum to ≈13752
- [ ] **2.3 OGBN-Products**: nodes≈2.45M, edges≈61.9M, feat=100, classes=47, train=196615
- [ ] **2.4 No OOM on CPU load** for all three (Products needs ~4 GB RAM for the edge tensor alone)
- [ ] **2.5 Labels are 1-D** (squeeze check): `assert data.y.ndim == 1` for all datasets
- [ ] **2.6 Graph is undirected** after load (Arxiv is originally directed — confirm `to_undirected` is applied in `_load_ogb`)

---

## 3. Partitioning Checks

Test with β=10000 (IID) and β=10 (non-IID), 10 clients, seed=123.

```python
# Quick partition check
from src.fedgnn.data.partitioning import label_dirichlet_partition
import numpy as np
labels = data.y.numpy()
for beta in [10000, 10]:
    splits = label_dirichlet_partition(labels, len(labels), labels.max()+1, 10, beta, seed=123)
    sizes = [len(s) for s in splits]
    print(f"beta={beta}: min={min(sizes)}, max={max(sizes)}, total={sum(sizes)}")
```

- [ ] **3.1 OGBN-Arxiv β=10000**: min client size ≥ 10, max/min ratio ≈ 2–4 (near-IID)
- [ ] **3.2 OGBN-Arxiv β=10**: strong class imbalance per client; some clients may have near-zero nodes for rare classes
- [ ] **3.3 Amazon-Computers β=10000**: all 10 clients get ≈1375 nodes; min ≥ 10
- [ ] **3.4 Amazon-Computers β=10**: min client size still ≥ 10 (small dataset, risky with non-IID)
- [ ] **3.5 OGBN-Products β=10000**: each client ≈245K nodes; total=2.45M ✓
- [ ] **3.6 Boundary edge count** (Arxiv): `create_subgraph` vs `create_k_hop_subgraph` — cross-client edges should be >0 and reasonable (expect 20–40% of total edges for L=1)
- [ ] **3.7 No empty clients** for any (dataset, beta, seed) combination used in paper

---

## 4. Subgraph Construction (L=0, L=1, L=2)

### Zero-hop (L=0) — baseline, should always work
- [ ] **4.1 Arxiv L=0**: build 10 zero-hop subgraphs; total time <30s; peak CPU RAM <4 GB
- [ ] **4.2 Computers L=0**: total time <5s; peak RAM <500 MB
- [ ] **4.3 Products L=0**: total time <5 min; peak RAM — monitor closely (each subgraph ≈245K×100 floats ≈ 100 MB; 10 clients = 1 GB raw features; edge tensors add ~5 GB)

### L=1 hop subgraphs
- [ ] **4.4 Arxiv L=1**: `create_k_hop_subgraph` with `num_hops=1`; record avg remote nodes per client, avg subgraph edge count, wall time, peak RAM
- [ ] **4.5 Computers L=1**: same; expect manageable blowup (~2–4× zero-hop edges)
- [ ] **4.6 Products L=1**: **high risk** — 1-hop expansion on a 61M edge graph can bring in millions of remote nodes. Check whether subgraph construction completes within 5 min and fits in RAM. If not, this variant is not viable for Products.

### L=2 hop subgraphs  
- [ ] **4.7 Arxiv L=2**: run only if L=1 is stable; expect 2–10× L=1 memory. Set `hop=2` in config.
- [ ] **4.8 Computers L=2**: similar; likely fine given small base graph
- [ ] **4.9 Products L=2**: **do not attempt** without confirming L=1 first and having >64 GB RAM

---

## 5. Feature Propagation Variants

Test each variant in isolation with 1 client, 1 repetition, before full FL run.

### Settings to lock in before testing:
```yaml
fp_max_concurrent: 1      # serial, safe
feature_prop_device: "cpu"  # large graphs: keep off GPU during preprocessing
keep_data_on_gpu: false
```

### Zero-hop (no propagation)
- [ ] **5.1 Arxiv Zero**: runs without error; clients receive local features only
- [ ] **5.2 Computers Zero**: same
- [ ] **5.3 Products Zero**: same; confirm minibatch training fires (`auto_minibatch_if_large: true` or `use_minibatch: true`)

### Full / Oracle
- [ ] **5.4 Arxiv Full** (`fulltraining_flag: true`): runs 5 rounds; accuracy > Zero-hop (validates training pipeline)
- [ ] **5.5 Computers Full**: same validation
- [ ] **5.6 Products Full**: **do not run** in FL mode — 2.45M-node graph will OOM. Use centralized eval only.

### Adjacency propagation (FedProp-Adj)
- [ ] **5.7 Arxiv Adj**: `force_chebyshev_for_large_graphs: true` should trigger Chebyshev path; confirm in logs
- [ ] **5.8 Computers Adj**: likely uses direct adjacency; check `get_propagation_matrix` stays sparse
- [ ] **5.9 Products Adj**: test with T=5 first; dense adjacency matrix is infeasible (2.45M × 2.45M); **must confirm sparse path is used throughout**

### Diffusion propagation (FedProp-Diff)
- [ ] **5.10 Arxiv Diff**: `h=0.1, T=10` first; then `T=50` if stable
- [ ] **5.11 Computers Diff**: should run cleanly; record energy convergence curve
- [ ] **5.12 Products Diff**: same as Adj — must verify sparse; test T=5 first

### Chebyshev-Diffusion
- [ ] **5.13 Arxiv Cheby**: `chebyshev_k=5, chebyshev_t=0.9`; this is the expected fallback for large graphs
- [ ] **5.14 force_chebyshev_for_large_graphs=true** is set in base.yaml ✅ — confirm it fires for Arxiv and Products by checking log output `"Using Chebyshev"` or equivalent

---

## 6. Full FL Smoke Tests (5 rounds, 3 local epochs, 1 rep)

### Config template for smoke:
```yaml
num_rounds: 5
epochs: 3
repetitions: 1
save_results: false   # don't pollute results/ during testing
use_wandb: false
log_per_round: true
```

- [ ] **6.1 Arxiv 10 clients, Zero, β=10000**: completes; per-round val_acc logged; no crash
- [ ] **6.2 Arxiv 10 clients, Zero, β=10**: same
- [ ] **6.3 Arxiv max_concurrent=2** (current config): confirm 2-client batches; measure wall time per round
- [ ] **6.4 Arxiv max_concurrent=5**: test if GPU allows; record peak VRAM
- [ ] **6.5 Arxiv max_concurrent=10**: test; if OOM, record and stay at 2 or 5
- [ ] **6.6 Computers 10 clients, Zero**: completes (small dataset, should be fast)
- [ ] **6.7 Computers Adj or Diff**: completes; acc > Zero-hop
- [ ] **6.8 Products 10 clients, Zero, β=10000**: **only attempt after Products L=0 passes check 4.3**; set `use_minibatch: true`, `keep_data_on_gpu: false`, `max_concurrent_clients: 2`
- [ ] **6.9 Products: confirm GraphSAGEProducts model is selected** (check log output for model name)

---

## 7. Memory & Performance Guardrails

### Config flags to verify per dataset:

| Flag | Arxiv | Computers | Products |
|------|-------|-----------|---------|
| `keep_data_on_gpu` | false | true | false |
| `feature_prop_device` | cpu | cuda | cpu |
| `fp_max_concurrent` | 1 | 2–4 | 1 |
| `use_minibatch` | false | false | true |
| `auto_minibatch_if_large` | false | false | true |
| `max_concurrent_clients` | 2–5 | 5–10 | 2 |
| `force_chebyshev_for_large_graphs` | true | false | true |
| `adaptive_device` | false | false | true |
| `log_global_test_per_round` | false | false | false |

- [ ] **7.1** Confirm `ray_object_store_memory_bytes` is set in config for Products (default 2GB may be too small; try `4294967296` = 4 GB)
- [ ] **7.2** After each smoke run: `nvidia-smi` — confirm no GPU memory leaks between runs
- [ ] **7.3** `clear_memory_aggressive()` is called between repetitions ✅ (already in run.py:870–873)
- [ ] **7.4** Confirm `rfp_qr_max_nodes: 50000` blocks RFP PE for Products (2.45M > 50K); PE must be disabled for Products
- [ ] **7.5** Confirm `use_pe: [false]` in Products config (PE is infeasible at Products scale)

---

## 8. Config File Completeness

- [ ] **8.1 `conf/ogbn-arxiv_config.yaml`** — exists ✅; verify `data_loading` list matches paper variants
- [ ] **8.2 `conf/computers_config.yaml`** — exists ✅; currently only `chebyshev-diffusion`; add `zero_hop`, `adjacency`, `diffusion` variants
- [ ] **8.3 `conf/ogbn-products_config.yaml`** — **does not exist**; create before running Products experiments
- [ ] **8.4 `conf/base.yaml` paths** — `ogbn.products` points to `/home/shared-space/fedgnn-datasets/ogbn_products` ✅
- [ ] **8.5 `conf/base.yaml` paths** — `amazon.computers` points to `/home/shared-space/fedgnn-datasets/amazon/computers` ✅
- [ ] **8.6 Dataset name consistency** — code uses `"Computers"` (capitalized) and `"ogbn-products"` (hyphenated); confirm config `datasets:` lists match exactly

---

## 9. Model Architecture Checks

- [ ] **9.1 Arxiv model** — `GCN_arxiv` or unified `GCN` with `hidden_dim=256, num_layers=3, normalization=batch`
- [ ] **9.2 Arxiv GAT** — `GAT_Arxiv` with `heads_hidden=4, heads_out=6`; confirm output dim = 40
- [ ] **9.3 Computers model** — `GCN` with `hidden_dim=64, num_layers=2`; input_dim=767
- [ ] **9.4 Products model** — `GraphSAGEProducts` (minibatch-compatible); confirm selected in client init log
- [ ] **9.5 Output dimensions** — `dataset.num_classes` is used in model init for all cases ✅

---

## 10. Reproducibility & Paper-Readiness

- [ ] **10.1 Fixed seeds** — set `experiment_seed: 42` in each dataset config (not null); verify partition changes between seeds
- [ ] **10.2 5-seed protocol** — main paper results need `repetitions: 5`; smoke uses `repetitions: 1`
- [ ] **10.3 β values** — paper needs both β=10000 (IID) and β=10 (non-IID) for each dataset
- [ ] **10.4 Results dir** — confirm `results_dir` is unique per (dataset, beta) to avoid overwriting
- [ ] **10.5 wandb project** — Arxiv → `FGL4-Ogbn-Arxiv` ✅; Computers → `FGL3-Computers` ✅; create `FGL4-Products` for Products
- [ ] **10.6 Baseline accuracy** — check against known benchmarks:
  - Arxiv GCN centralized ≈ 71–72% test acc
  - Computers GCN ≈ 87–90% (iid)
  - Products GraphSAGE centralized ≈ 78–80%

---

## 11. Known Risks & Pre-Mitigations

| Risk | Dataset | Mitigation already in code? | Action needed |
|------|---------|----------------------------|---------------|
| GPU OOM during subgraph build | Products | `keep_data_on_gpu=false` ✅ | Verify fires |
| Adj/Diff dense matrix for Products | Products | `force_chebyshev=true` ✅ | Confirm Cheby path in logs |
| RFP PE blows up memory | Products, Arxiv | `rfp_qr_max_nodes=50000` ✅ | Set `use_pe: [false]` in Products config |
| Amazon-Computers split non-determinism | Computers | Fixed seed in `_load_amazon` | Confirm seed=42 is propagated |
| Products not downloaded | Products | — | Download first (check 1.7–1.10) |
| Ray object store too small | Products | configurable ✅ | Set 4GB in Products config |
| Clients get empty partitions β=10, Computers | Computers | min_require_size=10 guard ✅ | Verify no empty clients at β=10 |
| `ogbn-products` OOM hard-crash | Products | `adaptive_device=true` in run.py | Set in Products config |

---

## Quick-Start Order

```
Phase A (today): checks 0, 1.1–1.6, 2.1–2.2, 3.1–3.4, 6.6–6.7   # Computers first, safest
Phase B: checks 1.3, 2.1, 2.6, 3.1–3.2, 4.1, 4.4, 5.1–5.4, 6.1–6.5  # Arxiv smoke
Phase C: checks 1.7–1.10, 0.3, 0.2 → 2.3, 3.5, 4.3, 5.3, 6.8–6.9     # Products (after download)
```
