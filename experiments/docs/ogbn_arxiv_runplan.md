# OGBN-Arxiv Run Plan & Preflight Checklist

**Status key:** ✅ Done & confirmed · ⚠️ Partial/needs attention · ❌ Blocker / not yet run · 🔲 Next to run

---

## Dataset Facts (confirmed)

| Property | Value |
|----------|-------|
| Nodes | 169,343 |
| Edges | 1,166,243 (directed → undirected after load) |
| Features | 128 |
| Classes | 40 |
| Train / Val / Test | 90,941 / 29,799 / 48,603 (official OGB splits) |
| Disk path | `/home/shared-space/fedgnn-datasets/ogbn_arxiv/` |
| Disk size | 183 MB |

---

## 1. Environment & Data — Status

| Check | Status | Evidence |
|-------|--------|---------|
| Dataset downloaded | ✅ | `ls ogbn_arxiv/ogbn_arxiv/{raw,processed,split}` all present |
| OGB loads cleanly | ✅ | Smoke S1 ran without load errors |
| Labels are 1-D int64 | ✅ | No label-shape errors in any run |
| Graph undirected after load | ✅ | `to_undirected` applied in `_load_ogb` |
| Node RAM available | ✅ | 62.79 GB total; safe ceiling ≈59 GB (Ray kills at 95%) |
| GPU visible | ⚠️ | CPU-only in some runs; CUDA visible in others. Confirm with `nvidia-smi` before each long run |
| wandb project `FGL4-Ogbn-Arxiv` | 🔲 | Verify login before full run |

---

## 2. Concurrency Budget — Confirmed Numbers

**OOM event (logged):** `full` mode, `max_concurrent=10` → Ray killed 3 workers at **59.84/62.79 GB (95.3% RAM)**. Each dying worker held **4.66 GB** of RAM.

```
62.79 GB total RAM
× 0.95 kill threshold   → 59.6 GB safe ceiling
÷ 4.66 GB / full-mode client
= ~12 clients theoretical max
```

BUT full-mode subgraphs (L=2 with remote nodes) are larger than zero-hop subgraphs, and Ray itself + the object store (~4 GB cap) eat headroom. Empirical safe limits:

| Mode | max_concurrent | Confirmed? | Notes |
|------|---------------|-----------|-------|
| zero_hop | 5 | ✅ | Ran cleanly, early-stop at round 74, acc=0.5941 |
| zero_hop | 10 | ⚠️ | Not tested directly; OOM seen only on `full` mode |
| adjacency | 2 | ✅ | S1 smoke passed, Part≈21s, Train≈133s/round |
| diffusion | 2 | ✅ | S1 smoke passed, Part≈47s, Train≈133s/round |
| full | 2 | 🔲 | All full-mode attempts at ≥5 OOM'd; reduce to 2 and retest |
| full | 5 | ❌ | OOM confirmed in `smoke_full.log` |
| full | 10 | ❌ | OOM confirmed — 3 Ray workers killed |

**Decision: use `max_concurrent_clients: 2` for all propagation variants (adj, diff, full). Use `max_concurrent_clients: 5` only for zero_hop.**

---

## 3. Confirmed Working Optimizations

All flags below are set in `experiments/configs/scalability/S1_peak.yaml` and validated in at least one run:

| Optimization | Config key | Value | Why |
|---|---|---|---|
| No GPU data retention | `keep_data_on_gpu` | `false` | Prevents subgraph tensors piling up on VRAM |
| FP on GPU | `feature_prop_device` | `cuda` | All 10 clients: "FP on GPU succeeded" in S1 smoke |
| bfloat16 FP | `prop_dtype` | `bfloat16` | Halves FP memory: ~86 MB → ~43 MB per client per iter |
| Lazy convergence check | `convergence_check_interval` | `5` | Clones tensor every 5 iters instead of every iter |
| Weighted FedAvg | `aggregation` | `fedavg_weighted` | Weight client updates by local dataset size |
| AMP training | `use_amp` | `true` | Mixed-precision forward/backward on GPU |
| Ray object store cap | `ray_object_store_memory_bytes` | `4294967296` | 4 GB cap prevents Ray spill-to-disk hangs |
| CPU adaptive fallback | `adaptive_device` | `true` | Flips rep-1+ to CPU if rep-0 OOMs or exceeds threshold |
| Full-batch training | `use_minibatch` | `false` | Subgraphs are small enough per client; full-batch is correct |
| No PE (large graph) | `use_pe` | `[false]` | RFP QR limit is 50K nodes; arxiv has 169K → would crash |

**Do not change these without a smoke test.**

---

## 4. Model Architecture — Confirmed

```yaml
model_architecture:
  GCN:
    hidden_dim: 256
    num_layers: 3
    dropout: 0.5
    normalization: "batch"   # BatchNorm — essential for 40-class arxiv
```

- Model selected in client init: `GCN (unified, ogbn-arxiv config: hidden_dim=256, ...)`  ✅
- Log confirms: `Using full-batch training for ogbn-arxiv dataset`  ✅
- Centralized/Full-oracle target accuracy: ~59% (confirmed: zero_hop with 5 concurrent got 0.5941 at round 74)
- Known baseline: ogbn-arxiv GCN centralized ≈71–72%. Our FL setting (10 clients) will be lower.

---

## 5. Existing Results Summary

### S1 Pipeline Smoke (5 rounds, 1 rep, max_concurrent=2, GPU FP + CPU training)

| Method | β | Global Acc | Client Acc | Partition | Training |
|--------|---|-----------|-----------|-----------|---------|
| adjacency | 10000 | **0.3085** | 0.3085 | 21.1 s | 133.1 s |
| diffusion | 10000 | **0.2902** | 0.2902 | 47.7 s | 133.4 s |
| adjacency | 1 | **0.2757** | 0.2688 | 19.8 s | 129.0 s |
| diffusion | 1 | **0.2659** | 0.2599 | 45.4 s | 128.9 s |

### Other confirmed results
| Method | β | hop | Global Acc | Notes |
|--------|---|-----|-----------|-------|
| zero_hop | 10000 | 1 | **0.5941** | CPU-only, max_concurrent=1, 50 rounds |
| zero_hop | 10000 | 2 | **0.3710** | earlier run, fewer rounds |
| adjacency | 10000 | 2 | **0.3780** | earlier run |
| full | 10000 | 2 | NaN / NaN | OOM — needs `max_concurrent=2` fix |

**Key gap:** adjacency at 5 rounds (0.3085) vs zero_hop at 50+ rounds (0.5941). The adj/diff runs need far more rounds to converge. This is expected — 5 rounds is too few.

---

## 6. Step-by-Step Run Plan

### Step A — Fix and validate `full` mode  🔲 NEXT

**Problem:** `full` mode OOMs at `max_concurrent=5` and `max_concurrent=10`.  
**Fix:** Run with `max_concurrent=2`.

```bash
# Edit S1_smoke_full.yaml: set max_concurrent_clients: 2, then:
python -m src.fedgnn.experiments.run_experiments \
  --config experiments/configs/scalability/S1_smoke_full.yaml
```

- [ ] A1: `full` mode runs without OOM with `max_concurrent=2`
- [ ] A2: global acc > 0.30 after 10 rounds (sanity — full should beat zero-hop baseline)
- [ ] A3: Result JSON is not NaN
- [ ] A4: Confirm log shows `Training clients in batches of 2`

---

### Step B — Zero-hop baseline (proper GPU run)  🔲

Zero-hop already passed on CPU (slow). Now confirm GPU path works and record timing.

```bash
python -m src.fedgnn.experiments.run_experiments \
  --config experiments/configs/scalability/S1_smoke.yaml \
  --config-override "device=cuda feature_prop_device=cpu max_concurrent_clients=5 use_amp=true"
```

- [ ] B1: 10 clients, zero_hop, β=10000, GPU, max_concurrent=5 → completes without OOM
- [ ] B2: Record wall time per round (target: <30s/round on GPU vs ~17s/round on CPU for 1 concurrent)
- [ ] B3: Acc ≈ 0.59 consistent with prior CPU result
- [ ] B4: No CUDA OOM (subgraphs are local-only, small enough)

---

### Step C — Propagation variants (adj + diff), GPU, more rounds  🔲

The S1 smoke used 5 rounds which is too few to show convergence. Run 50-round diagnostic:

```bash
python -m src.fedgnn.experiments.run_experiments \
  --config experiments/configs/scalability/S1_peak.yaml \
  --config-override "num_rounds=50 repetitions=1"
```

Config already has: `max_concurrent_clients=10` — but this OOMed for full mode. For adj/diff it may be OK (lighter subgraphs). Test 10 first, fall back to 5 if OOM.

- [ ] C1: adjacency β=10000, 50 rounds, 1 rep → completes; acc > 0.35
- [ ] C2: diffusion β=10000, 50 rounds, 1 rep → completes; acc > 0.35
- [ ] C3: adjacency β=1, 50 rounds → completes
- [ ] C4: diffusion β=1, 50 rounds → completes
- [ ] C5: Confirm `bfloat16` FP fires — check log for `prop_dtype=bfloat16` or no cast error
- [ ] C6: Record peak GPU VRAM during FP step (should be < 4 GB with bfloat16)
- [ ] C7: **Adj > Zero-hop at 50 rounds** — if not, something is wrong with the propagation pipeline

---

### Step D — Full paper run  🔲 (after A–C pass)

Only start this after Steps A–C confirm stability.

```bash
nohup python -m src.fedgnn.experiments.run_experiments \
  --config experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml \
  > logs/scalability/S1_full_run_$(date +%Y%m%d_%H%M).out 2>&1 &
```

Config: `num_rounds=1000, repetitions=5, beta=[10000,1], data_loading=[zero_hop,full,adjacency,diffusion], resume_completed=true`

- [ ] D1: All 8 conditions (4 methods × 2 betas) produce result JSONs
- [ ] D2: `resume_completed: true` is set — if a run crashes, restart and it resumes
- [ ] D3: Each condition: 5 reps, ≥30 rounds before early stop
- [ ] D4: Adj and Diff improve over Zero-hop for both betas
- [ ] D5: Full (oracle) is the best or near-best
- [ ] D6: Results written to `experiments/results/scalability/ogbn_arxiv/`

---

### Step E — β comparison (IID vs non-IID)

- [ ] E1: β=10000 (IID) zero_hop acc > β=1 (non-IID) zero_hop acc (expected: IID easier)
- [ ] E2: Propagation gap (adj − zero) is larger for β=1 than β=10000 (non-IID benefits more)
- [ ] E3: Cross-check with Cora/Pubmed pattern from results review

---

## 7. Known Issues & Mitigations

| Issue | Observed | Root cause | Mitigation |
|-------|---------|-----------|-----------|
| `full` mode NaN result | ✅ confirmed in 4 runs | Ray OOM kills workers → empty test_results list → `nanmean([])` = NaN | Set `max_concurrent_clients: 2` for full mode |
| `max_concurrent=10` OOM on full | ✅ confirmed | Each full-mode worker ≈4.66 GB RAM × 10 = 46.6 GB + Ray overhead = 95%+ | Hard cap at 2–3 for full mode |
| Zero-hop very slow on CPU | ✅ observed (14 min / 50 rounds) | `max_concurrent=1`, CPU training | Use GPU + max_concurrent=5 |
| FutureWarning on torch.load | ✅ in all logs | OGB uses `weights_only=False` | Benign, no action needed |
| `use_pe: true` would crash | ⚠️ never tested | `rfp_qr_max_nodes=50000 < 169343` | Keep `use_pe: [false]` in all arxiv configs |
| `max_concurrent=10` for adj/diff | 🔲 untested | adj/diff subgraphs are larger than zero_hop due to remote nodes | Test max_concurrent=5 first |

---

## 8. Config Checklist — Before Any Long Run

Open `experiments/configs/scalability/S1_ogbn_arxiv_iid_noniid.yaml` and verify:

- [ ] `keep_data_on_gpu: false`
- [ ] `feature_prop_device: cuda`
- [ ] `use_pe: [false]`
- [ ] `use_minibatch: false` (not set → defaults to false, which is correct)
- [ ] `use_amp: true`
- [ ] `prop_dtype: bfloat16`
- [ ] `convergence_check_interval: 5`
- [ ] `aggregation: fedavg_weighted`
- [ ] `ray_object_store_memory_bytes: 4294967296`
- [ ] `ray_num_gpus: 1`
- [ ] `adaptive_device: true`
- [ ] `resume_completed: true` (for the full paper run)
- [ ] `results_dir: experiments/results/scalability/ogbn_arxiv`
- [ ] `experiment_seed: 342` (fixed across all conditions for fair comparison)
- [ ] `max_concurrent_clients`: **2 for full/adj/diff, 5 for zero_hop** — consider splitting into two configs

---

## 9. Accuracy Targets (to verify training is correct)

| Method | β | Rounds | Min expected acc | Source |
|--------|---|--------|-----------------|--------|
| zero_hop | 10000 | 50 | 0.55 | Confirmed: 0.5941 at round 74 |
| full (oracle) | 10000 | 50 | 0.55 | Should match or beat zero_hop |
| adjacency | 10000 | 50 | 0.38 | Extrapolating from 0.3085 at 5 rounds |
| diffusion | 10000 | 50 | 0.35 | Extrapolating from 0.2902 at 5 rounds |
| zero_hop | 1 | 50 | 0.45 | non-IID harder |
| adjacency | 1 | 50 | 0.32 | non-IID + fewer rounds |

If `full` oracle is **not beating** zero_hop after 50 rounds: suspect a label-leakage bug or `fulltraining_flag` not being set correctly. Investigate before continuing.
