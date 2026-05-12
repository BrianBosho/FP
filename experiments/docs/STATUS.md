# Experiment Status & Rerun Plan

**Last updated:** 2026-04-30
**Source:** `python experiments/consolidate_results.py --verbose`

Legend: ✅ 10/10 · ⚠️ partial (n/10) · ❌ MISSING · — not applicable

---

## R1 — GCN (hop=1, PE not used)

GCN has no PE dimension. All R1 experiments are `use_pe=false`.
Paper table uses β=10000 (IID) and β=10 (non-IID). β=1 is appendix/supplementary.

### Cora · GCN

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ✅ 59.7% | ✅ 61.6% | ✅ 65.7% |
| adjacency | ✅ 71.6% | ✅ 73.4% | ✅ 76.6% |
| diffusion | ✅ 69.7% | ❌ MISSING | ❌ MISSING |
| full | ⚠️ 9/10 · 80.1% | ❌ MISSING | ✅ 81.1% |

### Citeseer · GCN

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ✅ 58.7% | ✅ 58.1% | ⚠️ 3/10 · 61.5% |
| adjacency | ✅ 63.8% | ✅ 63.4% | ✅ 66.3% |
| diffusion | ✅ 62.6% | ❌ MISSING | ❌ MISSING |
| full | ⚠️ 8/10 · 69.5% | ⚠️ 5/10 · 69.7% | ✅ 69.6% |

### Pubmed · GCN

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ✅ 69.6% | ❌ MISSING | ❌ MISSING |
| adjacency | ✅ 77.4% | ✅ 77.9% | ✅ 75.4% |
| diffusion | ❌ MISSING | ❌ MISSING | ✅ 73.9% |
| full | ✅ 77.9% | ✅ 77.8% | ✅ 75.1% |

**R1 summary: 23/36 complete · 4 incomplete · 9 missing**

---

## R1b — GAT (hop=2)

PE applies only to **adjacency** and **diffusion**. zero_hop and full have no PE variant.
Rows marked `—` are by design not run (not needed for paper).

### Cora · GAT · no PE

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ✅ 61.2% | ✅ 61.5% | ✅ 67.2% |
| adjacency | ✅ 74.5% | ✅ 74.8% | ✅ 80.2% |
| diffusion | ✅ 70.2% | ✅ 70.2% | ✅ 76.9% |
| full | ✅ 81.0% | ✅ 81.0% | ✅ 81.4% |

### Cora · GAT · with PE *(adjacency and diffusion only)*

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | — | — | — |
| adjacency | ✅ 77.8% | ✅ 77.7% | ✅ 81.8% |
| diffusion | ✅ 75.6% | ✅ 75.3% | ✅ 79.9% |
| full | — | — | — |

### Citeseer · GAT · no PE

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ⚠️ 7/10 · 57.9% | ✅ 56.5% | ✅ 60.0% |
| adjacency | ✅ 65.5% | ✅ 64.8% | ✅ 68.0% |
| diffusion | ✅ 61.8% | ⚠️ 9/10 · 61.0% | ✅ 63.8% |
| full | ✅ 68.3% | ✅ 69.0% | ✅ 69.1% |

### Citeseer · GAT · with PE

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | — | — | — |
| adjacency | ✅ 67.3% | ✅ 65.8% | ✅ 69.0% |
| diffusion | ✅ 65.1% | ✅ 64.6% | ✅ 68.7% |
| full | — | — | — |

### Pubmed · GAT · no PE

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | ✅ 64.3% | ✅ 67.5% | ✅ 64.0% |
| adjacency | ✅ 79.4% | ✅ 77.3% | ✅ 71.9% |
| diffusion | ✅ 75.6% | ✅ 75.6% | ✅ 71.3% |
| full | ✅ 78.6% | ✅ 78.9% | ✅ 70.7% |

### Pubmed · GAT · with PE

| Method | β=10000 (IID) | β=10 (non-IID) | β=1 |
| --- | :---: | :---: | :---: |
| zero_hop | — | — | — |
| adjacency | ✅ 78.8% | ✅ 77.4% | ✅ 75.1% |
| diffusion | ✅ 78.9% | ✅ 78.1% | ✅ 74.4% |
| full | — | — | — |

**R1b summary: all paper configs complete except 2 Citeseer no-PE incomplete**

---

## What Needs to Run

### Priority 1 — Paper-critical (β=10 or β=10000)

| # | Track | Dataset | Method | β | Have | Gap |
|---|-------|---------|--------|---|------|-----|
| 1 | R1 GCN | Cora | full | 10 | 0 reps | ❌ Run 10 |
| 2 | R1 GCN | Cora | diffusion | 10 | 0 reps | ❌ Run 10 |
| 3 | R1 GCN | Cora | full | 10000 | 9/10 | ⚠️ Top-up 5 |
| 4 | R1 GCN | Citeseer | diffusion | 10 | 0 reps | ❌ Run 10 |
| 5 | R1 GCN | Citeseer | full | 10000 | 8/10 | ⚠️ Top-up 10 |
| 6 | R1 GCN | Citeseer | full | 10 | 5/10 | ⚠️ Top-up 10 |
| 7 | R1 GCN | Pubmed | zero_hop | 10 | 0 reps | ❌ Run 10 |
| 8 | R1 GCN | Pubmed | diffusion | 10 | 0 reps | ❌ Run 10 |
| 9 | R1 GCN | Pubmed | diffusion | 10000 | 0 reps | ❌ Run 10 |
| 10 | R1b GAT | Citeseer | zero_hop | 10000 | 7/10 | ⚠️ Top-up 5 |
| 11 | R1b GAT | Citeseer | diffusion | 10 | 9/10 | ⚠️ Top-up 5 |

### Priority 2 — Appendix only (β=1)

| # | Track | Dataset | Method | β | Have |
|---|-------|---------|--------|---|------|
| 12 | R1 GCN | Cora | diffusion | 1 | 0 reps |
| 13 | R1 GCN | Citeseer | zero_hop | 1 | 3/10 |
| 14 | R1 GCN | Citeseer | diffusion | 1 | 0 reps |
| 15 | R1 GCN | Pubmed | zero_hop | 1 | 0 reps |

> Priority 2 configs are **not in the current rerun scripts** — add them if you need the full β=1 sweep.

---

## Rerun Plan

### Config files

All 8 rerun configs live in `experiments/configs/rerun/`:

| Config file | Covers | Combos | Reps | Seed |
|---|---|:---:|:---:|:---:|
| `R1_cora_missing.yaml` | Cora GCN · full+diff · β=10 | 2 | 10 | 42 |
| `R1_cora_topup.yaml` | Cora GCN · full · β=10000 | 1 | 5 | 200 |
| `R1_citeseer_missing.yaml` | Citeseer GCN · diff · β=10 | 1 | 10 | 42 |
| `R1_citeseer_topup.yaml` | Citeseer GCN · full · β=10000+10 | 2 | 10 | 200 |
| `R1_pubmed_zerohop_missing.yaml` | Pubmed GCN · zero_hop · β=10 | 1 | 10 | 42 |
| `R1_pubmed_diffusion_missing.yaml` | Pubmed GCN · diff · β=10+10000 | 2 | 10 | 42 |
| `R1b_citeseer_zerohop_topup.yaml` | Citeseer GAT · zero_hop · β=10000 | 1 | 5 | 200 |
| `R1b_citeseer_diffusion_topup.yaml` | Citeseer GAT · diff · β=10 | 1 | 5 | 200 |

**Total experiment runs: 95** (missing = 60 new reps · top-up = 35 fresh reps)

Top-up configs use `seed=200` (producing seeds 200–209) to avoid overlap with the original seed range 42–51. The consolidation pipeline deduplicates by accuracy value and caps at 10 reps per config.

### Result directories

Each config writes to a new directory that is automatically picked up by `consolidate_results.py`:

| Config group | Result directory |
|---|---|
| R1 Cora missing | `experiments/results/R1_cora_rerun/` |
| R1 Cora topup | `experiments/results/R1_cora_topup/` |
| R1 Citeseer missing | `experiments/results/R1_citeseer_rerun/` |
| R1 Citeseer topup | `experiments/results/R1_citeseer_topup/` |
| R1 Pubmed missing | `experiments/results/R1_pubmed_rerun/` |
| R1b Citeseer topup | `experiments/results/R1b_citeseer_rerun/` |

Directories starting with `R1_` (excluding `R1b_`) are scanned for the R1 track; `R1b_*` for R1b.

### Runner script

`experiments/run_missing.sh` runs all 8 configs **sequentially** (one GPU job at a time — concurrent runs cause OOM) and re-consolidates at the end.

```bash
# Run everything (~20–30 h total):
nohup bash experiments/run_missing.sh > logs/rerun/master.log 2>&1 &
echo "PID: $!"

# GCN only:
bash experiments/run_missing.sh --r1-only

# GAT only:
bash experiments/run_missing.sh --r1b-only

# Monitor:
tail -f logs/rerun/master.log
watch -n 30 nvidia-smi
```

Each config gets its own log in `logs/rerun/<config_name>.log`.

### GPU time estimate

| Config | Est. time |
|---|---|
| R1_cora_missing (2×10 reps) | 4–6 h |
| R1_cora_topup (1×5 reps) | 1–2 h |
| R1_citeseer_missing (1×10 reps) | 2–3 h |
| R1_citeseer_topup (2×10 reps) | 4–6 h |
| R1_pubmed_zerohop_missing (1×10 reps) | 2–3 h |
| R1_pubmed_diffusion_missing (2×10 reps) | 4–6 h |
| R1b_citeseer_zerohop_topup (1×5 reps) | 1–2 h |
| R1b_citeseer_diffusion_topup (1×5 reps) | 1–2 h |
| **Total** | **~19–30 h** |

### After the runs

The runner automatically calls consolidation and table generation. To re-run manually:

```bash
# Refresh CSVs and print completeness:
python experiments/consolidate_results.py --verbose

# Regenerate LaTeX + Markdown tables:
python experiments/generate_tables.py

# Regenerate figures:
python experiments/generate_figures.py
```

Outputs land in `experiments/output/tables/` and `experiments/output/figures/`.

---

## Data integrity notes

### hop=1 vs hop=2 separation (fixed)

The consolidation pipeline now enforces strict hop filtering per track:

- **R1 (GCN)** only includes `hop=1` records
- **R1b (GAT)** only includes `hop=2` records

Previously, `baseline_citeseer_hop2_*` directories contained both hop=1 and hop=2 GCN results, and the hop=2 entries were leaking into the R1 CSV as spurious rows. This is now filtered at collection time (`rec["hop"] != expected_hop → skip`).

### Baseline dir contents

The `baseline_*_hop2_*` dirs were exploratory runs that tested both hop values. Their hop=1 results are valid and correctly pooled; their hop=2 results are now excluded from R1.
