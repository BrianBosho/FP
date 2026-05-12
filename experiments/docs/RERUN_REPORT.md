# Rerun Report — R1 (GCN) and R1b (GAT) Missing/Incomplete Experiments

**Generated:** 2026-04-30  
**Status as of:** `python experiments/consolidate_results.py --verbose`

---

## Summary

| Track | Total Paper Configs | Complete | Incomplete | Missing |
|-------|--------------------:|:--------:|:----------:|:-------:|
| R1 GCN (Cora/Citeseer/Pubmed) | 36 | 27 | 3 | 6 |
| R1b GAT (Cora/Citeseer/Pubmed) | 36* | 34 | 2 | 0 |

\* 36 = 3 datasets × 4 propagations × 3 betas; the 18 "MISSING" rows in the completeness matrix are logically excluded configurations (PE on zero_hop/full, which have no PE variant in the paper).

---

## R1 GCN — Missing Experiments (0 valid reps)

These configs have result directories but contain empty JSON files (failed silently during the original sweep). Need a full 10-rep run from scratch.

| # | Dataset | Propagation | β | Reps needed | Config |
|---|---------|-------------|---|-------------|--------|
| 1 | Cora | full | 10 | 10 | `R1_cora_missing.yaml` |
| 2 | Cora | diffusion | 10 | 10 | `R1_cora_missing.yaml` |
| 3 | Citeseer | diffusion | 10 | 10 | `R1_citeseer_missing.yaml` |
| 4 | Pubmed | zero_hop | 10 | 10 | `R1_pubmed_zerohop_missing.yaml` |
| 5 | Pubmed | diffusion | 10 | 10 | `R1_pubmed_diffusion_missing.yaml` |
| 6 | Pubmed | diffusion | 10000 | 10 | `R1_pubmed_diffusion_missing.yaml` |

**Total missing experiment runs:** 60 (6 configs × 10 reps)

---

## R1 GCN — Incomplete Experiments

These exist as partial result pools (mix of old baseline_* dirs + original R1_* runs). Need top-up reps with a fresh seed (200) to ensure unique accuracy values after deduplication.

| # | Dataset | Propagation | β | Have | Need | Config |
|---|---------|-------------|---|------|------|--------|
| 7 | Cora | full | 10000 | 9/10 | +1 → run 5 | `R1_cora_topup.yaml` |
| 8 | Citeseer | full | 10000 | 8/10 | +2 → run 10 | `R1_citeseer_topup.yaml` |
| 9 | Citeseer | full | 10 | 5/10 | +5 → run 10 | `R1_citeseer_topup.yaml` |

**Top-up seed:** 200 (seeds 200–209 will not overlap with original seed 42 range 42–51)

**Total top-up experiment runs:** 25 (5 + 10 + 10)

---

## R1b GAT — Incomplete Experiments

These have partial results from the original runs. The low rep counts result from OOM crashes during the original R1b sweep. The rest of R1b is complete (10/10).

| # | Dataset | Propagation | β | PE | Have | Need | Config |
|---|---------|-------------|---|----|------|------|--------|
| 10 | Citeseer | zero_hop | 10000 | No | 7/10 | +3 → run 5 | `R1b_citeseer_zerohop_topup.yaml` |
| 11 | Citeseer | diffusion | 10 | No | 9/10 | +1 → run 5 | `R1b_citeseer_diffusion_topup.yaml` |

**Total top-up experiment runs:** 10 (5 + 5)

---

## Config Files Created

All configs are in `experiments/configs/rerun/`:

```
experiments/configs/rerun/
├── R1_cora_missing.yaml          # Cora: full+diff, β=10 (2 combos × 10 reps)
├── R1_cora_topup.yaml            # Cora: full, β=10000 (1 combo × 5 reps, seed=200)
├── R1_citeseer_missing.yaml      # Citeseer: diffusion, β=10 (1 combo × 10 reps)
├── R1_citeseer_topup.yaml        # Citeseer: full, β=10000+10 (2 combos × 10 reps, seed=200)
├── R1_pubmed_zerohop_missing.yaml # Pubmed: zero_hop, β=10 (1 combo × 10 reps)
├── R1_pubmed_diffusion_missing.yaml # Pubmed: diffusion, β=10+10000 (2 combos × 10 reps)
├── R1b_citeseer_zerohop_topup.yaml  # Citeseer GAT: zero_hop, β=10000 (1 combo × 5 reps, seed=200)
└── R1b_citeseer_diffusion_topup.yaml # Citeseer GAT: diffusion, β=10 (1 combo × 5 reps, seed=200)
```

### Result directories (auto-created by runner):

| Config group | Results dir |
|---|---|
| R1 Cora missing | `experiments/results/R1_cora_rerun/` |
| R1 Cora topup | `experiments/results/R1_cora_topup/` |
| R1 Citeseer missing | `experiments/results/R1_citeseer_rerun/` |
| R1 Citeseer topup | `experiments/results/R1_citeseer_topup/` |
| R1 Pubmed missing | `experiments/results/R1_pubmed_rerun/` |
| R1b Citeseer topup | `experiments/results/R1b_citeseer_rerun/` |

All new result directories are named `R1_*` / `R1b_*` and are automatically picked up by `consolidate_results.py` without any changes to that script.

---

## GPU Time Estimate

Each repetition runs 400 FL rounds × 10 federated clients. Approximate wall-clock times on the L40:

| Config | Combos | Reps | Est. time |
|--------|--------|------|-----------|
| R1_cora_missing | 2 | 10 | ~4–6 h |
| R1_cora_topup | 1 | 5 | ~1–2 h |
| R1_citeseer_missing | 1 | 10 | ~2–3 h |
| R1_citeseer_topup | 2 | 10 | ~4–6 h |
| R1_pubmed_zerohop_missing | 1 | 10 | ~2–3 h |
| R1_pubmed_diffusion_missing | 2 | 10 | ~4–6 h |
| R1b_citeseer_zerohop_topup | 1 | 5 | ~1–2 h |
| R1b_citeseer_diffusion_topup | 1 | 5 | ~1–2 h |
| **Total** | **11** | | **~19–30 h** |

---

## How to Run

```bash
cd /home/bosho/FP

# Run everything (sequential, ~20-30 h total):
bash experiments/run_missing.sh

# Or run R1 GCN only:
bash experiments/run_missing.sh --r1-only

# Or run R1b GAT only:
bash experiments/run_missing.sh --r1b-only

# Run in background with nohup:
nohup bash experiments/run_missing.sh > logs/rerun/master.log 2>&1 &
echo "PID: $!"

# Monitor progress:
tail -f logs/rerun/master.log
tail -f logs/rerun/R1_cora_missing.log
```

---

## After Completion

The runner automatically calls `consolidate_results.py` and `generate_tables.py` at the end. To re-check manually:

```bash
# Refresh consolidated CSVs and print completeness matrix:
python experiments/consolidate_results.py --verbose

# Regenerate paper tables (LaTeX + Markdown):
python experiments/generate_tables.py

# Regenerate figures:
python experiments/generate_figures.py
```

Expected final state after all reruns: **36/36 complete** for both R1 and R1b (paper-relevant configs).

---

## Notes on Deduplication

The consolidation pipeline uses `round(acc, 4)` to deduplicate accuracy values across pooled result files. Top-up configs use `experiment_seed: 200` (generating seeds 200–204) to avoid overlapping with the original seed range (42–51). Any duplicate values that happen to match by coincidence will be filtered out, but 5 fresh reps with a different seed should reliably add 3–5 unique values.

The `merge_records()` function in `consolidate_results.py` caps the pool at `CANONICAL_REPS = 10`, so over-running a config (e.g., getting 12 unique reps) is harmless.
