# GCN Gap-Fill Configs

Gap-fill runs to bring all Planetoid GCN configurations to ≥10 repetitions.

## What's missing and why

| File | Dataset | Hop | PE | Operators | Betas | Notes |
|------|---------|-----|-----|-----------|-------|-------|
| `cora/1hop_pe_topup.yaml` | Cora | 1 | ✓ | adj, diff | 1, 10000 | 3 reps exist → topup pools to 10+ |
| `cora/1hop_nope_fill.yaml` | Cora | 1 | ✗ | diff, full | 1, 10000 | diff β=1 missing; full has partial reps |
| `cora/2hop_nope_fill.yaml` | Cora | 2 | ✗ | all | 1, 10000 | adj/diff have 3 → pool; full/zero_hop missing |
| `cora/2hop_pe_topup.yaml` | Cora | 2 | ✓ | adj, diff | 1, 10000 | 3 reps exist → topup pools to 10+ |
| `citeseer/1hop_pe_fill.yaml` | Citeseer | 1 | ✓ | adj, diff | 1, 10000 | No PE results at all |
| `citeseer/1hop_nope_fill.yaml` | Citeseer | 1 | ✗ | diff, zero_hop, full | 1, 10000 | diff β=1 missing; zero_hop/full partial |
| `citeseer/2hop_nope_fill.yaml` | Citeseer | 2 | ✗ | all | 1, 10000 | adj/diff/full partial; zero_hop missing |
| `citeseer/2hop_pe_topup.yaml` | Citeseer | 2 | ✓ | adj, diff | 1, 10000 | 3 reps exist → topup pools to 10+ |
| `pubmed/1hop_pe_fill.yaml` | Pubmed | 1 | ✓ | adj, diff | 10, 10000 | No PE results at all |
| `pubmed/2hop_nope_fill.yaml` | Pubmed | 2 | ✗ | all | 10, 10000 | adj/diff have 3 → pool; full/zero_hop missing |
| `pubmed/2hop_pe_topup.yaml` | Pubmed | 2 | ✓ | adj, diff | 10, 10000 | 3 reps exist → topup pools to 10+ |

## Pooling strategy

**PE topups** (`*_pe_topup.yaml` and `*_pe_fill.yaml` for Cora/Pubmed 1-hop):
- `results_dir` points to the hop-level dir (e.g., `planetoid/cora/gcn/1-hop`)
- `num_iterations: 80, diffusion_t: 1.0` matches existing config dir names
- New JSONs land in the same config dir → `summarise_results.py` pools them

**Nope fills** (`*_nope_fill.yaml`):
- `results_dir` for 1-hop fills points to a new `gcn_gaps_1hop_fill` batch dir
- `results_dir` for 2-hop fills points to the hop-level dir (same iter80/t1.0 as existing adj/diff)
- Creates clean 10-rep sets alongside (not mixed with) old partial runs

## Run order

Run datasets in parallel if GPU memory allows. Within a dataset, PE and nope can run concurrently.

```bash
PYTHON=/home/bosho/.conda/envs/fedgnn/bin/python

# Cora
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/cora/1hop_pe_topup.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/cora/1hop_nope_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/cora/2hop_nope_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/cora/2hop_pe_topup.yaml

# Citeseer
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/citeseer/1hop_pe_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/citeseer/1hop_nope_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/citeseer/2hop_nope_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/citeseer/2hop_pe_topup.yaml

# Pubmed
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/pubmed/1hop_pe_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/pubmed/2hop_nope_fill.yaml
$PYTHON -m src.experiments.run_experiments --config experiments/configs/reruns/gcn_gaps/pubmed/2hop_pe_topup.yaml
```

## After running

Regenerate the summary CSVs:
```bash
python experiments/scripts/parse/summarise_results.py --dataset cora citeseer pubmed --max-age-days 90 --by-model
```
