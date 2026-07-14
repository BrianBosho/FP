# Intrinsic Reconstruction Study

Implementation of `docs/reports/RECONSTRUCTION_EXPERIMENT_PLAN.md`: does feature
propagation reconstruct hidden remote features and their normalized
cross-boundary aggregates better than simple local imputation baselines?

Everything here runs **without GNN training** — it is a propagation-only
intrinsic evaluation.

## Code map

| File | Role |
|---|---|
| `src/fedgnn/analysis/reconstruction.py` | Pure metric functions (sufficient statistics + micro/macro aggregation). No I/O. |
| `src/fedgnn/experiments/reconstruction_graph.py` | Canonical client graph `S_k`, GCN operator `P_k`, cheap baselines, partition persistence + hashing. |
| `src/fedgnn/experiments/run_reconstruction_eval.py` | Runner: shared partitions → baselines + propagation trajectory → schema-v2 JSON. |
| `src/fedgnn/analysis/summarize_reconstruction.py` | The **only** path from result JSON → CSV / Markdown tables (re-derives every number from sufficient statistics). |
| `experiments/scripts/run/run_reconstruction.sh` | Background launcher (`--resume`, logging, auto-summary). |

## Configs (this directory)

| Config | Grid | # runs |
|---|---|---|
| `smoke.yaml` | Cora, diffusion, beta 10000, seed 0 | 1 |
| `pilot.yaml` | 4 datasets × beta{10000,1} × seeds{0,1,2} × diffusion (Stage A) | 24 |
| `main_planetoid.yaml` | {Cora,Citeseer,Pubmed} × beta{10000,1} × seeds{0..9} × {diffusion,adjacency} | 120 |
| `main_arxiv.yaml` | ogbn-arxiv × beta{10000,1} × seeds{0..4} × {diffusion,adjacency} | 20 |

Zero, ClientMean, KnownNeighborMean and Full are computed in the same evaluator
for every run — they need no separate jobs.

## Running

```bash
# One fast condition + sanity gates:
experiments/scripts/run/run_reconstruction.sh smoke

# Stage A pilot (inspect before Stage B):
nohup experiments/scripts/run/run_reconstruction.sh pilot >/dev/null 2>&1 &

# Stage B primary matrix (Planetoid then OGBN-Arxiv):
nohup experiments/scripts/run/run_reconstruction.sh main >/dev/null 2>&1 &
```

`--resume` is always passed: re-running skips conditions whose result JSON
already exists, so an interrupted sweep continues where it left off. Per-condition
failures are caught and logged (ledger + log file) without aborting the sweep.
Logs land in `experiments/logs/reconstruction/`. Set `RECON_PYTHON` to override
the interpreter (default: the `fedgnn` conda env).

## Outputs

Results: `experiments/results/reconstruction_v2/<method>/<dataset>/beta<b>_seed<s>.json`
(schema v2 — sufficient statistics only, no predictions retained).
Shared partitions + hashes: `.../reconstruction_v2/partitions/`.
Ledger: `.../reconstruction_v2/ledger/run_ledger.jsonl`.

Regenerate tables any time (idempotent):

```bash
python -m src.fedgnn.analysis.summarize_reconstruction \
    --results-dir experiments/results/reconstruction_v2
# → summary/{reconstruction_long.csv, reconstruction_seed_summary.csv, main_table.md}
```

## Sanity gates (plan §13)

Verified by `tests/test_reconstruction_metrics.py` and
`tests/test_reconstruction_eval.py`, and re-checkable on any result file:
Full → 100 % / cos 1 / AggRec 100 %; Zero → 0 %; the
`FeatureRecovery = 100(1-NRMSE²)` and aggregate identities; `NRMSE² = E_on+E_off`;
every method in a run shares one partition + canonical-edge hash; the estimator
never receives held-out `X_{U_k}`; and metrics reaggregate exactly from the
stored per-client sufficient statistics.

```bash
pytest tests/test_reconstruction_metrics.py tests/test_reconstruction_eval.py -q
```
