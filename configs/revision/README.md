# Revision launch configs

These files are inputs to the lightweight `run_sweep.py`/`run_tmlr_closure.py`
wrappers. They use the supported `sweep:` schema; each expanded condition is
written as one scalar YAML and then passed to `src.fedgnn.simple_cli`.

Validate all files without loading a dataset or starting training:

```bash
python scripts/validate_revision_configs.py configs/revision/*.yaml
```

Inspect a launch plan (the default is dry-run):

```bash
python scripts/run_tmlr_closure.py \
  --config configs/revision/cora_l1_smoke.yaml \
  --output "$FEDPROP_HOME/revision/cora_smoke" \
  --runner-command 'python -m src.fedgnn.simple_cli' \
  --dry-run
```

The planned panel is:

| Config | Conditions | Regimes | Seeds |
| --- | ---: | ---: | ---: |
| `cora_l1_smoke.yaml` | 6 | beta=1 (smoke) | 1 |
| `cora_l1_closure.yaml` | 120 | beta=10000, 1 | 10 |
| `citeseer_l1_closure.yaml` | 120 | beta=10000, 1 | 10 |
| `pubmed_l1_closure.yaml` | 120 | beta=10000, 1 | 10 |
| `ogbn_arxiv_l1_closure.yaml` | 60 | beta=10000, 1 | 5 |
| `pubmed_beta10_diagnostic.yaml` | 60 | beta=10 (optional) | 10 |

The four primary closure files total **420 conditions**. The optional
`pubmed_beta10_diagnostic.yaml` adds 60 conditions and is deliberately outside
the primary count.

Every panel condition includes the six primary methods, `hop: 1`, PE off,
`partition_label_policy: train_only`, `fulltraining_flag: false`, weighted
FedAvg, best-validation-loss checkpoint restoration, explicit operator parameters,
and explicit seed expansion. The Arxiv five-seed limit is deliberate and must
be reported as `n=5` unless a resource pilot justifies expanding it.

Client execution is also part of the frozen protocol. Cora, Citeseer, and
Pubmed launch all 10 clients concurrently as fractional-GPU Ray actors. The
OGBN-Arxiv exception runs six clients at a time: this machine previously
completed seven safely but failed at eight and above from host-memory pressure,
so six is the overnight setting. Every round requires an update from every
client; partial aggregation is an error. Each client creates a fresh optimizer
for every federated round, matching the completed reference-loop results; Ray
changes scheduling only.

Training has a 400-round ceiling and restores the lowest-validation-loss
checkpoint. It stops when that loss has not improved for 30 rounds on
Cora/Citeseer/Pubmed or 15 rounds on OGBN-Arxiv. Every result records requested
rounds, executed rounds, patience, stopping status, and the selected round.

The diffusion backend is frozen explicitly: Planetoid uses the materialized
Taylor heat-kernel approximation, while every OGBN-Arxiv client uses the
matrix-free Chebyshev approximation to that heat-kernel action. The effective
backend is saved in each resolved config and result; no client may silently
switch to a first-order operator because of graph size.

The configs keep W&B out of the scientific core. The overnight launcher uploads
the resolved config, validation history, and final result/provenance fields to
one W&B run per condition. Local files remain authoritative.

## Complete resumable launcher

The checked-in launcher validates the frozen optimizer/model settings, asserts
the exact 420-primary + 60-diagnostic condition count, checks W&B and CUDA,
runs critical tests, and then starts one shared resource-aware scheduler. It is
resumable: successful condition directories are skipped, failed or incomplete
conditions are rerun, and a missing W&B upload is repaired without retraining.

```bash
nohup /home/bosho/lab/codebases/fp/scripts/run_revision_overnight.sh >/dev/null 2>&1 &
```

The default output is `$FEDPROP_HOME/revision_full_480` (falling back to
`/home/bosho/lab/experiment_store/fedprop/revision_full_480`). Use `wandb login`
once before online mode. Override with `WANDB_MODE=offline` if needed. Monitor
`scheduler.log` in the output directory; `scheduler.pid` and `scheduler.exit`
record process state and final status. Set `PREFLIGHT_ONLY=1` to exercise all
guards without launching experiments. The default W&B group is
`tmlr-strict-l1-resumed-480`, containing both completed reference-loop results
and the concurrency-equivalent Ray continuation.
