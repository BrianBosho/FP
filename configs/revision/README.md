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

The configs currently set W&B off because the simple runner intentionally does
not import or initialize W&B. A launcher may add optional W&B logging only after
the run-level logging contract has been verified; these YAMLs must not be
treated as W&B-tracked evidence in their current form.

## Overnight primary-panel command

After validating the files and confirming that the W&B credentials are already
available to the `fedgnn` environment, run the primary panel with one shared
resource-aware scheduler. The command is resumable: successful condition
directories are skipped on restart, while failed or incomplete conditions are
rerun. `--keep-going` lets an isolated failure leave the rest of the queue
running. The optional beta-10 Pubmed diagnostic is intentionally not included.

```bash
cd /home/bosho/lab/codebases/fp
PY=/home/bosho/.conda/envs/fedgnn/bin/python
OUT=experiments/results/revision_overnight
mkdir -p "$OUT"

"$PY" scripts/validate_revision_configs.py configs/revision/*.yaml
nohup "$PY" -u scripts/run_sweep_parallel.py \
  --config configs/revision/cora_l1_closure.yaml \
           configs/revision/ogbn_arxiv_l1_closure.yaml \
           configs/revision/pubmed_l1_closure.yaml \
           configs/revision/citeseer_l1_closure.yaml \
  --output "$OUT" --run --max-workers 2 \
  --gpu-min-free-mb 8192 --poll-seconds 30 --keep-going \
  --wandb-project fedprop-tmlr-revision --wandb-mode online \
  > "$OUT/scheduler.log" 2>&1 &
echo $! > "$OUT/scheduler.pid"
```

Use `wandb login` once before launching online mode. If credentials or network
access are unavailable, replace `--wandb-mode online` with `offline`; local
W&B runs can then be uploaded later with `wandb sync`, while `config.yaml`,
`metrics.csv`, and `result.json` remain authoritative. Monitor with
`tail -f "$OUT/scheduler.log"` and check the process using
`kill -0 "$(cat "$OUT/scheduler.pid")"`.
