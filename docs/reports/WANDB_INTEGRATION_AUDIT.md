# W&B integration audit and simple sweep launcher

**Audited:** 2026-07-15

## Current behavior

The small reference command (`fedprop` / `python -m src.fedgnn.simple_cli`)
does not import W&B. It forces `use_wandb: false` and `wandb_mode: disabled`
in its resolved config, so a simple run remains usable on a machine without
the W&B package or credentials. Its source-of-truth files are still
`config.yaml`, `metrics.csv`, and `result.json`.

The legacy Ray path (`src.fedgnn.fl.run` and
`src.fedgnn.experiments.run_experiments`) supports W&B. Merged configs normally
inherit `use_wandb: false` from `conf/base.yaml`, while direct programmatic
calls retain a backwards-compatible `use_wandb=True`/online fallback when the
key is absent. An explicit config with `use_wandb: true` creates one run per
repetition. The run config is a small subset of the training condition:

``dataset, model, data_loading, num_clients, num_rounds, epochs, beta, lr,
optimizer, decay, hop, fulltraining_flag, use_pe, pe_r, pe_P, normalize,
run_index, num_iterations, experiment_seed``.

During training, the server logs the following per-round fields:

``federation/avg_client_train_loss`` and ``federation/avg_client_train_acc``.

At final evaluation it logs global/client accuracy aggregates:

``test/global_test_acc``, ``test/avg_client_test_acc``,
``test/client_test_acc_std``, ``test/num_clients``, and
``test/global_vs_avg_client_diff``.

The legacy path also logs `run_global_test_result` and
`run_client_test_result` once per repetition. The validation helper functions
exist, but are not currently called by the active server loop. Scientific
hashes, partition/boundary statistics, selected checkpoint metadata, peak
memory, communication estimates, and the full resolved config are retained
in local result/provenance files rather than sent to W&B. W&B sweep values are
copied into the per-repetition runtime config after initialization, so the
small initial W&B config should not be treated as a complete scientific
manifest.

## Optional resource-aware launcher

Use [`scripts/run_sweep_parallel.py`](../../scripts/run_sweep_parallel.py) for
independent scalar conditions. It is intentionally outside the core runner:

```bash
# Inspect only; this does not create files or start training.
python scripts/run_sweep_parallel.py \
  --config configs/sweeps/cora_smoke.yaml \
  --output experiments/results/cora --dry-run

# Run up to two conditions concurrently. GPU conditions wait for 8 GiB free.
python scripts/run_sweep_parallel.py \
  --config configs/sweeps/cora_smoke.yaml \
  --output experiments/results/cora --run \
  --max-workers 2 --gpu-min-free-mb 8192 --poll-seconds 15
```

Each condition receives its own scalar YAML and output directory. Process
stdout/stderr are captured in that directory. Successful existing conditions
are skipped by default; `--no-resume` reruns them. CPU conditions do not query
GPU state. CUDA conditions are admitted only when `nvidia-smi` reports an
unreserved GPU above the free-memory threshold, and the selected index is
held for the process lifetime through `CUDA_VISIBLE_DEVICES`.

Multiple dataset sweep files can share one scheduler and reservation pool:

```bash
python scripts/run_sweep_parallel.py \
  --config configs/revision/cora_l1_closure.yaml configs/revision/pubmed_l1_closure.yaml \
  --output experiments/results/closure --run --max-workers 2
```

With multiple configs, outputs are grouped by config stem (for example
`closure/cora/run_0001_*` and `closure/pubmed/run_0001_*`) and each config has
its own `.sweep_configs/` directory. A single config keeps the original flat
layout. This lets independent datasets use available CPU/GPU slots without
starting separate scheduler processes that could oversubscribe a GPU.

W&B logging is opt-in and happens after a subprocess has finished:

```bash
python scripts/run_sweep_parallel.py \
  --config configs/sweeps/cora_smoke.yaml \
  --output experiments/results/cora --run --max-workers 2 \
  --wandb-project TMLR --wandb-mode offline
```

The launcher lazily imports W&B only in this mode and creates one run per
condition. It loads the *saved resolved* `config.yaml` (falling back to the
scalar condition only when a process fails before writing that file), uploads
that config, each row in `metrics.csv`, and flattened scalar values from
`result.json`. `offline` is the default tracking
mode when enabled; use `--wandb-mode online` only when network logging is
intended. If W&B is not requested, no W&B import or network action occurs.

Local result files remain authoritative. W&B is a searchable observability
copy, not a registry, source of scientific truth, or replacement for the
provenance/hash fields written by the runner.

## Scope and limitations

The older `experiments/scheduler/` implementation is not used by this
launcher. It targets the historical Ray platform and contains machine-specific
paths; this wrapper is path-independent and delegates to the existing scalar
command. It deliberately does not add a queue database, retry policy, model
resource predictor, or training-loop instrumentation.

The scheduler reserves one GPU per process based on point-in-time free memory
(so a one-GPU host runs one CUDA job at a time by default). It cannot predict a
run's future peak or split one process across devices. A CUDA condition waits
while no eligible device is free, so check the requested device and threshold
before leaving a long unattended queue. Results should be audited from the
local `result.json`/`config.yaml` files before publication.
