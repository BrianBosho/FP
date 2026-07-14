# FedProp

This repository contains code for running Federated Learning experiments with Graph Neural Networks (GNNs). It allows you to train GNN models in a federated setting across multiple clients and evaluate their performance.

## Quick start

```bash
# Install the tested runtime, then the command.
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# Keep all generated data outside this checkout.
export FEDPROP_HOME="$HOME/lab/experiment_store/fedprop"

# Run one fully specified experiment.
fedprop --config configs/simple/cora.yaml --output "$FEDPROP_HOME/cora_zero_hop"

# Expand a small sweep outside the core runner when needed.
python scripts/run_sweep.py --config configs/sweeps/cora_smoke.yaml \
  --output "$FEDPROP_HOME/cora_smoke"
```

Each scalar run writes `config.yaml`, streamed `metrics.csv`, and an atomic
`result.json` under the requested output directory. The result includes the
resolved seed bundle, checkpoint choice, evaluation metrics, and lightweight
provenance/compute metadata.

For the storage and schema contract, see
[`docs/experiment_workflow.md`](docs/experiment_workflow.md) and
[`docs/result_schema.md`](docs/result_schema.md).

The old `src.experiments.*` and `src.fedgnn.experiments.run_*` launchers are
locked for new work. They remain only for historical recovery and compatibility
tests; do not use them for new manuscript evidence.

## What is here

FedProp trains GCN and GAT models in a federated graph-learning setting. Study
files under `configs/studies/` define experiment matrices; each matrix element
becomes one scalar, one-seed run. Generated data is kept out of the Git checkout.

Python 3.10 or newer is required. PyTorch Geometric extensions must match the
installed PyTorch/CUDA build; use the matching wheel index from
<https://data.pyg.org/whl/> if pip tries to compile them locally.

## The experiment interface

The core has one command for one scalar configuration:

```bash
fedprop --config configs/simple/cora.yaml --output "$FEDPROP_HOME/cora_zero_hop"
```

Lists and Cartesian products belong in `scripts/run_sweep.py`; the core rejects
them so one config always means one experiment. Use `--dry-run` to inspect a
plan and the default resume behavior to skip only matching successful results.
The historical study/run-store commands remain available only through legacy
modules for old-result recovery.

## Legacy notice

The old `src.experiments.*`, `src.fedgnn.experiments.run_*`, `conf/`, and shell
launchers are retained only to recover historical results and support
compatibility tests. They are not supported entry points for new evidence.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
