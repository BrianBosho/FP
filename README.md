# FedProp

This repository contains code for running Federated Learning experiments with Graph Neural Networks (GNNs). It allows you to train GNN models in a federated setting across multiple clients and evaluate their performance.

## Quick start

```bash
# Install the tested runtime, then the command.
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# Keep all generated data outside this checkout.
export FEDPROP_HOME="$HOME/lab/experiment_store/fedprop"

# Validate, inspect, run, and find the result.
fedprop doctor
fedprop plan configs/studies/cora_smoke.yaml
fedprop run configs/studies/cora_smoke.yaml
fedprop runs --study cora_smoke
```

Repeating the same `fedprop run` command verifies and skips existing successful
runs. Each atomic run saves requested/resolved configuration, streamed metrics,
logs, summary, checksums, and provenance under
`$FEDPROP_HOME/runs/<study>/<run_id>/`.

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

Use only these commands for new experiments:

```bash
fedprop doctor                              # check the environment
fedprop plan configs/studies/cora_smoke.yaml # validate and expand a study
fedprop run configs/studies/cora_smoke.yaml  # run or resume it
fedprop runs --study cora_smoke              # list indexed runs
fedprop show <run-id> --study cora_smoke      # inspect one run
fedprop verify --study cora_smoke             # verify stored checksums
```

Create new study specifications in `configs/studies/`; shared defaults live in
`configs/defaults.yaml`. See [`docs/experiment_workflow.md`](docs/experiment_workflow.md)
for the workflow and [`docs/result_schema.md`](docs/result_schema.md) for the
run-bundle contract.

## Legacy notice

The old `src.experiments.*`, `src.fedgnn.experiments.run_*`, `conf/`, and shell
launchers are retained only to recover historical results and support
compatibility tests. They are not supported entry points for new evidence.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
