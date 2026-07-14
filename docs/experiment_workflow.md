# Experiment workflow

FedProp has one supported experiment interface. Raw runs live outside the Git
checkout under `$FEDPROP_HOME` (default:
`~/lab/experiment_store/fedprop`). The repository contains code and study
specifications; the research vault contains decisions and frozen paper evidence.

## Install

PyTorch Geometric wheels depend on the local CUDA/PyTorch combination, so install
the tested environment first and then the editable command:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Run

```bash
fedprop doctor
fedprop plan configs/studies/cora_smoke.yaml
fedprop run configs/studies/cora_smoke.yaml
fedprop runs --study cora_smoke
fedprop show <run-id>
```

Repeating `fedprop run` resumes by default: a verified successful run is skipped.
Each matrix element is expanded into a scalar, one-seed atomic run. The default
launcher is sequential because Ray already parallelizes clients within a run.

Canonical study YAMLs use stable scientific method IDs and an explicit seed
schedule. The effective seed bundle is written into every resolved run config.
All output paths and tracking settings are excluded from scientific identity.

## Storage contract

```text
$FEDPROP_HOME/
├── attempts/<study>/<run>/<attempt>/  # running, failed, or interrupted work
├── runs/<study>/<run>/                # validated immutable successes
├── index/runs.csv                     # disposable, atomically rebuilt index
├── cache/
├── wandb/
└── legacy/inventory/
```

`manifest.json` in an immutable successful run is the source of truth.
`index/runs.csv` is derived and may be deleted and rebuilt at any time. Workers
never append to the shared CSV.

Legacy scripts remain locked. `FEDPROP_ALLOW_LEGACY_RUN=1` exists for focused
compatibility tests and historical recovery, not for new paper evidence.
