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

## Run one experiment

```bash
fedprop --config configs/simple/cora.yaml \
  --output "$FEDPROP_HOME/cora_zero_hop"
```

One config always means one scalar experiment. It writes `config.yaml`,
`metrics.csv`, and an atomic `result.json` in the requested output directory.
The result includes the resolved seed bundle, checkpoint selection, evaluation
metrics, and lightweight provenance/compute metadata.

## Run a sweep

Keep lists and Cartesian products outside the core runner:

```bash
python scripts/run_sweep.py \
  --config configs/sweeps/cora_smoke.yaml \
  --output "$FEDPROP_HOME/cora_smoke" \
  --dry-run
```

Remove `--dry-run` to execute sequentially. Successful runs are skipped only
when their saved scalar config still matches the planned condition. Use
`--keep-going` to retain failures and continue through the remaining cells.

Scalar YAMLs use stable scientific method IDs and explicit seed fields. Sweep
dimensions are expanded by `scripts/run_sweep.py`; the effective seed bundle is
written into every resolved run config. Output paths and tracking settings are
not scientific inputs.

## Storage contract

```text
$FEDPROP_HOME/
└── cora_smoke/
    ├── .sweep_configs/                # generated scalar configs
    └── run_0001_.../
        ├── config.yaml
        ├── metrics.csv
        └── result.json
```

Each result directory is self-describing; no database or global index is
required. Historical study/run-store outputs remain available for recovery but
are not the new evidence path.

Legacy scripts remain locked. `FEDPROP_ALLOW_LEGACY_RUN=1` exists for focused
compatibility tests and historical recovery, not for new paper evidence.
