"""Validate revision sweep YAMLs without loading data or starting training.

Examples::

    python scripts/validate_revision_configs.py configs/revision/*.yaml
    python scripts/run_tmlr_closure.py \
        --config configs/revision/cora_l1_closure.yaml \
        --output "$FEDPROP_HOME/revision/cora" --dry-run

The validator expands every Cartesian condition, checks it against the strict
one-config schema, and verifies that each sweep contains all six primary
methods.  It is intentionally a small preflight tool; it does not create run
directories and does not invoke the runner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

# Make direct ``python scripts/validate_revision_configs.py`` invocation work
# without requiring an editable install of the repository.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sweep import expand_sweep
from src.fedgnn.methods import PRIMARY_METHODS
from src.fedgnn.simple_cli import _resolve_config


REQUIRED_PROTOCOL = {
    "model": "GCN",
    "num_clients": 10,
    "hop": 1,
    "use_pe": False,
    "partition_label_policy": "train_only",
    "fulltraining_flag": False,
    "aggregation": "fedavg_weighted",
    "evaluation_checkpoint": "best_validation",
    "checkpoint_metric": "validation_loss",
}


def validate_config(path: str | Path) -> dict[str, Any]:
    """Return a compact validation report or raise ``ValueError``."""

    source = Path(path)
    import yaml

    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: top level must be a mapping")
    if "matrix" in raw:
        raise ValueError(f"{source}: use 'sweep', not the legacy 'matrix' key")
    if not isinstance(raw.get("sweep"), dict) or not raw["sweep"]:
        raise ValueError(f"{source}: missing non-empty 'sweep' mapping")

    conditions = expand_sweep(raw)
    methods = {str(condition["method"]) for condition in conditions}
    missing = sorted(PRIMARY_METHODS - methods)
    extra = sorted(methods - PRIMARY_METHODS)
    if missing or extra:
        detail = []
        if missing:
            detail.append("missing methods: " + ", ".join(missing))
        if extra:
            detail.append("unknown methods: " + ", ".join(extra))
        raise ValueError(f"{source}: " + "; ".join(detail))

    datasets = sorted({str(condition.get("dataset")) for condition in conditions})
    seeds = sorted({int(condition["experiment_seed"]) for condition in conditions})
    betas = sorted({float(condition["beta"]) for condition in conditions}, reverse=True)
    for index, condition in enumerate(conditions, start=1):
        for key, expected in REQUIRED_PROTOCOL.items():
            if condition.get(key) != expected:
                raise ValueError(
                    f"{source}: condition {index} violates {key}={expected!r}; "
                    f"got {condition.get(key)!r}"
                )
        # _resolve_config is the authoritative scalar-schema check.  It also
        # rejects accidental list-valued scientific fields after expansion.
        _resolve_config(condition)

    if "smoke" in source.stem:
        tier = "smoke"
    elif "diagnostic" in source.stem:
        tier = "diagnostic"
    else:
        tier = "primary"
    return {
        "config": str(source),
        "tier": tier,
        "conditions": len(conditions),
        "datasets": datasets,
        "methods": sorted(methods),
        "seeds": seeds,
        "betas": betas,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable reports")
    args = parser.parse_args(argv)

    reports = []
    for path in args.configs:
        try:
            reports.append(validate_config(path))
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))

    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True))
    else:
        for report in reports:
            print(
                f"OK {report['config']} [{report['tier']}]: {report['conditions']} condition(s), "
                f"datasets={','.join(report['datasets'])}, "
                f"seeds={len(report['seeds'])}, betas={report['betas']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
