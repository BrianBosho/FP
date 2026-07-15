"""Run a small Cartesian sweep through the one-config ``fedprop`` command.

Example sweep file::

    dataset: Cora
    method: zero_hop_owned_only
    num_rounds: 1
    device: cpu
    sweep:
      experiment_seed: [0, 1]
      method: [zero_hop_owned_only, zero_fill_augmented]

Run it with::

    python scripts/run_sweep.py --config configs/sweeps/cora.yaml \
        --output experiments/results/cora

Each condition gets a scalar YAML file under ``.sweep_configs`` and an output
directory named ``run_0001_*``.  Conditions are expanded in sorted sweep-key
order and run sequentially.  Resume skips only a ``result.json`` with
``status: success`` whose saved ``config.yaml`` still matches that condition;
failures, malformed results, and changed configurations are rerun.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, Mapping):
        raise ValueError("sweep config must be a YAML mapping")
    return dict(value)


def expand_sweep(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand one sweep mapping into deterministic scalar configurations."""

    if not isinstance(raw, Mapping):
        raise ValueError("sweep config must be a mapping")
    supplied_base = raw.get("base", {})
    if supplied_base and not isinstance(supplied_base, Mapping):
        raise ValueError("base must be a mapping when provided")
    base = dict(supplied_base)
    # Supporting both a direct scalar config and an explicit ``base:`` block
    # keeps the file pleasant for one-off experiments without adding a schema.
    base.update({key: value for key, value in raw.items() if key not in {"base", "sweep"}})

    sweep = raw.get("sweep", {})
    if sweep is None:
        sweep = {}
    if not isinstance(sweep, Mapping):
        raise ValueError("sweep must be a mapping from keys to lists")

    keys = sorted(sweep)
    values: list[list[Any]] = []
    for key in keys:
        options = sweep[key]
        if isinstance(options, (str, bytes, Mapping)) or not isinstance(
            options, Sequence
        ):
            raise ValueError(f"sweep[{key!r}] must be a non-empty list")
        options = list(options)
        if not options:
            raise ValueError(f"sweep[{key!r}] must be a non-empty list")
        values.append(options)

    if not keys:
        return [base]
    return [{**base, **dict(zip(keys, choices))} for choices in itertools.product(*values)]


def _safe_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return text[:40] or "value"


def condition_name(index: int, config: Mapping[str, Any], sweep_keys: Sequence[str]) -> str:
    pieces = [f"run_{index + 1:04d}"]
    for key in sweep_keys:
        pieces.append(f"{_safe_name(key)}-{_safe_name(config[key])}")
    return "_".join(pieces)


def _contains_expected(actual: Any, expected: Any) -> bool:
    """Return whether ``actual`` contains the expected scalar config subset."""

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return False
        return all(
            key in actual and _contains_expected(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def successful_match(output_dir: str | Path, expected_config: Mapping[str, Any]) -> bool:
    """Check for a complete, successful result matching this config."""

    try:
        # Compare the canonical scalar condition (for example zero-hop
        # resolves hop=1 from a sweep base to its effective hop=0).
        from src.fedgnn.simple_cli import _resolve_config

        expected_config = _resolve_config(expected_config)
    except (ImportError, ValueError):
        # Generic/fake runner configs used outside FedProp have no scalar
        # schema; retain the original subset comparison for those callers.
        pass

    # Scheduling/resource fields may change without changing the scientific
    # condition. This lets a sequentially completed scalar result be resumed
    # when the remaining queue switches to concurrent Ray execution.
    execution_only = {
        "client_execution",
        "max_concurrent_clients",
        "client_num_gpus",
        "ray_num_gpus",
        "ray_object_store_memory_bytes",
        "keep_data_on_gpu",
        "fuse_train_get_params",
        "require_all_clients",
        "optimizer_state_policy",
    }
    comparable_expected = {
        key: value for key, value in expected_config.items()
        if key not in execution_only
    }

    output = Path(output_dir)
    try:
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        saved_config = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, yaml.YAMLError):
        return False
    return (
        isinstance(result, Mapping)
        and result.get("status") == "success"
        and isinstance(saved_config, Mapping)
        and _contains_expected(saved_config, comparable_expected)
    )


def _write_scalar_config(path: Path, config: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=True)


def run_sweep(
    config_path: str | Path,
    output_root: str | Path,
    *,
    fedprop_command: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
    keep_going: bool = False,
) -> int:
    """Run or print all conditions, returning a process-style exit code."""

    raw = _load_yaml(config_path)
    configs = expand_sweep(raw)
    sweep = raw.get("sweep") or {}
    sweep_keys = sorted(sweep) if isinstance(sweep, Mapping) else []
    root = Path(output_root)
    if fedprop_command is None:
        # Use the interpreter running the sweep so an editable checkout works
        # even when the console-script directory is not on PATH.
        command_prefix = [sys.executable, "-m", "src.fedgnn.simple_cli"]
    else:
        command_prefix = shlex.split(fedprop_command)
    if not command_prefix:
        raise ValueError("fedprop command cannot be empty")

    failures = 0
    for index, config in enumerate(configs):
        name = condition_name(index, config, sweep_keys)
        run_dir = root / name
        scalar_path = root / ".sweep_configs" / f"{index + 1:04d}.yaml"
        command = command_prefix + [
            "--config",
            str(scalar_path),
            "--output",
            str(run_dir),
        ]
        if dry_run:
            print(f"[{index + 1}/{len(configs)}] {name}")
            print("  config:", json.dumps(config, sort_keys=True, default=str))
            print("  command:", " ".join(shlex.quote(part) for part in command))
            continue

        if resume and successful_match(run_dir, config):
            print(f"SKIP {name} (matching successful result)", flush=True)
            continue

        _write_scalar_config(scalar_path, config)
        print(f"RUN  {name} ({index + 1}/{len(configs)})", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            failures += 1
            print(f"FAIL {name} (exit {completed.returncode})", file=sys.stderr)
            if not keep_going:
                break
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML base config plus sweep mapping")
    parser.add_argument("--output", required=True, help="Root directory for condition outputs")
    parser.add_argument(
        "--fedprop-command",
        default=None,
        help="Override the one-run command (default: current Python -m src.fedgnn.simple_cli)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print conditions without running"
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="Rerun successful conditions"
    )
    parser.add_argument(
        "--keep-going", action="store_true", help="Continue after a failed condition"
    )
    args = parser.parse_args(argv)
    return run_sweep(
        args.config,
        args.output,
        fedprop_command=args.fedprop_command,
        dry_run=args.dry_run,
        resume=not args.no_resume,
        keep_going=args.keep_going,
    )


if __name__ == "__main__":
    raise SystemExit(main())
