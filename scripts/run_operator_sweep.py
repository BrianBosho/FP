"""Declare and launch small adjacency/diffusion operator grids.

The YAML keeps the scientific choices visible instead of introducing another
study framework::

    base:
      dataset: Cora
      num_clients: 10
      device: cpu
    adjacency:
      h: [1, 2]
    diffusion:
      h: [1]
      T: [10, 25]
      diffusion_t: [0.1]

Use ``--dry-run`` (the safe default) to inspect conditions.  ``--run`` writes
one scalar config per condition and invokes the simple ``fedprop`` command.
No datasets are loaded by this launcher itself.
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


def _grid(block: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    # Keep the two scientific axes in the familiar h then T order; any
    # additional operator hyperparameters remain deterministic alphabetically.
    keys = [key for key in ("h", "T") if key in block]
    keys += sorted(key for key in block if key not in {"h", "T"})
    choices: list[list[Any]] = []
    for key in keys:
        values = block[key]
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Sequence):
            values = [values]
        values = list(values)
        if not values:
            raise ValueError(f"{name}.{key} must not be empty")
        choices.append(values)
    return [dict(zip(keys, row)) for row in itertools.product(*choices)] or [{}]


def expand_operator_sweep(raw: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return deterministic ``(name, scalar_config)`` operator conditions."""

    base = raw.get("base", {})
    if not isinstance(base, Mapping):
        raise ValueError("base must be a mapping")
    base = dict(base)
    base.update({key: value for key, value in raw.items() if key not in {"base", "adjacency", "diffusion", "sweep"}})
    conditions: list[tuple[str, dict[str, Any]]] = []
    for operator, method in (("adjacency", "fedprop_adjacency_v1"), ("diffusion", "fedprop_diffusion_v1")):
        block = raw.get(operator)
        if block is None:
            continue
        if not isinstance(block, Mapping):
            raise ValueError(f"{operator} must be a mapping of grid fields")
        for values in _grid(block, operator):
            config = dict(base)
            config["method"] = str(values.pop("method", method))
            name_values: list[str] = []
            for key, value in values.items():
                if key == "h":
                    config["hop"] = value
                    name_values.append(f"h-{_safe(value)}")
                elif key == "T":
                    config["num_iterations"] = value
                    name_values.append(f"T-{_safe(value)}")
                else:
                    config[key] = value
                    name_values.append(f"{key}-{_safe(value)}")
            name = f"{operator}_" + ("_".join(name_values) or "default")
            conditions.append((name, config))
    return conditions


def _safe(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-") or "value"


def build_commands(
    conditions: Sequence[tuple[str, Mapping[str, Any]]],
    output_root: str | Path,
    runner_command: str = "fedprop",
) -> list[tuple[str, Path, list[str]]]:
    prefix = shlex.split(runner_command)
    if not prefix:
        raise ValueError("runner command cannot be empty")
    root = Path(output_root)
    return [
        (
            name,
            root / name,
            prefix
            + [
                "--config",
                str(root / ".operator_sweep_configs" / f"{index + 1:04d}.yaml"),
                "--output",
                str(root / name),
            ],
        )
        for index, (name, _config) in enumerate(conditions)
    ]


def run_operator_sweep(
    config_path: str | Path,
    output_root: str | Path,
    *,
    runner_command: str = "fedprop",
    execute: bool = False,
) -> int:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("operator sweep config must be a mapping")
    conditions = expand_operator_sweep(raw)
    commands = build_commands(conditions, output_root, runner_command)
    print(f"planned {len(conditions)} operator condition(s)")
    failures = 0
    for index, ((name, config), (_same, run_dir, command)) in enumerate(zip(conditions, commands), 1):
        print(f"[{index}/{len(conditions)}] {name}")
        print("  config:", json.dumps(config, sort_keys=True, default=str))
        print("  command:", " ".join(shlex.quote(part) for part in command))
        if not execute:
            continue
        config_path_out = Path(output_root) / ".operator_sweep_configs" / f"{index:04d}.yaml"
        config_path_out.parent.mkdir(parents=True, exist_ok=True)
        config_path_out.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            failures += 1
            print(f"FAIL {name} (exit {completed.returncode})", file=sys.stderr)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runner-command", default="fedprop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="invoke fedprop after printing the plan")
    mode.add_argument("--dry-run", action="store_true", help="print only (the default)")
    args = parser.parse_args(argv)
    return run_operator_sweep(args.config, args.output, runner_command=args.runner_command, execute=args.run)


if __name__ == "__main__":
    raise SystemExit(main())
