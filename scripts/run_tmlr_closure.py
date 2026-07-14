"""Delegate a frozen TMLR closure matrix to the small sequential sweep runner.

The closure YAML must contain a ``sweep`` mapping (and may contain ``base:`` or
direct scalar fields).  This wrapper validates that shape, prints the planned
delegation, and never imports manuscript or LaTeX code.  ``--run`` is required
to execute; the default is a dry-run.
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

try:  # Works both as ``python scripts/run_tmlr_closure.py`` and as a module.
    from scripts.run_sweep import expand_sweep, run_sweep
except ModuleNotFoundError:  # pragma: no cover - exercised by script invocation
    from run_sweep import expand_sweep, run_sweep


def load_frozen_matrix(path: str | Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("closure matrix must be a YAML mapping")
    sweep = raw.get("sweep")
    if not isinstance(sweep, Mapping) or not sweep:
        raise ValueError("closure matrix must declare a non-empty 'sweep' mapping")
    return dict(raw)


def delegate_closure(
    config: str | Path,
    output: str | Path,
    *,
    dry_run: bool = True,
    runner_command: str = "fedprop",
    resume: bool = True,
    keep_going: bool = False,
) -> int:
    frozen = load_frozen_matrix(config)
    print(f"planned {len(expand_sweep(frozen))} closure condition(s)")
    print(f"delegating frozen closure matrix: {config} -> {output}")
    print(f"runner command: {shlex.join([runner_command])}")
    return run_sweep(
        config,
        output,
        fedprop_command=runner_command,
        dry_run=dry_run,
        resume=resume,
        keep_going=keep_going,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="frozen closure YAML")
    parser.add_argument("--output", required=True)
    parser.add_argument("--runner-command", default="fedprop")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute the delegated sweep")
    mode.add_argument("--dry-run", action="store_true", help="print only (the default)")
    args = parser.parse_args(argv)
    return delegate_closure(
        args.config,
        args.output,
        dry_run=not args.run,
        runner_command=args.runner_command,
        resume=not args.no_resume,
        keep_going=args.keep_going,
    )


if __name__ == "__main__":
    raise SystemExit(main())
