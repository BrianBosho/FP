"""Thin, explicit launcher for the existing intrinsic reconstruction runner.

This script only constructs the command; the implementation remains in
``src.fedgnn.experiments.run_reconstruction_eval``.  Use ``--dry-run`` (the
safe default) to inspect an explicit config and ``--run`` when ready to launch.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def build_command(
    config: str | Path,
    *,
    python: str = sys.executable,
    dataset: str | None = None,
    method: str | None = None,
    beta: float | None = None,
    seed: int | None = None,
    resume: bool = True,
    force: bool = False,
) -> list[str]:
    command = [python, "-m", "src.fedgnn.experiments.run_reconstruction_eval", "--config", str(config)]
    if dataset is not None:
        command += ["--dataset", dataset]
    if method is not None:
        command += ["--method", method]
    if beta is not None:
        command += ["--beta", str(beta)]
    if seed is not None:
        command += ["--seed", str(seed)]
    if resume:
        command.append("--resume")
    if force:
        command.append("--force")
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="explicit reconstruction YAML")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dataset")
    parser.add_argument("--method")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="invoke the existing runner")
    mode.add_argument("--dry-run", action="store_true", help="print only (the default)")
    args = parser.parse_args(argv)
    command = build_command(
        args.config,
        python=args.python,
        dataset=args.dataset,
        method=args.method,
        beta=args.beta,
        seed=args.seed,
        resume=not args.no_resume,
        force=args.force,
    )
    print("planned 1 reconstruction condition")
    print("command:", " ".join(shlex.quote(part) for part in command))
    if not args.run:
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
