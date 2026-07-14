"""The single supported command-line interface for FedProp experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from src.fedgnn.experiments.run_store import RunStore


def _store(home: str | None) -> RunStore:
    return RunStore(home=home)


def _cmd_doctor(args: argparse.Namespace) -> int:
    from src.fedgnn.utils.project_paths import find_repo_root

    store = _store(args.home)
    repo = find_repo_root()
    checks: list[tuple[str, bool, str]] = []
    checks.append(("run store", os.access(store.home, os.W_OK), str(store.home)))
    checks.append(("repository", repo.exists(), str(repo)))
    for module in ("torch", "torch_geometric", "ray", "omegaconf", "yaml"):
        try:
            __import__(module)
            checks.append((module, True, "importable"))
        except Exception as error:
            checks.append((module, False, str(error)))
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        checks.append(("git tree", not status, "clean" if not status else "dirty"))
    except Exception as error:
        checks.append(("git tree", False, str(error)))
    for label, passed, detail in checks:
        print(f"{'OK' if passed else 'WARN':4}  {label:16} {detail}")
    # A dirty tree is reported but does not make exploratory work impossible.
    required = [passed for label, passed, _ in checks if label != "git tree"]
    return 0 if all(required) else 1


def _condition_plan(
    config: str, store: RunStore
) -> tuple[list[Any], list[dict[str, Any]]]:
    from src.fedgnn.experiments.materialization import materialize_condition
    from src.fedgnn.experiments.runner import describe_condition
    from src.fedgnn.experiments.study import expand_study, iter_condition_rows

    conditions = expand_study(config)
    rows: list[dict[str, Any]] = []
    materialization_cache: dict[tuple[Any, ...], Any] = {}
    for condition, compact in zip(conditions, iter_condition_rows(conditions)):
        materialized = materialize_condition(
            condition, store.inputs_root, cache=materialization_cache
        )
        identity = describe_condition(condition, materialized)
        rows.append(
            {
                **compact,
                "condition_id": identity.condition_id,
                "run_id": identity.run_id,
            }
        )
    return conditions, rows


def _cmd_plan(args: argparse.Namespace) -> int:
    _, rows = _condition_plan(args.config, _store(args.home))
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    print(f"Planned {len(rows)} atomic run(s)")
    for row in rows:
        print(
            f"{row['index']:>3}  {row['dataset']:<14} {row['method']:<30} "
            f"seed={row['seed']:<3} run={row['run_id']}"
        )
    return 0


def _cmd_run_one(args: argparse.Namespace) -> int:
    from src.fedgnn.experiments.runner import run_atomic_condition
    from src.fedgnn.experiments.study import expand_study

    conditions = expand_study(args.config)
    if args.index < 0 or args.index >= len(conditions):
        raise ValueError(f"condition index out of range: {args.index}")
    store = _store(args.home)
    status, path = run_atomic_condition(conditions[args.index], store)
    print(f"{status}: {path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    store = _store(args.home)
    conditions, rows = _condition_plan(args.config, store)
    failures = 0
    for zero_index, (condition, row) in enumerate(zip(conditions, rows)):
        existing = store.find_run(condition.study_id, row["run_id"], verify=True)
        if existing is not None:
            print(f"SKIP {row['run_id']} (verified success)")
            continue
        command = [
            sys.executable,
            "-m",
            "src.fedgnn.experiments.cli",
            "_run-one",
            args.config,
            "--index",
            str(zero_index),
            "--home",
            str(store.home),
        ]
        print(f"RUN  {row['run_id']} ({zero_index + 1}/{len(rows)})", flush=True)
        completed = subprocess.run(command, cwd=Path.cwd())
        if completed.returncode != 0:
            failures += 1
            print(f"FAIL {row['run_id']} (exit {completed.returncode})", file=sys.stderr)
            if not args.keep_going:
                break
    store.rebuild_index()
    return 1 if failures else 0


def _read_index(store: RunStore) -> list[dict[str, str]]:
    path = store.rebuild_index()
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cmd_runs(args: argparse.Namespace) -> int:
    store = _store(args.home)
    rows = _read_index(store)
    if args.study:
        rows = [row for row in rows if row.get("study_id") == args.study]
    print(f"{len(rows)} run(s)  index={store.index_root / 'runs.csv'}")
    for row in rows:
        print(
            f"{row.get('status', ''):<10} {row.get('run_id', ''):<32} "
            f"{row.get('dataset', ''):<14} {row.get('requested_method', ''):<30} "
            f"{row.get('primary_metric_value', '')}"
        )
    return 0


def _find_run_by_id(store: RunStore, run_id: str, study: str | None) -> Path:
    if study:
        path = store.find_run(study, run_id)
        if path is None:
            raise FileNotFoundError(f"run not found: {study}/{run_id}")
        return path
    matches = list(store.runs_root.glob(f"*/{run_id}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one run matching {run_id!r}; found {len(matches)}")
    return matches[0]


def _cmd_show(args: argparse.Namespace) -> int:
    store = _store(args.home)
    path = _find_run_by_id(store, args.run_id, args.study)
    verification = store.verify_run(path.parent.name, path.name)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    output = {
        "path": str(path),
        "verified": verification.valid,
        "verification_errors": verification.errors,
        "manifest": manifest,
        "summary": summary,
    }
    print(json.dumps(output, indent=2, sort_keys=True, default=str))
    return 0 if verification.valid else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    store = _store(args.home)
    paths = sorted((store.runs_root / args.study).glob("*")) if args.study else sorted(
        store.runs_root.glob("*/*")
    )
    failures = 0
    for path in paths:
        result = store.verify_run(path.parent.name, path.name)
        print(f"{'OK' if result.valid else 'FAIL'} {path.parent.name}/{path.name}")
        for error in result.errors:
            print(f"  - {error}")
        failures += int(not result.valid)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fedprop", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check the local experiment environment")
    doctor.add_argument("--home")
    doctor.set_defaults(func=_cmd_doctor)

    plan = subparsers.add_parser("plan", help="validate and expand a study without training")
    plan.add_argument("config")
    plan.add_argument("--home")
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=_cmd_plan)

    run = subparsers.add_parser("run", help="run a study; verified successes resume automatically")
    run.add_argument("config")
    run.add_argument("--home")
    run.add_argument("--keep-going", action="store_true")
    run.set_defaults(func=_cmd_run)

    runs = subparsers.add_parser("runs", help="rebuild and display the flat run index")
    runs.add_argument("--home")
    runs.add_argument("--study")
    runs.set_defaults(func=_cmd_runs)

    show = subparsers.add_parser("show", help="show and verify one immutable run")
    show.add_argument("run_id")
    show.add_argument("--study")
    show.add_argument("--home")
    show.set_defaults(func=_cmd_show)

    verify = subparsers.add_parser("verify", help="verify canonical run checksums")
    verify.add_argument("--study")
    verify.add_argument("--home")
    verify.set_defaults(func=_cmd_verify)

    private = subparsers.add_parser("_run-one", help=argparse.SUPPRESS)
    private.add_argument("config")
    private.add_argument("--index", required=True, type=int)
    private.add_argument("--home", required=True)
    private.set_defaults(func=_cmd_run_one)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as error:
        print(f"fedprop: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
