"""Summarize simple FedProp result directories into an authoritative CSV.

The input is a results root containing one or more directories with
``result.json``.  The output has one row for every well-formed result record;
failed records remain visible with ``status=failure``.  Malformed JSON is
excluded and counted in the concise stderr summary.  This utility intentionally
uses only the standard library and has no dependency on pandas, a database, or
manuscript/LaTeX code.

Examples::

    python scripts/summarize_results.py experiments/results/cora
    python scripts/summarize_results.py experiments/results/cora \
        --output experiments/results/cora.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping


FIELDNAMES = [
    "dataset",
    "method",
    "seed",
    "primary_test_accuracy",
    "client_macro_accuracy",
    "lower_tail_accuracy",
    "macro_f1",
    "balanced_accuracy",
    "best_round",
    "status",
    "output_path",
]


def _at(record: Mapping[str, Any], *path: str) -> Any:
    value: Any = record
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _first(record: Mapping[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        value = _at(record, *path)
        if value is not None:
            return value
    return None


def _row(record: Mapping[str, Any], output_path: Path) -> dict[str, Any]:
    """Project both the simple result schema and compatible legacy nesting."""

    return {
        "dataset": _first(record, ("dataset",), ("metrics", "dataset"), ("summary", "dataset")),
        "method": _first(record, ("method",), ("metrics", "method"), ("summary", "method")),
        # A scalar experiment seed is preferred.  For independently seeded
        # bundles, partition is the most useful single condition identifier.
        "seed": _first(
            record,
            ("seed",),
            ("experiment_seed",),
            ("seed_bundle", "partition"),
            ("metrics", "seed"),
            ("metrics", "metadata", "seed"),
        ),
        "primary_test_accuracy": _first(
            record,
            ("primary_test_accuracy",),
            ("primary_test_metric",),
            ("test_accuracy",),
            ("metrics", "test_accuracy"),
            ("metrics", "evaluation", "global_test", "accuracy"),
            ("metrics", "evaluation", "client_test", "global_micro_accuracy"),
        ),
        "client_macro_accuracy": _first(
            record,
            ("client_macro_accuracy",),
            ("metrics", "evaluation", "client_test", "client_macro_accuracy"),
        ),
        "lower_tail_accuracy": _first(
            record,
            ("lower_tail_accuracy",),
            ("metrics", "evaluation", "client_test", "lower_tail_accuracy"),
        ),
        "macro_f1": _first(
            record,
            ("macro_f1",),
            ("metrics", "macro_f1"),
            ("metrics", "evaluation", "client_test", "macro_f1"),
            ("metrics", "evaluation", "global_test", "macro_f1"),
        ),
        "balanced_accuracy": _first(
            record,
            ("balanced_accuracy",),
            ("metrics", "balanced_accuracy"),
            ("metrics", "evaluation", "client_test", "balanced_accuracy"),
            ("metrics", "evaluation", "global_test", "balanced_accuracy"),
        ),
        "best_round": _first(record, ("best_round",), ("metrics", "best_round")),
        "status": record.get("status"),
        "output_path": str(output_path.resolve()),
    }


def read_results(results_root: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read ``result.json`` files recursively and return rows plus counts."""

    root = Path(results_root)
    if not root.is_dir():
        raise FileNotFoundError(f"results root is not a directory: {root}")

    rows: list[dict[str, Any]] = []
    counts = {"scanned": 0, "successful": 0, "failed": 0, "malformed": 0}
    for path in sorted(root.rglob("result.json")):
        counts["scanned"] += 1
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            counts["malformed"] += 1
            continue
        if not isinstance(record, Mapping) or record.get("status") not in {"success", "failure"}:
            counts["malformed"] += 1
            continue
        status = str(record["status"])
        counts["successful" if status == "success" else "failed"] += 1
        rows.append(_row(record, path.parent))
    return rows, counts


def write_csv(rows: list[Mapping[str, Any]], handle: Any) -> None:
    writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def summarize_results(results_root: str | Path, output: str | Path | None = None) -> dict[str, int]:
    """Write a CSV to ``output`` or stdout and return scan counts."""

    rows, counts = read_results(results_root)
    if output is None:
        write_csv(rows, sys.stdout)
    else:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            write_csv(rows, handle)
    print(
        "summary: "
        + " ".join(f"{key}={value}" for key, value in (*counts.items(), ("rows", len(rows)))),
        file=sys.stderr,
    )
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", help="Directory to scan recursively")
    parser.add_argument("--output", help="CSV path; defaults to stdout")
    args = parser.parse_args(argv)
    summarize_results(args.results_root, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
