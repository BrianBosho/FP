"""Check that a completed scalar sweep has the expected successful records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re
from typing import Any


METHODS = {
    "zero_hop_owned_only",
    "zero_fill_augmented",
    "client_mean_fill_augmented",
    "fedprop_adjacency_v1",
    "fedprop_diffusion_v1",
    "full_features_augmented",
}
BAD_LOG_PATTERNS = (
    re.compile(r"cuda out of memory", re.IGNORECASE),
    re.compile(r"out of memory", re.IGNORECASE),
    re.compile(r"actor.*lost", re.IGNORECASE),
    re.compile(r"requested.*cuda.*falling back to cpu", re.IGNORECASE),
)


def _check_recovery_bundle(run_dir: Path, metrics: dict[str, Any]) -> int:
    """Require explicit client records and the selected-model checkpoint."""

    if metrics.get("checkpoint_surface") != "client_macro":
        raise RuntimeError(f"{run_dir}: checkpoint_surface is not client_macro")
    for name in ("config.yaml", "metrics.csv", "client_metrics.csv", "checkpoint.pt", "checkpoint.json"):
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"{run_dir}: missing or empty {name}")
    with (run_dir / "client_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rounds = int(metrics.get("rounds_executed") or 0)
    clients = int(metrics.get("num_clients") or 0)
    expected = 2 * rounds * clients + clients
    if len(rows) != expected:
        raise RuntimeError(
            f"{run_dir}: expected {expected} client records, found {len(rows)}"
        )
    expected_ids = set(range(clients))
    for round_index in range(1, rounds + 1):
        for surface in ("local_post_train", "aggregated_global_post_fedavg"):
            selected = [
                row for row in rows
                if int(row["round"]) == round_index
                and row.get("model_surface") == surface
                and row.get("split") == "validation"
            ]
            if len(selected) != clients or {int(row["client_id"]) for row in selected} != expected_ids:
                raise RuntimeError(
                    f"{run_dir}: round {round_index} {surface} records are incomplete"
                )
            if any(
                int(row["n_samples"]) <= 0 or row["loss"] == "" or row["accuracy"] == ""
                for row in selected
            ):
                raise RuntimeError(
                    f"{run_dir}: round {round_index} {surface} contains empty/non-finite metrics"
                )
    test_rows = [
        row for row in rows
        if row.get("model_surface") == "selected_global_checkpoint" and row.get("split") == "test"
    ]
    if len(test_rows) != clients or {int(row["client_id"]) for row in test_rows} != set(range(clients)):
        raise RuntimeError(f"{run_dir}: selected checkpoint test records are incomplete")
    checkpoint = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
    if checkpoint.get("checkpoint_surface") != "client_macro":
        raise RuntimeError(f"{run_dir}: checkpoint metadata surface is not client_macro")
    return len(rows)


def _records(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    records: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(root.rglob("result.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(record, dict):
            records.append((path.parent, record))
    return records


def check_store(root: str | Path, *, expected_count: int, marker: str | Path | None = None) -> dict[str, Any]:
    base = Path(root)
    records = _records(base)
    if len(records) != expected_count:
        raise RuntimeError(
            f"expected {expected_count} result.json files under {base}, found {len(records)}"
        )

    methods: Counter[str] = Counter()
    checks: list[dict[str, Any]] = []
    for run_dir, record in records:
        if record.get("status") != "success":
            raise RuntimeError(f"{run_dir}: status is {record.get('status')!r}")
        method = str(record.get("method"))
        methods[method] += 1
        metrics = record.get("metrics") or {}
        metadata = dict(metrics.get("metadata") or {})
        record_metadata = record.get("metadata") or {}
        if isinstance(record_metadata, dict):
            metadata.update(record_metadata)
            if isinstance(record_metadata.get("execution"), dict):
                execution_metadata = dict(metadata.get("execution") or {})
                execution_metadata.update(record_metadata["execution"])
                metadata["execution"] = execution_metadata
        execution = metadata.get("execution") or {}
        if metadata.get("device") != "cuda":
            raise RuntimeError(f"{run_dir}: result did not record CUDA execution")
        backend = str(execution.get("backend") or "")
        if backend not in {"ray", "sequential"}:
            raise RuntimeError(f"{run_dir}: unknown execution backend {backend!r}")
        num_clients = int(execution.get("num_clients") or 0)
        if num_clients <= 0:
            raise RuntimeError(f"{run_dir}: missing client-count execution metadata")
        if int(execution.get("max_concurrent_clients") or 0) > num_clients:
            raise RuntimeError(f"{run_dir}: max_concurrent_clients exceeds client count")
        expected_concurrent = (
            1
            if backend == "sequential"
            else (6 if str(record.get("dataset")).lower() == "ogbn-arxiv" else num_clients)
        )
        actual_concurrent = int(execution.get("max_concurrent_clients") or 0)
        if actual_concurrent < 1:
            raise RuntimeError(f"{run_dir}: missing max_concurrent_clients execution metadata")
        if actual_concurrent != expected_concurrent:
            raise RuntimeError(
                f"{run_dir}: expected max_concurrent_clients={expected_concurrent}, "
                f"got {actual_concurrent!r}"
            )
        if bool(execution.get("all_clients_simultaneous")) != (expected_concurrent == num_clients):
            raise RuntimeError(f"{run_dir}: all_clients_simultaneous metadata is inconsistent")
        actor_memory = execution.get("actor_memory_final") or []
        if backend == "ray":
            if len(actor_memory) != num_clients:
                raise RuntimeError(
                    f"{run_dir}: expected memory stats for {num_clients} actors, got {len(actor_memory)}"
                )
            if not all(float(item.get("peak_gpu_mb") or 0.0) > 0.0 for item in actor_memory):
                raise RuntimeError(f"{run_dir}: at least one Ray client reported no CUDA allocation")
        if not isinstance(metrics.get("rounds"), list) or not metrics["rounds"]:
            raise RuntimeError(f"{run_dir}: no per-round metrics recorded")
        client_record_count = _check_recovery_bundle(run_dir, metrics)
        for log_name in ("process.stdout.log", "process.stderr.log"):
            path = run_dir / log_name
            if path.exists():
                text = path.read_text(encoding="utf-8", errors="replace")
                for pattern in BAD_LOG_PATTERNS:
                    if pattern.search(text):
                        raise RuntimeError(f"{run_dir}: log matches {pattern.pattern!r}")
        checks.append(
            {
                "run": run_dir.name,
                "method": method,
                "device": metadata.get("device"),
                "num_clients": num_clients,
                "all_clients_simultaneous": execution.get("all_clients_simultaneous"),
                "rounds_executed": metrics.get("rounds_executed"),
                "client_record_count": client_record_count,
            }
        )
    if set(methods) != METHODS:
        raise RuntimeError(f"method set mismatch: expected {sorted(METHODS)}, got {sorted(methods)}")

    result = {
        "status": "passed",
        "root": str(base.resolve()),
        "count": len(records),
        "method_counts": dict(sorted(methods.items())),
        "checks": checks,
    }
    if marker is not None:
        marker_path = Path(marker)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("--marker")
    args = parser.parse_args()
    print(json.dumps(check_store(args.output, expected_count=args.expected_count, marker=args.marker), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
