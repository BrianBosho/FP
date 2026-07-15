"""Small, local result contract for one federated experiment.

This module is deliberately independent of the experiment platform.  A caller
creates :class:`ExperimentOutput` for one output directory and gets ordinary,
portable files::

    output/
      config.yaml       # resolved configuration
      metrics.csv       # one row per round, appended as training runs
      client_metrics.csv # long-form client validation/test records
      checkpoint.pt     # selected server-model weights
      checkpoint.json   # compact checkpoint protocol metadata
      result.json       # final success or failure record, written atomically

There are no run IDs, registries, databases, Ray, W&B, pandas, or implicit
global state here.  The existing ``src.fedgnn.results`` module remains as a
compatibility layer for the platform while callers migrate to this contract.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml


class OutputValidationError(ValueError):
    """Raised when an output record cannot be represented safely."""


def _check_json(value: Any, path: str = "value") -> None:
    """Validate JSON-compatible values without importing ML dependencies."""

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OutputValidationError(f"non-finite value at {path}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise OutputValidationError(f"non-string key at {path}")
            _check_json(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_json(item, f"{path}[{index}]")
        return
    raise OutputValidationError(
        f"unsupported value at {path}: {type(value).__name__}; "
        "convert tensors/arrays to Python values first"
    )


def _atomic_text(path: Path, text: str) -> None:
    """Replace ``path`` atomically, cleaning up a failed temporary write."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Replace a binary artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_config(output_dir: str | Path, resolved_config: Mapping[str, Any]) -> Path:
    """Write a resolved configuration and return its path.

    ``safe_dump`` is used so the file remains a portable YAML document rather
    than a Python-specific object serialization.
    """

    if not isinstance(resolved_config, Mapping):
        raise OutputValidationError("resolved_config must be a mapping")
    _check_json(resolved_config, "config")
    path = Path(output_dir) / "config.yaml"
    text = yaml.safe_dump(dict(resolved_config), sort_keys=True)
    _atomic_text(path, text)
    return path


def _read_header(path: Path) -> list[str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle), None)


def append_metrics(output_dir: str | Path, metrics: Mapping[str, Any]) -> Path:
    """Append one scalar per-round metrics row to ``metrics.csv``.

    The first row defines a stable, sorted header.  Later rows must contain the
    same fields; silently changing schemas mid-run makes result summaries
    ambiguous, so it is rejected explicitly.
    """

    if not isinstance(metrics, Mapping) or not metrics:
        raise OutputValidationError("metrics must be a non-empty mapping")
    _check_json(metrics, "metrics")
    for key, value in metrics.items():
        if not isinstance(key, str):
            raise OutputValidationError("metric names must be strings")
        if isinstance(value, (Mapping, list, tuple)):
            raise OutputValidationError(
                f"metric {key!r} must be scalar; write structured data to result.json"
            )

    path = Path(output_dir) / "metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = _read_header(path)
    expected = fields or sorted(metrics)
    actual = sorted(metrics)
    if sorted(expected) != actual:
        raise OutputValidationError(
            f"metrics schema changed: expected {sorted(expected)}, got {actual}"
        )

    is_new = fields is None
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=expected, extrasaction="raise")
        if is_new:
            writer.writeheader()
        writer.writerow(dict(metrics))
        handle.flush()
        os.fsync(handle.fileno())
    return path


_CLIENT_METRIC_FIELDS = (
    "client_id",
    "round",
    "model_surface",
    "split",
    "loss",
    "accuracy",
    "n_samples",
)


def append_client_metrics(output_dir: str | Path, metrics: Mapping[str, Any]) -> Path:
    """Append one explicit long-form client record to ``client_metrics.csv``."""
    if not isinstance(metrics, Mapping):
        raise OutputValidationError("client metrics must be a mapping")
    if set(metrics) != set(_CLIENT_METRIC_FIELDS):
        raise OutputValidationError(
            "client metrics fields must be exactly: " + ", ".join(_CLIENT_METRIC_FIELDS)
        )
    _check_json(metrics, "client_metrics")
    path = Path(output_dir) / "client_metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CLIENT_METRIC_FIELDS, extrasaction="raise")
        if is_new:
            writer.writeheader()
        writer.writerow(dict(metrics))
        handle.flush()
        os.fsync(handle.fileno())
    return path


def write_result(output_dir: str | Path, result: Mapping[str, Any]) -> Path:
    """Atomically write the final result record and return its path."""

    if not isinstance(result, Mapping):
        raise OutputValidationError("result must be a mapping")
    if result.get("status") not in {"success", "failure"}:
        raise OutputValidationError("result.status must be 'success' or 'failure'")
    _check_json(result, "result")
    path = Path(output_dir) / "result.json"
    text = json.dumps(dict(result), indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_text(path, text)
    return path


def write_checkpoint(
    output_dir: str | Path,
    payload: bytes,
    metadata: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Atomically persist selected weights and their JSON protocol metadata."""
    if not isinstance(payload, bytes) or not payload:
        raise OutputValidationError("checkpoint payload must be non-empty bytes")
    if not isinstance(metadata, Mapping):
        raise OutputValidationError("checkpoint metadata must be a mapping")
    _check_json(metadata, "checkpoint_metadata")
    output = Path(output_dir)
    weights_path = output / "checkpoint.pt"
    metadata_path = output / "checkpoint.json"
    _atomic_bytes(weights_path, payload)
    _atomic_text(
        metadata_path,
        json.dumps(dict(metadata), indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return weights_path, metadata_path


def write_failure(
    output_dir: str | Path, error: str, **context: Any
) -> Path:
    """Write a failure record while preserving known run context."""

    if not isinstance(error, str) or not error:
        raise OutputValidationError("error must be a non-empty string")
    record = {"status": "failure", "error": error, **context}
    return write_result(output_dir, record)


class ExperimentOutput:
    """Convenience writer used by the future in-process experiment loop."""

    def __init__(self, output_dir: str | Path, resolved_config: Mapping[str, Any]):
        self.output_dir = Path(output_dir)
        self.config_path = write_config(self.output_dir, resolved_config)

    def append_metrics(self, metrics: Mapping[str, Any]) -> Path:
        return append_metrics(self.output_dir, metrics)

    def append_client_metrics(self, metrics: Mapping[str, Any]) -> Path:
        return append_client_metrics(self.output_dir, metrics)

    def write_checkpoint(
        self, payload: bytes, metadata: Mapping[str, Any]
    ) -> tuple[Path, Path]:
        return write_checkpoint(self.output_dir, payload, metadata)

    def finish(self, result: Mapping[str, Any]) -> Path:
        record = dict(result)
        record.setdefault("status", "success")
        record.setdefault("error", None)
        return write_result(self.output_dir, record)

    def fail(self, error: str, **context: Any) -> Path:
        return write_failure(self.output_dir, error, **context)


__all__ = [
    "ExperimentOutput",
    "OutputValidationError",
    "append_metrics",
    "append_client_metrics",
    "write_config",
    "write_checkpoint",
    "write_failure",
    "write_result",
]
