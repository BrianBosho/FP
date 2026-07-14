"""Small, dependency-light metadata helpers for local experiment outputs.

The helpers here intentionally use only the standard library and duck typing.
They do not import the experiment platform, Ray, W&B, pandas, or PyTorch.  A
caller may pass a PyTorch model/Data object, but only the tiny interfaces used
below are inspected.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_state(repo: str | Path | None = None) -> dict[str, Any]:
    """Return the current commit and whether the repository has changes."""

    cwd = Path(repo) if repo is not None else _repo_root()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status)}


def _parameter_summary(model: Any) -> dict[str, int] | None:
    if model is None or not callable(getattr(model, "parameters", None)):
        return None
    try:
        parameters = list(model.parameters())
        return {
            "count": int(sum(int(parameter.numel()) for parameter in parameters)),
            "bytes": int(sum(int(parameter.numel()) * int(parameter.element_size()) for parameter in parameters)),
        }
    except (AttributeError, TypeError, ValueError):
        return None


def _length(value: Any) -> int | None:
    try:
        return int(len(value))
    except (TypeError, ValueError):
        return None


def _data_summary(full_data: Any = None, client_data: Sequence[Any] | None = None) -> dict[str, Any]:
    clients = list(client_data or [])
    summary: dict[str, Any] = {"client_count": len(clients)}
    if full_data is not None:
        for field in ("num_nodes",):
            value = getattr(full_data, field, None)
            if value is not None:
                summary[field] = int(value)
        edge_index = getattr(full_data, "edge_index", None)
        if edge_index is not None and getattr(edge_index, "shape", None) is not None:
            summary["num_edges"] = int(edge_index.shape[1])

    node_counts: list[int] = []
    edge_counts: list[int] = []
    train_counts: list[int] = []
    owned_counts: list[int] = []
    for client in clients:
        num_nodes = getattr(client, "num_nodes", None)
        if num_nodes is not None:
            node_counts.append(int(num_nodes))
        edge_index = getattr(client, "edge_index", None)
        if edge_index is not None and getattr(edge_index, "shape", None) is not None:
            edge_counts.append(int(edge_index.shape[1]))
        mask = getattr(client, "train_mask", None)
        try:
            train_counts.append(int(mask.sum())) if mask is not None else train_counts.append(0)
        except (AttributeError, TypeError, ValueError):
            train_counts.append(0)
        mapping = getattr(client, "mapping", None)
        mapped = _length(mapping)
        if mapped is not None:
            owned_counts.append(mapped)
    if node_counts:
        summary["client_node_counts"] = node_counts
    if edge_counts:
        summary["client_edge_counts"] = edge_counts
    summary["client_train_counts"] = train_counts
    if owned_counts:
        summary["partition_owned_counts"] = owned_counts
    return summary


def collect_reproducibility_metadata(
    *,
    config: Mapping[str, Any] | None = None,
    device: Any = None,
    model: Any = None,
    full_data: Any = None,
    client_data: Sequence[Any] | None = None,
    total_seconds: float | None = None,
    training_seconds: float | None = None,
    evaluation_seconds: float | None = None,
    repo: str | Path | None = None,
) -> dict[str, Any]:
    """Collect JSON-safe metadata for a successful local experiment."""

    resolved_device = device
    if resolved_device is None and model is not None:
        try:
            resolved_device = next(model.parameters()).device
        except (AttributeError, StopIteration):
            resolved_device = None
    metadata: dict[str, Any] = {
        "git": git_state(repo),
        "device": None if resolved_device is None else str(resolved_device),
        "timing_seconds": {
            "total": None if total_seconds is None else float(total_seconds),
            "training": None if training_seconds is None else float(training_seconds),
            "evaluation": None if evaluation_seconds is None else float(evaluation_seconds),
        },
        "data": _data_summary(full_data, client_data),
    }
    parameters = _parameter_summary(model)
    if parameters is not None:
        metadata["model"] = {"parameter_count": parameters["count"], "parameter_bytes": parameters["bytes"]}
    if config is not None:
        metadata["config_seed_fields"] = {
            key: int(value) for key, value in config.items()
            if key.endswith("_seed") and isinstance(value, int) and not isinstance(value, bool)
        }
    return metadata


def monotonic_seconds() -> float:
    """Expose a monotonic clock for callers measuring phase durations."""

    return time.perf_counter()


__all__ = ["collect_reproducibility_metadata", "git_state", "monotonic_seconds"]
