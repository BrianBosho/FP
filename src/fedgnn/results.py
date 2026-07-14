"""Simple, atomic result writing for federated learning experiment runs.

Given an output directory, one run writes exactly:
  output/
    config.yaml      # the fully-resolved config
    result.json      # the final result, written atomically
    metrics.csv      # per-round metrics, streamed as training proceeds
    run.log          # optional
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


# Required keys in the result dict
REQUIRED_RESULT_KEYS = {
    "status",
    "error",
    "dataset",
    "method",
    "model",
    "partition_settings",
    "seed_bundle",
    "git_commit",
    "git_dirty",
    "environment",
    "device",
    "primary_test_metric",
    "global_micro_accuracy",
    "client_macro_accuracy",
    "lower_tail_accuracy",
    "per_client_metrics",
    "best_round",
    "rounds_executed",
    "partition_statistics",
    "split_hash",
    "partition_hash",
    "graph_hash",
    "model_init_hash",
    "timing",
    "peak_memory",
    "model_parameter_count",
}


class ResultValidationError(ValueError):
    """Raised when result dict fails validation."""

    pass


def _reject_non_finite(obj: Any, path: str) -> None:
    """Reject NaN and Infinity, naming the field that carried them.

    ``json.dumps(allow_nan=False)`` also catches these, but its message does not
    say which key was bad, which is the only thing worth knowing when a real run
    fails at the end of training.
    """
    if isinstance(obj, float):
        if obj != obj:
            raise ResultValidationError(f"NaN value not allowed in result JSON at {path}")
        if obj in (float("inf"), float("-inf")):
            raise ResultValidationError(
                f"Infinity value not allowed in result JSON at {path}"
            )
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _reject_non_finite(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _reject_non_finite(value, f"{path}[{index}]")


def _is_json_serializable(obj: Any) -> bool:
    """Check if an object is JSON-serializable without NaN or Infinity."""
    try:
        json.dumps(obj, default=_json_default, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def _json_default(obj: Any) -> Any:
    """Custom JSON encoder that validates and rejects non-serializable types.

    Raises TypeError or ValueError for:
      - NaN, Infinity
      - numpy.ndarray, numpy.floating, numpy.integer
      - torch.Tensor
      - other non-JSON types
    """
    # Check for NaN and Infinity
    if isinstance(obj, float):
        if obj != obj:  # NaN
            raise ValueError(f"NaN value not allowed in result JSON")
        if obj == float("inf") or obj == float("-inf"):
            raise ValueError(f"Infinity value not allowed in result JSON")

    # Check for numpy types
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            raise TypeError(
                f"numpy.ndarray not allowed; convert to list: {type(obj)}"
            )
        if isinstance(obj, (np.floating, np.integer)):
            raise TypeError(
                f"numpy scalar type {type(obj).__name__} not allowed; convert to Python native type"
            )
    except ImportError:
        pass

    # Check for torch types
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            raise TypeError(
                f"torch.Tensor not allowed in result JSON; convert to list or numpy array first"
            )
    except ImportError:
        pass

    # Default error for other non-serializable types
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_config(output_dir: str | Path, resolved_config: dict) -> None:
    """Write the fully-resolved config to config.yaml before training starts.

    Args:
        output_dir: Directory where config.yaml will be written
        resolved_config: The fully resolved configuration dict
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(resolved_config, f, default_flow_style=False, sort_keys=False)


def append_round_metrics(output_dir: str | Path, round_metrics: dict) -> None:
    """Append a round's metrics to metrics.csv, streaming as training proceeds.

    Args:
        output_dir: Directory where metrics.csv will be written/appended
        round_metrics: Dict of metrics for this round (must be JSON-serializable)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.csv"

    try:
        _reject_non_finite(round_metrics, "round_metrics")
        json.dumps(round_metrics, default=_json_default, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ResultValidationError(f"Round metrics contain invalid values: {e}") from e

    # Write or append to CSV
    file_exists = metrics_path.exists()

    with open(metrics_path, "a", newline="") as f:
        if not file_exists:
            # First write: include header
            fieldnames = sorted(round_metrics.keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(round_metrics)
        else:
            # Append: no header, infer fieldnames from file
            df = pd.read_csv(metrics_path)
            fieldnames = list(df.columns)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(round_metrics)


def write_result(output_dir: str | Path, result: dict) -> None:
    """Write the final result atomically to result.json.

    Atomicity: write to temp file, fsync, then os.replace() to ensure
    no partial or corrupt JSON on disk even if the process crashes.

    Args:
        output_dir: Directory where result.json will be written
        result: Result dict with required keys (see REQUIRED_RESULT_KEYS)

    Raises:
        ResultValidationError: If required keys are missing or values are invalid
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate required keys
    missing = REQUIRED_RESULT_KEYS - set(result.keys())
    if missing:
        raise ResultValidationError(
            f"Result dict missing required keys: {sorted(missing)}"
        )

    _reject_non_finite(result, "result")

    # allow_nan=False is a backstop: `default` is only consulted for types json
    # cannot serialize, and NaN/Infinity are not among them.
    try:
        result_json_str = json.dumps(
            result, default=_json_default, indent=2, allow_nan=False
        )
    except (TypeError, ValueError) as e:
        raise ResultValidationError(f"Result contains invalid values: {e}")

    # Atomic write: temp file + fsync + replace
    result_path = output_dir / "result.json"
    fd, temp_path = tempfile.mkstemp(
        suffix=".json", prefix="result_", dir=output_dir, text=True
    )

    try:
        with os.fdopen(fd, "w") as f:
            f.write(result_json_str)
            f.flush()
            os.fsync(f.fileno())
        # Atomic replace
        os.replace(temp_path, result_path)
    except Exception:
        # Clean up temp file on error
        try:
            os.remove(temp_path)
        except Exception:
            pass
        raise


def write_failure(output_dir: str | Path, error: str) -> None:
    """Write a failure result.json that cannot be mistaken for success.

    Sets status="failure" and stores the error message.

    Args:
        output_dir: Directory where result.json will be written
        error: Error message describing the failure
    """
    failure_result = {
        "status": "failure",
        "error": error,
        "dataset": None,
        "method": None,
        "model": None,
        "partition_settings": {},
        "seed_bundle": {},
        "git_commit": None,
        "git_dirty": None,
        "environment": {},
        "device": {},
        "primary_test_metric": None,
        "global_micro_accuracy": None,
        "client_macro_accuracy": None,
        "lower_tail_accuracy": None,
        "per_client_metrics": {},
        "best_round": None,
        "rounds_executed": 0,
        "partition_statistics": {},
        "split_hash": None,
        "partition_hash": None,
        "graph_hash": None,
        "model_init_hash": None,
        "timing": {},
        "peak_memory": None,
        "model_parameter_count": None,
    }
    write_result(output_dir, failure_result)
