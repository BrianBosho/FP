"""Contract tests for src.fedgnn.results module.

Verifies:
  - JSON validity and standards compliance (no NaN, Infinity, numpy/torch types)
  - Atomic writes for result.json
  - Failure handling
  - metrics.csv accumulation
  - No heavy dependencies (ray, wandb, torch)
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

import src.fedgnn.results as results_module
from src.fedgnn.results import (
    ResultValidationError,
    append_round_metrics,
    write_config,
    write_failure,
    write_result,
)


def _minimal_valid_result() -> dict:
    """Return a minimal valid result dict with all required keys."""
    return {
        "status": "success",
        "error": None,
        "dataset": "Cora",
        "method": "zero_hop_owned_only",
        "model": "GCN",
        "partition_settings": {"num_clients": 2, "beta": 1.0},
        "seed_bundle": {
            "study": 42,
            "data_split": 42,
            "partition": 42,
            "model_init": 42,
            "client_training": 42,
        },
        "git_commit": "abc123def456",
        "git_dirty": False,
        "environment": {"python": "3.10", "platform": "linux"},
        "device": {"type": "cpu"},
        "primary_test_metric": 0.85,
        "global_micro_accuracy": 0.85,
        "client_macro_accuracy": 0.82,
        "lower_tail_accuracy": 0.75,
        "per_client_metrics": {"client_0": {"accuracy": 0.90}, "client_1": {"accuracy": 0.80}},
        "best_round": 10,
        "rounds_executed": 10,
        "partition_statistics": {"avg_nodes_per_client": 100},
        "split_hash": "split_hash_value",
        "partition_hash": "partition_hash_value",
        "graph_hash": "graph_hash_value",
        "model_init_hash": "model_init_hash_value",
        "timing": {"total_seconds": 120.5},
        "peak_memory": 2048,
        "model_parameter_count": 50000,
    }


class TestWriteResultValidation:
    """Test result.json validation and writing."""

    def test_write_result_produces_valid_json(self, tmp_path):
        """write_result produces valid, loadable, standards-compliant JSON."""
        result = _minimal_valid_result()
        write_result(tmp_path, result)

        result_path = tmp_path / "result.json"
        assert result_path.exists()

        # Load and verify it's valid JSON
        with open(result_path) as f:
            loaded = json.load(f)

        assert loaded["status"] == "success"
        assert loaded["dataset"] == "Cora"

    def test_write_result_validates_required_keys(self, tmp_path):
        """Missing required keys raise a clear error."""
        result = _minimal_valid_result()
        del result["dataset"]

        with pytest.raises(ResultValidationError, match="missing required keys"):
            write_result(tmp_path, result)

        # Verify no result.json was written
        assert not (tmp_path / "result.json").exists()

    def test_write_result_rejects_nan(self, tmp_path):
        """NaN values are rejected with a clear error."""
        result = _minimal_valid_result()
        result["primary_test_metric"] = float("nan")

        with pytest.raises(ResultValidationError, match="NaN.*not allowed"):
            write_result(tmp_path, result)

        assert not (tmp_path / "result.json").exists()

    def test_write_result_rejects_infinity(self, tmp_path):
        """Infinity values are rejected with a clear error."""
        result = _minimal_valid_result()
        result["timing"]["total_seconds"] = float("inf")

        with pytest.raises(ResultValidationError, match="Infinity.*not allowed"):
            write_result(tmp_path, result)

        assert not (tmp_path / "result.json").exists()

    def test_write_result_rejects_negative_infinity(self, tmp_path):
        """Negative infinity is rejected with a clear error."""
        result = _minimal_valid_result()
        result["primary_test_metric"] = float("-inf")

        with pytest.raises(ResultValidationError, match="Infinity.*not allowed"):
            write_result(tmp_path, result)

        assert not (tmp_path / "result.json").exists()

    def test_write_result_rejects_numpy_ndarray(self, tmp_path):
        """numpy.ndarray values are rejected with explicit error."""
        try:
            import numpy as np

            result = _minimal_valid_result()
            result["per_client_metrics"] = np.array([1, 2, 3])

            with pytest.raises(ResultValidationError, match="ndarray.*not allowed"):
                write_result(tmp_path, result)

            assert not (tmp_path / "result.json").exists()
        except ImportError:
            pytest.skip("numpy not available")

    def test_write_result_rejects_numpy_float(self, tmp_path):
        """numpy.floating values are rejected with explicit error."""
        try:
            import numpy as np

            result = _minimal_valid_result()
            result["primary_test_metric"] = np.float32(0.85)

            with pytest.raises(
                ResultValidationError,
                match="numpy scalar type.*not allowed.*convert to Python native",
            ):
                write_result(tmp_path, result)

            assert not (tmp_path / "result.json").exists()
        except ImportError:
            pytest.skip("numpy not available")

    def test_write_result_rejects_numpy_int(self, tmp_path):
        """numpy.integer values are rejected with explicit error."""
        try:
            import numpy as np

            result = _minimal_valid_result()
            result["best_round"] = np.int64(10)

            with pytest.raises(
                ResultValidationError,
                match="numpy scalar type.*not allowed.*convert to Python native",
            ):
                write_result(tmp_path, result)

            assert not (tmp_path / "result.json").exists()
        except ImportError:
            pytest.skip("numpy not available")

    def test_write_result_rejects_torch_tensor(self, tmp_path):
        """torch.Tensor values are rejected with explicit error."""
        try:
            import torch

            result = _minimal_valid_result()
            result["per_client_metrics"] = torch.tensor([0.1, 0.2])

            with pytest.raises(
                ResultValidationError, match="torch.Tensor.*not allowed"
            ):
                write_result(tmp_path, result)

            assert not (tmp_path / "result.json").exists()
        except ImportError:
            pytest.skip("torch not available")


class TestAtomicWrites:
    """Test atomic write behavior for result.json."""

    def test_atomic_write_on_crash_leaves_no_success(self, tmp_path, monkeypatch):
        """Simulated crash mid-write leaves NO successful-looking result.json."""
        result = _minimal_valid_result()

        # Monkey-patch os.replace to fail after partial write
        original_replace = os.replace
        replace_called = {"count": 0}

        def failing_replace(src, dst):
            replace_called["count"] += 1
            raise OSError("Simulated crash during atomic rename")

        monkeypatch.setattr("os.replace", failing_replace)

        # Attempt write; should raise
        with pytest.raises(OSError, match="Simulated crash"):
            write_result(tmp_path, result)

        # Verify no result.json exists
        assert not (tmp_path / "result.json").exists()

        # Verify temp files were cleaned up
        temp_files = list(tmp_path.glob("result_*.json"))
        assert len(temp_files) == 0, f"Temp files not cleaned up: {temp_files}"


class TestWriteFailure:
    """Test write_failure behavior."""

    def test_write_failure_produces_failure_status(self, tmp_path):
        """write_failure produces status='failure' and cannot be mistaken for success."""
        write_failure(tmp_path, "Test error message")

        result_path = tmp_path / "result.json"
        assert result_path.exists()

        with open(result_path) as f:
            loaded = json.load(f)

        assert loaded["status"] == "failure"
        assert loaded["error"] == "Test error message"
        assert loaded["dataset"] is None
        assert loaded["primary_test_metric"] is None
        assert loaded["rounds_executed"] == 0

    def test_write_failure_overwrites_previous_result(self, tmp_path):
        """write_failure atomically overwrites any previous result.json."""
        # Write a success result first
        success_result = _minimal_valid_result()
        write_result(tmp_path, success_result)

        # Now write a failure
        write_failure(tmp_path, "Something went wrong")

        # Load and verify it's a failure
        with open(tmp_path / "result.json") as f:
            loaded = json.load(f)

        assert loaded["status"] == "failure"
        assert loaded["error"] == "Something went wrong"


class TestMetricsCSV:
    """Test metrics.csv accumulation."""

    def test_metrics_csv_accumulates_rows(self, tmp_path):
        """metrics.csv accumulates rows across repeated append_round_metrics calls."""
        round1 = {"round": 1, "loss": 0.5, "accuracy": 0.7}
        round2 = {"round": 2, "loss": 0.4, "accuracy": 0.75}
        round3 = {"round": 3, "loss": 0.3, "accuracy": 0.8}

        append_round_metrics(tmp_path, round1)
        append_round_metrics(tmp_path, round2)
        append_round_metrics(tmp_path, round3)

        # Load with pandas
        metrics_path = tmp_path / "metrics.csv"
        assert metrics_path.exists()

        df = pd.read_csv(metrics_path)
        assert len(df) == 3
        assert list(df["round"]) == [1, 2, 3]
        assert list(df["loss"]) == [0.5, 0.4, 0.3]
        assert list(df["accuracy"]) == [0.7, 0.75, 0.8]

    def test_metrics_csv_readable_by_pandas(self, tmp_path):
        """metrics.csv is readable by pandas."""
        append_round_metrics(tmp_path, {"round": 1, "metric": 0.5})
        append_round_metrics(tmp_path, {"round": 2, "metric": 0.6})

        metrics_path = tmp_path / "metrics.csv"
        df = pd.read_csv(metrics_path)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_metrics_csv_rejects_invalid_values(self, tmp_path):
        """Round metrics with NaN/Infinity/numpy/torch are rejected."""
        with pytest.raises(ResultValidationError, match="invalid values"):
            append_round_metrics(tmp_path, {"round": 1, "value": float("nan")})

        # Verify no CSV was written
        assert not (tmp_path / "metrics.csv").exists()


class TestWriteConfig:
    """Test config.yaml writing."""

    def test_write_config_creates_yaml(self, tmp_path):
        """write_config creates a valid YAML file."""
        config = {
            "dataset": "Cora",
            "method": "fedprop",
            "num_clients": 2,
            "seed": 42,
            "nested": {"key": "value"},
        }
        write_config(tmp_path, config)

        config_path = tmp_path / "config.yaml"
        assert config_path.exists()

        # Verify it's valid YAML
        import yaml

        with open(config_path) as f:
            loaded = yaml.safe_load(f)

        assert loaded["dataset"] == "Cora"
        assert loaded["nested"]["key"] == "value"


class TestModuleDependencies:
    """Test that the module has no heavy dependencies."""

    def test_import_does_not_load_ray(self):
        """Importing src.fedgnn.results does NOT import ray."""
        # Remove modules from sys.modules if they were previously loaded
        modules_before = set(sys.modules.keys())

        # Fresh import (or reload)
        import importlib

        importlib.reload(results_module)

        modules_after = set(sys.modules.keys())
        new_modules = modules_after - modules_before

        assert not any(
            "ray" in mod.lower() for mod in new_modules
        ), f"Unexpected ray imports: {[m for m in new_modules if 'ray' in m.lower()]}"

    def test_import_does_not_load_wandb(self):
        """Importing src.fedgnn.results does NOT import wandb."""
        modules_before = set(sys.modules.keys())

        import importlib

        importlib.reload(results_module)

        modules_after = set(sys.modules.keys())
        new_modules = modules_after - modules_before

        assert not any(
            "wandb" in mod.lower() for mod in new_modules
        ), f"Unexpected wandb imports: {[m for m in new_modules if 'wandb' in m.lower()]}"

    def test_import_does_not_load_torch(self):
        """Importing src.fedgnn.results does NOT import torch.

        Note: torch may be imported by other modules, but we verify that
        results.py itself does not eagerly import it.
        """
        # Remove torch from sys.modules to test lazy loading
        torch_modules = [mod for mod in sys.modules if "torch" in mod]
        removed = {}
        for mod in torch_modules:
            removed[mod] = sys.modules.pop(mod)

        try:
            import importlib

            # Get fresh import
            if "src.fedgnn.results" in sys.modules:
                del sys.modules["src.fedgnn.results"]

            importlib.import_module("src.fedgnn.results")

            # Verify torch was NOT loaded
            torch_after = [mod for mod in sys.modules if "torch" in mod]
            assert len(torch_after) == 0, f"Unexpected torch imports: {torch_after}"
        finally:
            # Restore torch modules
            sys.modules.update(removed)


class TestOutputStructure:
    """Test that output directories follow the expected structure."""

    def test_output_structure_with_all_components(self, tmp_path):
        """Verify all expected files are created in output directory."""
        config = {"dataset": "Cora"}
        result = _minimal_valid_result()

        write_config(tmp_path, config)
        write_result(tmp_path, result)
        append_round_metrics(tmp_path, {"round": 1, "accuracy": 0.5})

        # Verify all files exist
        assert (tmp_path / "config.yaml").exists()
        assert (tmp_path / "result.json").exists()
        assert (tmp_path / "metrics.csv").exists()

        # run.log is optional, no test needed
