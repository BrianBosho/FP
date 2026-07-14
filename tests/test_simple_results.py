"""Focused tests for the platform-free A7 output contract."""

import csv
import json
import sys

import pytest

from src.fedgnn.simple_results import (
    ExperimentOutput,
    OutputValidationError,
    append_metrics,
    write_failure,
    write_result,
)


def test_writer_creates_three_readable_files(tmp_path):
    output = ExperimentOutput(tmp_path, {"dataset": "cora", "rounds": 2})
    output.append_metrics({"round": 1, "loss": 0.8})
    output.append_metrics({"round": 2, "loss": 0.6})
    output.finish({"status": "success", "accuracy": 0.75})

    assert (tmp_path / "config.yaml").read_text().find("dataset: cora") >= 0
    assert json.loads((tmp_path / "result.json").read_text())["accuracy"] == 0.75
    with (tmp_path / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"loss": "0.8", "round": "1"},
        {"loss": "0.6", "round": "2"},
    ]


def test_metrics_schema_is_fixed_after_first_row(tmp_path):
    append_metrics(tmp_path, {"round": 1, "loss": 0.5})
    with pytest.raises(OutputValidationError, match="schema changed"):
        append_metrics(tmp_path, {"round": 2, "accuracy": 0.7})
    assert (tmp_path / "metrics.csv").read_text().count("\n") == 2


def test_result_replace_is_atomic_and_cleans_temporary_file(tmp_path, monkeypatch):
    write_result(tmp_path, {"status": "success", "value": 1})

    def fail_replace(source, destination):
        raise OSError("rename failed")

    monkeypatch.setattr("src.fedgnn.simple_results.os.replace", fail_replace)
    with pytest.raises(OSError, match="rename failed"):
        write_result(tmp_path, {"status": "success", "value": 2})

    # The old complete record remains visible and no temporary partial record
    # is left behind.
    assert json.loads((tmp_path / "result.json").read_text())["value"] == 1
    assert list(tmp_path.glob(".result.json.*.tmp")) == []


def test_failure_preserves_context_and_is_terminal(tmp_path):
    write_failure(tmp_path, "partition failed", dataset="cora", method="adjacency")
    record = json.loads((tmp_path / "result.json").read_text())
    assert record == {
        "dataset": "cora",
        "error": "partition failed",
        "method": "adjacency",
        "status": "failure",
    }


def test_rejects_non_finite_and_non_json_values(tmp_path):
    with pytest.raises(OutputValidationError, match="non-finite"):
        write_result(tmp_path, {"status": "success", "value": float("nan")})
    with pytest.raises(OutputValidationError, match="unsupported value"):
        write_result(tmp_path, {"status": "success", "value": object()})


def test_module_does_not_import_platform_or_pandas(monkeypatch):
    # The assertion is about imports performed by this module itself.  Some
    # test sessions may already have imported these packages elsewhere.
    import src.fedgnn.simple_results as module

    assert module.__name__ == "src.fedgnn.simple_results"
    assert "pandas" not in module.__dict__
    assert "ray" not in module.__dict__
    assert "wandb" not in module.__dict__
