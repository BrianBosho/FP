import csv
import json
from pathlib import Path

import pytest

import src.fedgnn.experiments.run_store as run_store_module
from src.fedgnn.experiments.run_store import (
    INDEX_FIELDS,
    InvalidRunError,
    RunExistsError,
    RunLockedError,
    RunStore,
)


def _begin(store: RunStore, run_id: str = "smoke-aaaaaaaaaaaaaaaa"):
    return store.begin_attempt(
        "smoke",
        run_id,
        requested={"dataset": "Cora"},
        resolved={"dataset": "Cora", "lr": 0.1},
        environment={"python": "3.11", "environment_hash": "env-a"},
    )


def _manifest(run_id: str = "smoke-aaaaaaaaaaaaaaaa", metric: float = 0.75):
    return {
        "condition_id": "smoke-condition-a",
        "role": "smoke",
        "config_hash": "config-a",
        "environment_hash": "env-a",
        "git_commit": "a" * 40,
        "duration_seconds": 1.25,
        "index": {
            "dataset": "Cora",
            "effective_method": "zero_hop_owned_only",
            "primary_metric_name": "test_accuracy",
            "primary_metric_value": metric,
        },
        "validation": {"passed": True, "checks": ["summary_schema"]},
    }


def test_run_store_uses_fedprop_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FEDPROP_HOME", str(tmp_path / "fedprop-home"))
    store = RunStore()
    assert store.home == (tmp_path / "fedprop-home").resolve()
    assert store.runs_root.is_dir()
    assert store.attempts_root.is_dir()
    assert store.index_root.is_dir()


def test_success_is_prepared_in_unique_staging_and_promoted(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    original_attempt_path = attempt.path
    assert original_attempt_path.parent == (
        tmp_path / "attempts" / "smoke" / "smoke-aaaaaaaaaaaaaaaa"
    )
    assert original_attempt_path.name.endswith(".running")
    assert (original_attempt_path / "requested.yaml").is_file()
    assert (original_attempt_path / "resolved.yaml").is_file()
    assert json.loads((original_attempt_path / "status.json").read_text())["state"] == "running"

    attempt.write_json("metrics.jsonl", {"round": 1, "accuracy": 0.7})
    final_path = store.succeed(
        attempt,
        {"primary_metric": {"name": "test_accuracy", "value": 0.75}},
        manifest=_manifest(),
    )

    assert final_path == tmp_path / "runs" / "smoke" / "smoke-aaaaaaaaaaaaaaaa"
    assert not original_attempt_path.exists()
    assert attempt.path == final_path
    assert attempt.state == "succeeded"
    assert store.find_run("smoke", "smoke-aaaaaaaaaaaaaaaa") == final_path
    manifest = json.loads((final_path / "manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    assert "manifest.json" not in manifest["files"]
    assert {"requested.yaml", "resolved.yaml", "environment.json", "status.json", "summary.json"}.issubset(
        manifest["files"]
    )
    assert store.verify_run("smoke", "smoke-aaaaaaaaaaaaaaaa").valid


def test_manifest_is_the_last_structured_staging_write(monkeypatch, tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    writes = []
    original = run_store_module._atomic_write_json

    def recording_write(path, value):
        writes.append(path.name)
        return original(path, value)

    monkeypatch.setattr(run_store_module, "_atomic_write_json", recording_write)
    store.succeed(attempt, {"value": 1}, manifest=_manifest())
    assert writes[-1] == "manifest.json"


def test_failure_never_appears_as_a_canonical_run(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    failed_path = store.fail(attempt, RuntimeError("boom"))
    status = json.loads((failed_path / "status.json").read_text())
    assert failed_path.name.endswith(".failed")
    assert status["state"] == "failed"
    assert status["failure"] == {"kind": "RuntimeError", "message": "boom"}
    assert store.find_run("smoke", "smoke-aaaaaaaaaaaaaaaa") is None
    assert not (tmp_path / "runs" / "smoke" / "smoke-aaaaaaaaaaaaaaaa").exists()


def test_existing_success_is_immutable_and_resumable(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    final_path = store.succeed(attempt, {"value": 1}, manifest=_manifest())
    before = (final_path / "manifest.json").read_bytes()

    with pytest.raises(RunExistsError):
        _begin(store)
    assert store.find_run("smoke", "smoke-aaaaaaaaaaaaaaaa", verify=True) == final_path
    assert (final_path / "manifest.json").read_bytes() == before


def test_second_concurrent_attempt_is_locked(tmp_path):
    store = RunStore(tmp_path)
    first = _begin(store)
    try:
        with pytest.raises(RunLockedError):
            _begin(store)
    finally:
        store.fail(first, "cancelled by test", state="cancelled", exit_code=None)


def test_checksum_verification_detects_mutation_and_unmanifested_files(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    final_path = store.succeed(attempt, {"value": 1}, manifest=_manifest())

    (final_path / "summary.json").write_text('{"value": 2}\n')
    verification = store.verify_run("smoke", "smoke-aaaaaaaaaaaaaaaa")
    assert not verification
    assert any("checksum mismatch: summary.json" in error for error in verification.errors)
    assert store.find_run("smoke", "smoke-aaaaaaaaaaaaaaaa", verify=True) is None

    (final_path / "extra.txt").write_text("not in the manifest")
    verification = store.verify_run("smoke", "smoke-aaaaaaaaaaaaaaaa")
    assert any("unmanifested file: extra.txt" in error for error in verification.errors)


def test_success_rejects_reserved_or_failed_validation_manifest(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    with pytest.raises(InvalidRunError, match="reserved"):
        store.succeed(attempt, {"value": 1}, manifest={"run_id": "override"})
    store.fail(attempt, "invalid manifest", state="invalid")

    second = _begin(store, "smoke-bbbbbbbbbbbbbbbb")
    with pytest.raises(InvalidRunError, match="validation"):
        store.succeed(
            second,
            {"value": 1},
            manifest={"validation": {"passed": False}},
        )
    store.fail(second, "failed validation", state="invalid")


def test_rebuild_index_is_deterministic_sorted_and_flat(tmp_path):
    store = RunStore(tmp_path)
    second = _begin(store, "smoke-bbbbbbbbbbbbbbbb")
    store.succeed(second, {"value": 0.5}, manifest=_manifest(metric=0.5))
    first = _begin(store, "smoke-aaaaaaaaaaaaaaaa")
    store.succeed(first, {"value": 0.8}, manifest=_manifest(metric=0.8))

    index_path = store.rebuild_index()
    first_bytes = index_path.read_bytes()
    assert store.rebuild_index().read_bytes() == first_bytes
    with index_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert tuple(reader.fieldnames) == INDEX_FIELDS
    assert [row["run_id"] for row in rows] == [
        "smoke-aaaaaaaaaaaaaaaa",
        "smoke-bbbbbbbbbbbbbbbb",
    ]
    assert rows[0]["dataset"] == "Cora"
    assert rows[0]["effective_method"] == "zero_hop_owned_only"
    assert rows[0]["primary_metric_value"] == "0.8"
    assert rows[0]["run_path"] == "runs/smoke/smoke-aaaaaaaaaaaaaaaa"
    assert len(rows[0]["manifest_sha256"]) == 64


def test_rebuild_index_includes_corrupt_canonical_directory_as_invalid(tmp_path):
    store = RunStore(tmp_path)
    corrupt = tmp_path / "runs" / "smoke" / "smoke-corrupt"
    corrupt.mkdir(parents=True)
    (corrupt / "manifest.json").write_text("not-json")

    with store.rebuild_index().open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            **{field: "" for field in INDEX_FIELDS},
            "schema_version": "1",
            "study_id": "smoke",
            "run_id": "smoke-corrupt",
            "status": "invalid_manifest",
            "run_path": "runs/smoke/smoke-corrupt",
            "validation_passed": "false",
        }
    ]


def test_attempt_writes_reject_path_traversal(tmp_path):
    store = RunStore(tmp_path)
    attempt = _begin(store)
    try:
        with pytest.raises(ValueError, match="relative path"):
            attempt.write_json("../outside.json", {})
    finally:
        store.fail(attempt, "cancelled", state="cancelled", exit_code=None)
