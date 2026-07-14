"""Atomic adapter from canonical study conditions to the existing FL core."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, TextIO

from src.fedgnn.experiments.identity import (
    canonical_hash,
    make_condition_id,
    make_run_id,
)
from src.fedgnn.experiments.materialization import (
    MaterializedInputs,
    materialize_condition,
)
from src.fedgnn.experiments.run_store import RunExistsError, RunStore
from src.fedgnn.experiments.study import AtomicCondition
from src.fedgnn.utils.provenance import build_provenance


PAPER_ROLES = {"confirmatory", "reproduction", "benchmark"}
_REQUIRED_PAPER_HASHES = (
    "dataset_fingerprint",
    "split_hash",
    "partition_hash",
    "graph_hash",
    "model_init_hash",
    "effective_method_hash",
)


@dataclass(frozen=True)
class ConditionIdentity:
    condition_id: str
    run_id: str
    config_hash: str
    environment_hash: str
    environment: dict[str, Any]
    execution_identity: dict[str, Any]


class _Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def fileno(self) -> int:
        return self.streams[0].fileno()

    def isatty(self) -> bool:
        return bool(getattr(self.streams[0], "isatty", lambda: False)())


class MetricsJournal:
    """One stable JSONL stream accepted by ``main_experiment`` durability hooks."""

    def __init__(self, path: Path, run_id: str, attempt_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.attempt_id = attempt_id
        self.sequence = 0
        self._handle = open(path, "a", encoding="utf-8", buffering=1)

    def _append(self, kind: str, record: dict[str, Any]) -> None:
        self.sequence += 1
        payload = {
            "schema_version": 1,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "sequence": self.sequence,
            "timestamp_unix": time.time(),
            "kind": kind,
            "metrics": record,
        }
        self._handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def event(self, record: dict[str, Any]) -> None:
        self._append("event", record)

    def round(self, record: dict[str, Any]) -> None:
        self._append("round", record)

    def repetition(self, record: dict[str, Any]) -> None:
        self._append("repetition", record)

    def telemetry(self, record: dict[str, Any]) -> None:
        self._append("telemetry", record)

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()


def _dirty_patch_hash() -> str | None:
    """Hash tracked diffs and non-ignored untracked files for dirty runs."""

    try:
        from src.fedgnn.utils.project_paths import find_repo_root

        repo = find_repo_root()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, stderr=subprocess.DEVNULL
        )
        if not status.strip():
            return None
        digest = hashlib.sha256()
        digest.update(
            subprocess.check_output(
                ["git", "diff", "--binary", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL
            )
        )
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
        ).split(b"\0")
        for raw_path in sorted(path for path in untracked if path):
            path = repo / os.fsdecode(raw_path)
            if not path.is_file() or path.is_symlink():
                continue
            digest.update(b"\0path\0" + raw_path + b"\0")
            with open(path, "rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return "unavailable"


def describe_condition(
    condition: AtomicCondition,
    materialized_inputs: MaterializedInputs | None = None,
) -> ConditionIdentity:
    """Compute stable pre-execution identities for one atomic condition."""

    dirty_patch_hash = _dirty_patch_hash()
    environment = build_provenance(extra={"dirty_patch_hash": dirty_patch_hash})
    stable_environment = {
        "git_commit": environment.get("git_commit"),
        "git_branch": environment.get("git_branch"),
        "git_dirty": environment.get("git_dirty"),
        "dirty_patch_hash": dirty_patch_hash,
        "python": environment.get("python"),
        "platform": environment.get("platform"),
        "torch_version": environment.get("torch_version"),
        "cuda_version": environment.get("cuda_version"),
        "cuda_device": environment.get("cuda_device"),
    }
    config_hash = canonical_hash(condition.resolved)
    environment_hash = canonical_hash(stable_environment)
    condition_id = make_condition_id(condition.study_id, condition.resolved)
    execution_identity: dict[str, Any] = {
        "code": {
            "git_commit": stable_environment["git_commit"],
            "git_dirty": stable_environment["git_dirty"],
            "dirty_patch_hash": stable_environment["dirty_patch_hash"],
        },
        "environment_hash": environment_hash,
        "requested_method": condition.requested["method"],
        "identity_materialization": (
            "scientific_inputs_v1" if materialized_inputs is not None else "provisional_v1"
        ),
    }
    if materialized_inputs is not None:
        execution_identity["scientific_hashes"] = dict(
            materialized_inputs.scientific_hashes
        )
    run_id = make_run_id(condition.study_id, condition_id, execution_identity)
    return ConditionIdentity(
        condition_id=condition_id,
        run_id=run_id,
        config_hash=config_hash,
        environment_hash=environment_hash,
        environment=environment,
        execution_identity=execution_identity,
    )


def _result_hashes(result: dict[str, Any]) -> dict[str, Any]:
    hashes = result.get("scientific_hashes") or {}
    return dict(hashes) if isinstance(hashes, dict) else {}


def _validate_result(
    condition: AtomicCondition,
    result: dict[str, Any],
    expected_hashes: dict[str, str],
) -> dict[str, Any]:
    summary = result.get("summary")
    if not isinstance(summary, dict):
        raise RuntimeError("training returned no summary object")
    if summary.get("status") != "success":
        raise RuntimeError(f"training did not fully succeed: {summary.get('status')!r}")
    if not summary.get("successful_reps"):
        raise RuntimeError("training returned no successful repetition")

    hashes = _result_hashes(result)
    missing_hashes = [name for name in _REQUIRED_PAPER_HASHES if not hashes.get(name)]
    mismatched_hashes = {
        name: {"expected": expected_hashes.get(name), "observed": hashes.get(name)}
        for name in sorted(set(expected_hashes) | set(hashes))
        if expected_hashes.get(name) != hashes.get(name)
    }
    if mismatched_hashes:
        raise RuntimeError(
            f"execution scientific hashes differ from materialized inputs: {mismatched_hashes}"
        )
    if condition.role in PAPER_ROLES and missing_hashes:
        raise RuntimeError(
            f"{condition.role} run lacks required scientific hashes: {missing_hashes}. "
            "It remains an attempt and cannot become paper evidence."
        )
    return {
        "passed": True,
        "checks": {
            "complete_repetition": True,
            "explicit_seed_bundle": bool(condition.seed_bundle),
            "paper_hashes_complete": not missing_hashes,
            "scientific_hashes_match": not mismatched_hashes,
        },
        "missing_paper_hashes": missing_hashes,
    }


def run_atomic_condition(
    condition: AtomicCondition,
    store: RunStore,
    *,
    experiment_fn=None,
) -> tuple[str, Path]:
    """Run one condition and promote it only after validation succeeds."""

    provisional_identity = describe_condition(condition)
    if condition.role in PAPER_ROLES and provisional_identity.environment.get("git_dirty"):
        raise RuntimeError(
            f"{condition.role} runs require a clean Git tree; commit or stash changes first"
        )
    materialized_inputs = materialize_condition(condition, store.inputs_root)
    identity = describe_condition(condition, materialized_inputs)
    existing = store.find_run(condition.study_id, identity.run_id, verify=True)
    if existing is not None:
        return "skipped", existing

    try:
        attempt = store.begin_attempt(
            condition.study_id,
            identity.run_id,
            requested=condition.requested,
            resolved=condition.resolved,
            environment=identity.environment,
            metadata={"condition_id": identity.condition_id, "role": condition.role},
        )
    except RunExistsError:
        existing = store.find_run(condition.study_id, identity.run_id, verify=True)
        if existing is not None:
            return "skipped", existing
        raise
    artifacts_dir = attempt.path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    attempt.write_json("scientific_inputs.json", materialized_inputs.execution_payload())
    journal = MetricsJournal(attempt.path / "metrics.jsonl", identity.run_id, attempt.attempt_id)
    started = time.time()
    previous_environment = {
        key: os.environ.get(key)
        for key in ("FEDPROP_CANONICAL_RUN", "EXPERIMENT_RESULTS_DIR", "EXPERIMENT_TIMESTAMP")
    }
    os.environ["FEDPROP_CANONICAL_RUN"] = "1"
    os.environ["EXPERIMENT_RESULTS_DIR"] = str(artifacts_dir)
    os.environ["EXPERIMENT_TIMESTAMP"] = attempt.attempt_id

    try:
        if experiment_fn is None:
            from src.fedgnn.fl.run import main_experiment as experiment_fn

        with open(attempt.path / "stdout.log", "w", encoding="utf-8") as stdout_file, open(
            attempt.path / "stderr.log", "w", encoding="utf-8"
        ) as stderr_file, redirect_stdout(_Tee(sys.stdout, stdout_file)), redirect_stderr(
            _Tee(sys.stderr, stderr_file)
        ):
            result, output = experiment_fn(
                int(condition.resolved["clients_num"]),
                condition.resolved["beta"],
                condition.resolved["data_loading_option"],
                condition.resolved["model_type"],
                dict(condition.resolved),
                dataset_name=condition.resolved["dataset_name"],
                hop=int(condition.resolved["hop"]),
                fulltraining_flag=bool(condition.resolved.get("fulltraining_flag", False)),
                manage_ray_lifecycle=True,
                durability_bundle=journal,
                materialized_inputs=materialized_inputs,
            )
            if output:
                stdout_file.write("\n" + output + "\n")
                stdout_file.flush()
                os.fsync(stdout_file.fileno())

        validation = _validate_result(
            condition, result, materialized_inputs.scientific_hashes
        )
        duration = time.time() - started
        summary = {
            "schema_version": 1,
            "study_type": condition.study_type,
            "run": {
                "study_id": condition.study_id,
                "condition_id": identity.condition_id,
                "run_id": identity.run_id,
                "role": condition.role,
            },
            "method": {
                "requested": condition.requested["method"],
                "effective": condition.requested["method"],
            },
            "seed_bundle": condition.seed_bundle,
            "result": result,
            "validation": validation,
        }
        result_summary = result["summary"]
        rounds = result.get("rounds") or []
        first_round = rounds[0] if rounds else {}
        index = {
            "condition_id": identity.condition_id,
            "role": condition.role,
            "dataset": condition.requested["dataset"],
            "requested_method": condition.requested["method"],
            "effective_method": condition.requested["method"],
            "model": condition.requested["model"],
            "num_clients": condition.requested["num_clients"],
            "beta": condition.requested["beta"],
            "hop": condition.requested["hop"],
            "root_seed": condition.requested["seed"],
            "git_commit": identity.environment.get("git_commit"),
            "environment_hash": identity.environment_hash,
            "config_hash": identity.config_hash,
            **materialized_inputs.scientific_hashes,
            "checkpoint_policy": condition.resolved.get("evaluation_checkpoint"),
            "selected_round": first_round.get("best_round"),
            "primary_metric_name": "average_global_result",
            "primary_metric_value": result_summary.get("average_global_result"),
            "duration_seconds": duration,
        }
        manifest = {
            "condition_id": identity.condition_id,
            "role": condition.role,
            "study_type": condition.study_type,
            "config_hash": identity.config_hash,
            "environment_hash": identity.environment_hash,
            "execution_identity": identity.execution_identity,
            "seed_bundle": condition.seed_bundle,
            "scientific_hashes": _result_hashes(result),
            "duration_seconds": duration,
            "validation": validation,
            "index": index,
        }
        final_path = store.succeed(attempt, summary, manifest=manifest)
        try:
            store.rebuild_index()
        except OSError as error:
            # The CSV is derived and disposable; index failure cannot revoke a
            # fully verified immutable run.
            print(f"[fedprop] warning: run succeeded but index rebuild failed: {error}")
        return "succeeded", final_path
    except RunExistsError:
        existing = store.find_run(condition.study_id, identity.run_id, verify=True)
        if existing is not None:
            return "skipped", existing
        raise
    except Exception as error:
        store.fail(attempt, error)
        try:
            store.rebuild_index()
        except OSError:
            pass
        raise
    finally:
        journal.close()
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


__all__ = ["ConditionIdentity", "MetricsJournal", "describe_condition", "run_atomic_condition"]
