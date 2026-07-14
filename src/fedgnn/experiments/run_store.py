"""Immutable filesystem run store with a rebuildable flat CSV index.

The run store deliberately has no database. A validated successful run lives at
``runs/<study_id>/<run_id>/`` and is the source of truth. Work in progress and
failed attempts live at ``attempts/<study_id>/<run_id>/``. A successful attempt
is prepared entirely in staging and promoted with one same-filesystem rename.

Typical use::

    store = RunStore()  # reads FEDPROP_HOME, with an XDG-style fallback
    attempt = store.begin_attempt("smoke", run_id, requested=..., resolved=...)
    try:
        # Stream logs/metrics directly below attempt.path while training.
        store.succeed(attempt, summary, manifest={"condition_id": condition_id})
    except Exception as exc:
        store.fail(attempt, exc)
        raise

``manifest.json`` is written last and every other file is checksummed. Existing
canonical successes are never overwritten. ``index/runs.csv`` is disposable and
can always be reconstructed with :meth:`RunStore.rebuild_index`.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import os
import re
import socket
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, TextIO

import yaml

from .identity import canonicalize


RUN_SCHEMA_VERSION = 1
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TERMINAL_FAILURE_STATES = frozenset({"failed", "partial", "invalid", "cancelled"})

INDEX_FIELDS: tuple[str, ...] = (
    "schema_version",
    "study_id",
    "condition_id",
    "run_id",
    "role",
    "status",
    "attempt_id",
    "dataset",
    "requested_method",
    "effective_method",
    "model",
    "num_clients",
    "beta",
    "hop",
    "root_seed",
    "git_commit",
    "environment_hash",
    "config_hash",
    "dataset_fingerprint",
    "split_hash",
    "partition_hash",
    "graph_hash",
    "model_init_hash",
    "effective_method_hash",
    "checkpoint_policy",
    "selected_round",
    "primary_metric_name",
    "primary_metric_value",
    "started_at",
    "finished_at",
    "duration_seconds",
    "manifest_sha256",
    "run_path",
    "validation_passed",
)


class RunStoreError(RuntimeError):
    """Base error for the canonical run store."""


class RunExistsError(RunStoreError):
    """Raised when an immutable canonical run already exists."""


class RunLockedError(RunStoreError):
    """Raised when another local process owns the run execution lock."""


class InvalidRunError(RunStoreError):
    """Raised when a staged or canonical run violates the store contract."""


@dataclass(frozen=True)
class VerificationResult:
    """Checksum/schema verification result for one canonical run."""

    path: Path
    valid: bool
    errors: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.valid


@dataclass
class Attempt:
    """Handle for one locked staging attempt.

    Callers may stream ``stdout.log``, ``stderr.log`` and ``metrics.jsonl``
    directly inside :attr:`path`. Small structured documents should use
    :meth:`write_json` or :meth:`write_yaml` for atomic/fsynced replacement.
    """

    store: "RunStore" = field(repr=False)
    study_id: str
    run_id: str
    attempt_id: str
    path: Path
    state: str = "running"
    _lock_handle: TextIO | None = field(default=None, repr=False, compare=False)

    def write_json(self, relative_path: str | Path, value: Any) -> Path:
        path = self.store._attempt_file(self, relative_path)
        _atomic_write_json(path, value)
        return path

    def write_yaml(self, relative_path: str | Path, value: Any) -> Path:
        path = self.store._attempt_file(self, relative_path)
        _atomic_write_yaml(path, value)
        return path

    def release_lock(self) -> None:
        if self._lock_handle is None:
            return
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_handle.close()
            self._lock_handle = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_COMPONENT_RE.fullmatch(value):
        raise ValueError(
            f"{label} must match {_SAFE_COMPONENT_RE.pattern!r}; got {value!r}"
        )
    return value


def _safe_relative_path(value: str | Path) -> Path:
    pure = PurePosixPath(str(value).replace(os.sep, "/"))
    if pure.is_absolute() or not pure.parts or ".." in pure.parts or "." in pure.parts:
        raise ValueError(f"path must be a non-traversing relative path: {value!r}")
    return Path(*pure.parts)


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _json_bytes(value: Any) -> bytes:
    value = canonicalize(value)
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_bytes(path, _json_bytes(value))


def _atomic_write_yaml(path: Path, value: Any) -> None:
    value = canonicalize(value)
    payload = yaml.safe_dump(value, sort_keys=True, allow_unicode=True).encode("utf-8")
    _atomic_write_bytes(path, payload)


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise InvalidRunError(f"expected a JSON object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _files_below(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise InvalidRunError(f"symlinks are not allowed in a run bundle: {path}")
        if path.is_file():
            if path.name == "manifest.json":
                continue
            if path.name.endswith(".tmp"):
                raise InvalidRunError(f"temporary file remains in run bundle: {path}")
            files.append(path)
    return files


def _file_inventory(root: Path) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    for path in _files_below(root):
        relative = path.relative_to(root).as_posix()
        inventory[relative] = {
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return inventory


class RunStore:
    """Canonical run store rooted at ``FEDPROP_HOME``.

    ``home`` takes precedence over the environment. If neither is set, data is
    kept outside the repository under ``~/.local/share/fedprop``.
    """

    def __init__(self, home: str | Path | None = None) -> None:
        if home is None:
            home = os.environ.get("FEDPROP_HOME")
        if home is None:
            home = Path.home() / ".local" / "share" / "fedprop"
        self.home = Path(home).expanduser().resolve()
        self.runs_root = self.home / "runs"
        self.attempts_root = self.home / "attempts"
        self.index_root = self.home / "index"
        self.locks_root = self.home / "locks"
        self.inputs_root = self.home / "inputs"
        for directory in (
            self.runs_root,
            self.attempts_root,
            self.index_root,
            self.locks_root,
            self.inputs_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def run_path(self, study_id: str, run_id: str) -> Path:
        return self.runs_root / _safe_component(study_id, "study_id") / _safe_component(
            run_id, "run_id"
        )

    def begin_attempt(
        self,
        study_id: str,
        run_id: str,
        *,
        requested: Any | None = None,
        resolved: Any | None = None,
        environment: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Attempt:
        """Create and lock a unique staging attempt.

        Raises :class:`RunExistsError` for an existing canonical run and
        :class:`RunLockedError` if another process is already running it.
        """
        study_id = _safe_component(study_id, "study_id")
        run_id = _safe_component(run_id, "run_id")
        lock_path = self.locks_root / study_id / f"{run_id}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock_handle.close()
            raise RunLockedError(f"run is already locked: {study_id}/{run_id}") from error

        canonical_path = self.run_path(study_id, run_id)
        if canonical_path.exists():
            lock_handle.close()
            raise RunExistsError(f"canonical run already exists: {canonical_path}")

        attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt_id = f"{attempt_id}-{uuid.uuid4().hex[:10]}"
        attempt_parent = self.attempts_root / study_id / run_id
        attempt_parent.mkdir(parents=True, exist_ok=True)
        attempt_path = attempt_parent / f"{attempt_id}.running"
        attempt_path.mkdir()
        _fsync_directory(attempt_parent)

        attempt = Attempt(
            store=self,
            study_id=study_id,
            run_id=run_id,
            attempt_id=attempt_id,
            path=attempt_path,
            _lock_handle=lock_handle,
        )
        try:
            if requested is not None:
                attempt.write_yaml("requested.yaml", requested)
            if resolved is not None:
                attempt.write_yaml("resolved.yaml", resolved)
            if environment is not None:
                attempt.write_json("environment.json", environment)
            status: dict[str, Any] = {
                "schema_version": RUN_SCHEMA_VERSION,
                "study_id": study_id,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "state": "running",
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "started_at": _utc_now(),
                "updated_at": _utc_now(),
                "finished_at": None,
                "exit_code": None,
                "failure": None,
            }
            if metadata:
                status["metadata"] = dict(metadata)
            attempt.write_json("status.json", status)
            return attempt
        except Exception:
            attempt.release_lock()
            raise

    def succeed(
        self,
        attempt: Attempt,
        summary: Any,
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> Path:
        """Finalize, checksum and atomically promote a successful attempt."""
        self._validate_attempt(attempt)
        if attempt.state != "running":
            raise InvalidRunError(f"attempt is not running: {attempt.state}")
        final_path = self.run_path(attempt.study_id, attempt.run_id)
        if final_path.exists():
            raise RunExistsError(f"canonical run already exists: {final_path}")

        supplied = dict(manifest or {})
        for reserved in (
            "schema_version",
            "study_id",
            "run_id",
            "attempt_id",
            "status",
            "files",
        ):
            if reserved in supplied:
                raise InvalidRunError(f"manifest field is reserved: {reserved}")
        validation = supplied.get("validation", {"passed": True})
        if not isinstance(validation, Mapping) or validation.get("passed") is not True:
            raise InvalidRunError("successful runs require validation.passed=true")

        attempt.write_json("summary.json", summary)
        status = _read_json(attempt.path / "status.json")
        finished_at = _utc_now()
        status.update(
            {
                "state": "succeeded",
                "updated_at": finished_at,
                "finished_at": finished_at,
                "exit_code": 0,
                "failure": None,
            }
        )
        attempt.write_json("status.json", status)

        manifest_document: dict[str, Any] = {
            **supplied,
            "schema_version": RUN_SCHEMA_VERSION,
            "study_id": attempt.study_id,
            "run_id": attempt.run_id,
            "attempt_id": attempt.attempt_id,
            "status": "succeeded",
            "started_at": status.get("started_at"),
            "finished_at": finished_at,
            "validation": dict(validation),
            "files": _file_inventory(attempt.path),
        }
        # This is intentionally the final write in staging. The directory rename
        # below is the externally visible commit point for canonical success.
        attempt.write_json("manifest.json", manifest_document)
        _fsync_directory(attempt.path)

        final_path.parent.mkdir(parents=True, exist_ok=True)
        if final_path.exists():
            raise RunExistsError(f"canonical run already exists: {final_path}")
        os.rename(attempt.path, final_path)
        _fsync_directory(final_path.parent)
        attempt.path = final_path
        attempt.state = "succeeded"
        attempt.release_lock()
        return final_path

    def fail(
        self,
        attempt: Attempt,
        error: BaseException | str,
        *,
        state: str = "failed",
        exit_code: int | None = 1,
    ) -> Path:
        """Finalize a non-successful attempt without creating a canonical run."""
        self._validate_attempt(attempt)
        if state not in _TERMINAL_FAILURE_STATES:
            raise ValueError(f"invalid failure state: {state!r}")
        if attempt.state != "running":
            return attempt.path

        try:
            status_path = attempt.path / "status.json"
            status = _read_json(status_path) if status_path.exists() else {}
            finished_at = _utc_now()
            if isinstance(error, BaseException):
                failure = {"kind": type(error).__name__, "message": str(error)}
            else:
                failure = {"kind": "Error", "message": str(error)}
            status.update(
                {
                    "schema_version": RUN_SCHEMA_VERSION,
                    "study_id": attempt.study_id,
                    "run_id": attempt.run_id,
                    "attempt_id": attempt.attempt_id,
                    "state": state,
                    "updated_at": finished_at,
                    "finished_at": finished_at,
                    "exit_code": exit_code,
                    "failure": failure,
                }
            )
            attempt.write_json("status.json", status)
            failed_path = attempt.path.with_name(f"{attempt.attempt_id}.{state}")
            os.rename(attempt.path, failed_path)
            _fsync_directory(failed_path.parent)
            attempt.path = failed_path
            attempt.state = state
            return failed_path
        finally:
            attempt.release_lock()

    def find_run(
        self,
        study_id: str,
        run_id: str,
        *,
        verify: bool = False,
    ) -> Path | None:
        """Return a canonical successful run, or ``None`` if absent/invalid."""
        path = self.run_path(study_id, run_id)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = _read_json(manifest_path)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        if (
            manifest.get("status") != "succeeded"
            or manifest.get("study_id") != study_id
            or manifest.get("run_id") != run_id
        ):
            return None
        if verify and not self.verify_run(study_id, run_id):
            return None
        return path

    def verify_run(self, study_id: str, run_id: str) -> VerificationResult:
        """Verify manifest identity, complete file inventory, sizes and hashes."""
        path = self.run_path(study_id, run_id)
        errors: list[str] = []
        manifest_path = path / "manifest.json"
        try:
            manifest = _read_json(manifest_path)
        except Exception as error:  # report rather than throw during audits
            return VerificationResult(path, False, (f"manifest unreadable: {error}",))

        if manifest.get("schema_version") != RUN_SCHEMA_VERSION:
            errors.append("unsupported schema_version")
        if manifest.get("study_id") != study_id:
            errors.append("study_id mismatch")
        if manifest.get("run_id") != run_id:
            errors.append("run_id mismatch")
        if manifest.get("status") != "succeeded":
            errors.append("manifest status is not succeeded")
        validation = manifest.get("validation")
        if not isinstance(validation, dict) or validation.get("passed") is not True:
            errors.append("validation.passed is not true")

        expected = manifest.get("files")
        if not isinstance(expected, dict):
            errors.append("manifest files inventory is missing")
            expected = {}
        try:
            actual = _file_inventory(path)
        except Exception as error:
            errors.append(str(error))
            actual = {}

        expected_names = set(expected)
        actual_names = set(actual)
        for missing in sorted(expected_names - actual_names):
            errors.append(f"missing file: {missing}")
        for extra in sorted(actual_names - expected_names):
            errors.append(f"unmanifested file: {extra}")
        for name in sorted(expected_names & actual_names):
            record = expected.get(name)
            if not isinstance(record, dict):
                errors.append(f"invalid inventory record: {name}")
                continue
            if record.get("size_bytes") != actual[name]["size_bytes"]:
                errors.append(f"size mismatch: {name}")
            if record.get("sha256") != actual[name]["sha256"]:
                errors.append(f"checksum mismatch: {name}")
        return VerificationResult(path, not errors, tuple(errors))

    def rebuild_index(self) -> Path:
        """Atomically rebuild deterministic ``index/runs.csv`` from manifests."""
        rows: list[dict[str, Any]] = []
        if self.runs_root.exists():
            for study_path in sorted(self.runs_root.iterdir(), key=lambda path: path.name):
                if not study_path.is_dir() or study_path.is_symlink():
                    continue
                for run_path in sorted(study_path.iterdir(), key=lambda path: path.name):
                    if not run_path.is_dir() or run_path.is_symlink():
                        continue
                    rows.append(self._index_row(study_path.name, run_path))

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer,
            fieldnames=list(INDEX_FIELDS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in INDEX_FIELDS})
        index_path = self.index_root / "runs.csv"
        _atomic_write_bytes(index_path, buffer.getvalue().encode("utf-8"))
        return index_path

    def _index_row(self, study_id: str, run_path: Path) -> dict[str, Any]:
        manifest_path = run_path / "manifest.json"
        base: dict[str, Any] = {
            "schema_version": RUN_SCHEMA_VERSION,
            "study_id": study_id,
            "run_id": run_path.name,
            "status": "invalid_manifest",
            "run_path": run_path.relative_to(self.home).as_posix(),
            "validation_passed": False,
        }
        try:
            manifest = _read_json(manifest_path)
            index_values = manifest.get("index", {})
            if not isinstance(index_values, Mapping):
                index_values = {}
            base.update(index_values)
            for field in INDEX_FIELDS:
                if field in manifest and field not in {"run_path", "manifest_sha256"}:
                    base[field] = manifest[field]
            validation = manifest.get("validation", {})
            base.update(
                {
                    "schema_version": manifest.get("schema_version", ""),
                    "study_id": manifest.get("study_id", study_id),
                    "run_id": manifest.get("run_id", run_path.name),
                    "status": manifest.get("status", "invalid_manifest"),
                    "attempt_id": manifest.get("attempt_id", ""),
                    "started_at": manifest.get("started_at", ""),
                    "finished_at": manifest.get("finished_at", ""),
                    "manifest_sha256": _sha256_file(manifest_path),
                    "run_path": run_path.relative_to(self.home).as_posix(),
                    "validation_passed": bool(
                        isinstance(validation, Mapping) and validation.get("passed") is True
                    ),
                }
            )
        except Exception:
            pass
        return base

    def _attempt_file(self, attempt: Attempt, relative_path: str | Path) -> Path:
        self._validate_attempt(attempt)
        return attempt.path / _safe_relative_path(relative_path)

    def _validate_attempt(self, attempt: Attempt) -> None:
        if not isinstance(attempt, Attempt) or attempt.store is not self:
            raise InvalidRunError("attempt does not belong to this run store")
        try:
            attempt.path.resolve().relative_to(self.home)
        except ValueError as error:
            raise InvalidRunError("attempt path is outside the run store") from error
        if not attempt.path.exists():
            raise InvalidRunError(f"attempt path does not exist: {attempt.path}")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


__all__ = [
    "Attempt",
    "INDEX_FIELDS",
    "InvalidRunError",
    "RUN_SCHEMA_VERSION",
    "RunExistsError",
    "RunLockedError",
    "RunStore",
    "RunStoreError",
    "VerificationResult",
]
