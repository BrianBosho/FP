"""Run scalar FedProp sweep conditions with optional resource-aware parallelism.

This is a launcher, not part of the experiment core.  It expands the same
``base``/``sweep`` YAML accepted by :mod:`scripts.run_sweep`, writes one scalar
configuration per condition, and starts at most ``--max-workers`` processes.
GPU conditions are admitted only when ``nvidia-smi`` reports a device with at
least ``--gpu-min-free-mb`` available.  A reserved device is held until that
condition exits and is exposed through ``CUDA_VISIBLE_DEVICES``.

W&B is opt-in at this boundary.  When ``--wandb-project`` is supplied, each
condition is uploaded immediately after it exits (success or failure) and
receives the resolved scalar config, explicitly named aggregate metric series,
a table of per-client records, and the complete local result bundle as a W&B
artifact.  The core runner never imports W&B and remains usable without the
package or network access.  Use
``--wandb-mode offline`` for a local W&B log that can be synced later.

Examples::

    # Inspect the queue without creating files or launching anything.
    python scripts/run_sweep_parallel.py --config configs/sweeps/cora.yaml \
        --output experiments/results/cora --dry-run

    # Run two CPU/GPU conditions concurrently; wait for 8 GB free VRAM.
    python scripts/run_sweep_parallel.py --config configs/sweeps/cora.yaml \
        --output experiments/results/cora --run --max-workers 2 \
        --gpu-min-free-mb 8192 --wandb-project TMLR --wandb-mode offline

    # Share one GPU reservation pool across datasets. Outputs are grouped by
    # config stem (for example closure/cora/... and closure/pubmed/...).
    python scripts/run_sweep_parallel.py \
        --config configs/revision/cora_l1_closure.yaml configs/revision/pubmed_l1_closure.yaml \
        --output experiments/results/closure --run --max-workers 2
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import yaml

try:  # Works as ``python scripts/run_sweep_parallel.py`` and as a module.
    from scripts.run_sweep import _load_yaml, _safe_name, expand_sweep, successful_match
except ModuleNotFoundError:  # pragma: no cover - exercised by script invocation
    from run_sweep import _load_yaml, _safe_name, expand_sweep, successful_match


@dataclass(frozen=True)
class GPUState:
    """A point-in-time GPU memory observation in MiB."""

    index: str
    free_mb: int
    total_mb: int | None = None
    used_mb: int | None = None


@dataclass
class PendingCondition:
    index: int
    name: str
    config: dict[str, Any]
    run_dir: Path
    scalar_path: Path
    study: str | None = None


@dataclass
class ActiveCondition:
    pending: PendingCondition
    process: subprocess.Popen
    stdout_handle: Any
    stderr_handle: Any
    gpu_index: str | None


def _stop_active_conditions(active: Sequence[ActiveCondition]) -> None:
    """Terminate child conditions so stopping the scheduler leaves no orphans."""

    running = [item for item in active if item.process.poll() is None]
    for item in running:
        item.process.terminate()
    deadline = time.monotonic() + 10.0
    for item in running:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            item.process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            item.process.kill()
            item.process.wait()
    for item in active:
        if not item.stdout_handle.closed:
            item.stdout_handle.close()
        if not item.stderr_handle.closed:
            item.stderr_handle.close()


def parse_gpu_query(output: str) -> list[GPUState]:
    """Parse ``nvidia-smi --query-gpu`` CSV output.

    Empty or malformed rows are ignored.  This function is intentionally
    pure so the scheduler can be tested on CPU-only CI hosts.
    """

    states: list[GPUState] = []
    for row in csv.reader(output.splitlines()):
        values = [value.strip() for value in row]
        if len(values) < 2:
            continue
        try:
            index = values[0]
            free_mb = int(float(values[1]))
            total_mb = int(float(values[2])) if len(values) > 2 and values[2] else None
            used_mb = int(float(values[3])) if len(values) > 3 and values[3] else None
        except (TypeError, ValueError):
            continue
        if index:
            states.append(GPUState(index=index, free_mb=free_mb, total_mb=total_mb, used_mb=used_mb))
    return states


def query_gpus() -> list[GPUState]:
    """Return current GPU memory state, or an empty list if unavailable."""

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    return parse_gpu_query(completed.stdout)


def requested_device(config: Mapping[str, Any]) -> str:
    """Return the scalar config's requested device string."""

    value = config.get("device", "cpu")
    return str(value).strip().lower()


def needs_gpu(config: Mapping[str, Any]) -> bool:
    """Whether a scalar condition may consume CUDA memory."""

    value = requested_device(config)
    return value == "auto" or value == "cuda" or value.startswith("cuda:") or value == "gpu" or value.startswith("gpu:")


def choose_gpu(
    config: Mapping[str, Any],
    states: Sequence[GPUState],
    occupancy: Mapping[str, int],
    minimum_free_mb: int,
    max_concurrent: int = 1,
) -> str | None:
    """Choose one GPU with spare occupancy slots for a condition, if possible."""

    if not needs_gpu(config):
        return None
    # Explicitly indexed requests are respected when possible.  Generic
    # requests are assigned to the device with the most free memory.
    value = requested_device(config)
    explicit = value.split(":", 1)[1] if ":" in value else None
    candidates = [
        state
        for state in states
        if occupancy.get(state.index, 0) < max_concurrent and state.free_mb >= minimum_free_mb
    ]
    if explicit is not None:
        candidates = [state for state in candidates if state.index == explicit]
    if not candidates:
        return None
    return max(candidates, key=lambda state: state.free_mb).index


def _condition_name(index: int, config: Mapping[str, Any], sweep_keys: Sequence[str]) -> str:
    pieces = [f"run_{index + 1:04d}"]
    for key in sweep_keys:
        pieces.append(f"{_safe_name(key)}-{_safe_name(config[key])}")
    return "_".join(pieces)


def _write_scalar_config(path: Path, config: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(config), sort_keys=True), encoding="utf-8")


def _numeric(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


_WANDB_METRIC_NAMES = {
    "validation_loss": "global_full/validation_loss",
    "validation_accuracy": "global_full/validation_accuracy",
    "client_macro_validation_loss": "server_on_clients/macro_validation_loss",
    "client_macro_validation_accuracy": "server_on_clients/macro_validation_accuracy",
    "client_micro_validation_loss": "server_on_clients/micro_validation_loss",
    "client_micro_validation_accuracy": "server_on_clients/micro_validation_accuracy",
}


def _wandb_metric_name(name: str) -> str:
    """Give evaluation surfaces explicit W&B names; preserve other metrics."""

    return _WANDB_METRIC_NAMES.get(name, name)


def _flatten_scalars(value: Any, prefix: str = "", limit: int = 3) -> dict[str, Any]:
    """Flatten small nested result mappings for W&B summary fields."""

    if limit < 0:
        return {}
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in value.items():
            name = f"{prefix}/{key}" if prefix else str(key)
            if isinstance(item, Mapping):
                output.update(_flatten_scalars(item, name, limit - 1))
            elif isinstance(item, (str, int, float, bool)) or item is None:
                output[name] = item
        return output
    return {prefix: value} if prefix else {}


def _wandb_run_id(pending: PendingCondition, project: str) -> str:
    """Return a stable W&B id for one project/config condition."""

    payload = {
        "project": project,
        "study": pending.study,
        "name": pending.name,
        "config": pending.config,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _wandb_marker_path(pending: PendingCondition) -> Path:
    return pending.run_dir / "wandb_upload.json"


def _wandb_upload_matches(
    pending: PendingCondition,
    *,
    project: str,
    entity: str | None,
    mode: str,
) -> bool:
    try:
        marker = json.loads(_wandb_marker_path(pending).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(marker, Mapping)
        and marker.get("status") == "success"
        and marker.get("project") == project
        and marker.get("entity") == entity
        and marker.get("mode") == mode
        and marker.get("run_id") == _wandb_run_id(pending, project)
    )


def _write_wandb_marker(
    pending: PendingCondition,
    *,
    project: str,
    entity: str | None,
    mode: str,
) -> None:
    path = _wandb_marker_path(pending)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "status": "success",
        "project": project,
        "entity": entity,
        "mode": mode,
        "run_id": _wandb_run_id(pending, project),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def log_wandb(
    pending: PendingCondition,
    *,
    return_code: int | None,
    project: str,
    entity: str | None,
    mode: str,
    group: str | None = None,
) -> None:
    """Upload one completed scalar result, with a lazy optional import."""

    try:
        import wandb  # type: ignore
    except ImportError as exc:
        raise RuntimeError("W&B logging requested but the 'wandb' package is unavailable") from exc

    result_path = pending.run_dir / "result.json"
    config_path = pending.run_dir / "config.yaml"
    metrics_path = pending.run_dir / "metrics.csv"
    client_metrics_path = pending.run_dir / "client_metrics.csv"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        result = {"status": "missing_result"}
    try:
        resolved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(resolved_config, Mapping):
            resolved_config = pending.config
    except (OSError, UnicodeError, yaml.YAMLError):
        # A process can fail before the output writer creates config.yaml.
        # Keep the scheduler-level scalar condition available in that case.
        resolved_config = pending.config
    run = wandb.init(
        project=project,
        entity=entity,
        mode=mode,
        id=_wandb_run_id(pending, project),
        resume="allow" if mode == "online" else None,
        group=group,
        job_type="fedprop",
        name=f"{pending.study}/{pending.name}" if pending.study else pending.name,
        config=resolved_config,
        dir=str(pending.run_dir),
        reinit="finish_previous",
    )
    try:
        if metrics_path.exists():
            with metrics_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    payload = {
                        _wandb_metric_name(key): _numeric(value)
                        for key, value in row.items()
                        if key != "round"
                    }
                    step = row.get("round")
                    try:
                        step_value = int(step) if step is not None else None
                    except ValueError:
                        step_value = None
                    if not payload:
                        continue
                    if step_value is None:
                        wandb.log(payload)
                    else:
                        wandb.log(payload, step=step_value)
        if client_metrics_path.exists():
            with client_metrics_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames or []
                if columns:
                    table = wandb.Table(columns=columns)
                    for row in reader:
                        table.add_data(*(_numeric(row.get(column)) for column in columns))
                    wandb.log({"server_on_clients/records": table})
        summary = _flatten_scalars(result)
        summary["scheduler/status"] = result.get("status") if isinstance(result, Mapping) else "unknown"
        summary["scheduler/return_code"] = return_code
        summary["scheduler/output_dir"] = str(pending.run_dir.resolve())
        run.summary.update(summary)

        artifact = wandb.Artifact(
            name=f"fedprop-result-{_wandb_run_id(pending, project)}",
            type="experiment-result",
            metadata={
                "status": result.get("status") if isinstance(result, Mapping) else "unknown",
                "study": pending.study,
                "condition": pending.name,
            },
        )
        for path in (
            config_path,
            metrics_path,
            client_metrics_path,
            pending.run_dir / "checkpoint.json",
            pending.run_dir / "checkpoint.pt",
            result_path,
        ):
            if path.exists():
                artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
    finally:
        run.finish()
    _write_wandb_marker(
        pending,
        project=project,
        entity=entity,
        mode=mode,
    )


def _build_pending(
    raw: Mapping[str, Any], output_root: Path, *, study: str | None = None
) -> list[PendingCondition]:
    configs = expand_sweep(raw)
    sweep = raw.get("sweep") or {}
    sweep_keys = sorted(sweep) if isinstance(sweep, Mapping) else []
    study_root = output_root / study if study else output_root
    pending: list[PendingCondition] = []
    for index, config in enumerate(configs):
        name = _condition_name(index, config, sweep_keys)
        pending.append(
            PendingCondition(
                index=index,
                name=name,
                config=dict(config),
                run_dir=study_root / name,
                scalar_path=study_root / ".sweep_configs" / f"{index + 1:04d}.yaml",
                study=study,
            )
        )
    return pending


_GENERATED_CONDITION_FILES = (
    "config.yaml",
    "metrics.csv",
    "client_metrics.csv",
    "checkpoint.pt",
    "checkpoint.json",
    "result.json",
    "wandb_upload.json",
    "process.stdout.log",
    "process.stderr.log",
)


def _archive_previous_attempt(run_dir: Path) -> Path | None:
    """Move stale generated files aside before retrying an incomplete run."""

    existing = [run_dir / name for name in _GENERATED_CONDITION_FILES if (run_dir / name).exists()]
    if not existing:
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive = run_dir / "attempt_history" / timestamp
    archive.mkdir(parents=True, exist_ok=False)
    for path in existing:
        # The suffix prevents archived result.json files from being counted by
        # recursive store validators while preserving the exact prior bytes.
        path.replace(archive / f"{path.name}.previous")
    return archive


def _start_condition(
    pending: PendingCondition,
    *,
    command_prefix: Sequence[str],
    gpu_index: str | None,
) -> ActiveCondition:
    _write_scalar_config(pending.scalar_path, pending.config)
    pending.run_dir.mkdir(parents=True, exist_ok=True)
    _archive_previous_attempt(pending.run_dir)
    stdout_handle = (pending.run_dir / "process.stdout.log").open("w", encoding="utf-8")
    stderr_handle = (pending.run_dir / "process.stderr.log").open("w", encoding="utf-8")
    command = list(command_prefix) + [
        "--config",
        str(pending.scalar_path),
        "--output",
        str(pending.run_dir),
    ]
    environment = os.environ.copy()
    # An explicitly indexed request (cuda:1/gpu:1) already addresses the
    # physical index and must not be remapped to local cuda:0 by visibility.
    # Generic cuda/auto requests are safely isolated to the selected device.
    if gpu_index is not None and ":" not in requested_device(pending.config):
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    process = subprocess.Popen(command, stdout=stdout_handle, stderr=stderr_handle, env=environment)
    return ActiveCondition(pending, process, stdout_handle, stderr_handle, gpu_index)


def run_parallel_sweep(
    config_path: str | Path | Sequence[str | Path],
    output_root: str | Path,
    *,
    command: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
    keep_going: bool = False,
    max_workers: int = 1,
    gpu_min_free_mb: int = 0,
    gpu_max_concurrent: int = 1,
    poll_seconds: float = 10.0,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_mode: str = "offline",
    wandb_group: str | None = None,
) -> int:
    """Execute a bounded sweep and return a process-style exit code."""

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if gpu_min_free_mb < 0:
        raise ValueError("gpu_min_free_mb must be non-negative")
    if gpu_max_concurrent < 1:
        raise ValueError("gpu_max_concurrent must be at least 1")
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    if isinstance(config_path, (str, Path)):
        config_paths = [config_path]
    else:
        config_paths = list(config_path)
    if not config_paths:
        raise ValueError("at least one sweep config path is required")
    root = Path(output_root)
    pending: list[PendingCondition] = []
    seen_studies: set[str] = set()
    multi_config = len(config_paths) > 1
    for path in config_paths:
        raw = _load_yaml(path)
        study = _safe_name(Path(path).stem) if multi_config else None
        if study is not None and study in seen_studies:
            raise ValueError(f"duplicate config stem for multi-config sweep: {study!r}")
        if study is not None:
            seen_studies.add(study)
        pending.extend(_build_pending(raw, root, study=study))
    if dry_run:
        for item in pending:
            label = f"{item.study}/" if item.study else ""
            print(f"[{label}{item.index + 1}/{len(pending)}] {item.name}")
            print("  device:", requested_device(item.config), "gpu:", needs_gpu(item.config))
            print("  config:", json.dumps(item.config, sort_keys=True, default=str))
        return 0

    root.mkdir(parents=True, exist_ok=True)
    command_prefix = (
        shlex.split(command)
        if command is not None
        else [sys.executable, "-m", "src.fedgnn.simple_cli"]
    )
    if not command_prefix:
        raise ValueError("runner command cannot be empty")

    queue: list[PendingCondition] = []
    skipped = 0
    wandb_failures = 0
    repairs = 0
    for item in pending:
        if not (resume and successful_match(item.run_dir, item.config)):
            queue.append(item)
            continue
        skipped += 1
        if wandb_project and not _wandb_upload_matches(
            item,
            project=wandb_project,
            entity=wandb_entity,
            mode=wandb_mode,
        ):
            repairs += 1
            try:
                log_wandb(
                    item,
                    return_code=0,
                    project=wandb_project,
                    entity=wandb_entity,
                    mode=wandb_mode,
                    group=wandb_group,
                )
                print(f"W&B UPLOADED {item.name}", flush=True)
            except Exception as exc:
                wandb_failures += 1
                print(f"W&B logging failed for {item.name}: {exc}", file=sys.stderr, flush=True)
    if skipped:
        print(f"SKIP {skipped} matching successful condition(s)", flush=True)
    if repairs:
        print(f"REPAIR {repairs} missing W&B upload(s) for resumed condition(s)", flush=True)
    active: list[ActiveCondition] = []
    occupancy: dict[str, int] = {}
    failures = 0
    stop_launching = False

    try:
        while queue or active:
            launched = False
            while queue and len(active) < max_workers and not stop_launching:
                # Scan the queue so an unavailable GPU condition does not block
                # unrelated CPU conditions that can use an open worker slot.
                states = query_gpus() if any(needs_gpu(item.config) for item in queue) else []
                selected_index: int | None = None
                gpu_index: str | None = None
                for index, candidate in enumerate(queue):
                    candidate_gpu = choose_gpu(
                        candidate.config, states, occupancy, gpu_min_free_mb, gpu_max_concurrent
                    )
                    if needs_gpu(candidate.config) and candidate_gpu is None:
                        continue
                    selected_index = index
                    gpu_index = candidate_gpu
                    break
                if selected_index is None:
                    break
                candidate = queue.pop(selected_index)
                active_item = _start_condition(candidate, command_prefix=command_prefix, gpu_index=gpu_index)
                active.append(active_item)
                if gpu_index is not None:
                    occupancy[gpu_index] = occupancy.get(gpu_index, 0) + 1
                print(
                    f"RUN  {candidate.name} ({candidate.index + 1}/{len(pending)}) "
                    f"gpu={gpu_index or 'none'}",
                    flush=True,
                )
                launched = True

            completed: list[ActiveCondition] = []
            remaining: list[ActiveCondition] = []
            for item in active:
                code = item.process.poll()
                if code is None:
                    remaining.append(item)
                    continue
                item.stdout_handle.close()
                item.stderr_handle.close()
                if item.gpu_index is not None:
                    occupancy[item.gpu_index] = max(0, occupancy.get(item.gpu_index, 1) - 1)
                completed.append(item)
                if code:
                    failures += 1
                    print(f"FAIL {item.pending.name} (exit {code})", file=sys.stderr, flush=True)
                    if not keep_going:
                        stop_launching = True
                else:
                    print(f"DONE {item.pending.name}", flush=True)
                if wandb_project:
                    try:
                        log_wandb(
                            item.pending,
                            return_code=code,
                            project=wandb_project,
                            entity=wandb_entity,
                            mode=wandb_mode,
                            group=wandb_group,
                        )
                        print(f"W&B UPLOADED {item.pending.name}", flush=True)
                    except Exception as exc:
                        wandb_failures += 1
                        print(
                            f"W&B logging failed for {item.pending.name}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
            active = remaining

            if not launched and not completed:
                if not active and queue and stop_launching:
                    break
                # This also covers an all-GPU queue while every device is below
                # the free-memory threshold.  Avoid a tight polling loop that
                # would itself waste CPU while waiting for a device.
                if queue:
                    time.sleep(poll_seconds)
    finally:
        _stop_active_conditions(active)

    if stop_launching and queue:
        print(f"NOT RUN {len(queue)} condition(s) after failure", file=sys.stderr)

    # Local results remain authoritative; any W&B upload failure above is
    # retried by a resumed launcher via the missing-marker repair path, but
    # the scheduler still reports incomplete W&B for this invocation.
    return 1 if failures or wandb_failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        nargs="+",
        help="One or more YAML sweep configs; multiple configs share one scheduler",
    )
    parser.add_argument("--output", required=True, help="Root directory for condition outputs")
    parser.add_argument("--runner-command", default=None, help="Override scalar runner command")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--gpu-min-free-mb", type=int, default=0)
    parser.add_argument(
        "--gpu-max-concurrent",
        type=int,
        default=1,
        help="Conditions allowed to share one GPU index concurrently (default 1, exclusive)",
    )
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--wandb-project", help="Enable W&B logging for completed conditions")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--dry-run", action="store_true", help="Print conditions without creating files")
    parser.add_argument("--run", action="store_true", help="Execute conditions (default is dry-run)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args(argv)
    if args.wandb_project and args.wandb_mode == "disabled":
        parser.error("--wandb-project cannot be combined with --wandb-mode disabled")
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }

    def _interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for signum in previous_handlers:
        signal.signal(signum, _interrupt)
    try:
        return run_parallel_sweep(
            args.config,
            args.output,
            command=args.runner_command,
            dry_run=not args.run,
            resume=not args.no_resume,
            keep_going=args.keep_going,
            max_workers=args.max_workers,
            gpu_min_free_mb=args.gpu_min_free_mb,
            gpu_max_concurrent=args.gpu_max_concurrent,
            poll_seconds=args.poll_seconds,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode,
            wandb_group=args.wandb_group,
        )
    except KeyboardInterrupt:
        print("Interrupted; active condition processes were stopped", file=sys.stderr, flush=True)
        return 130
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
