"""Verify paired FedProp result cells using only JSON, YAML, and stdlib.

One result directory should contain ``config.yaml`` and ``result.json``.  The
verifier walks a results root recursively, groups successful runs by a
method-independent scientific key, and checks that each group contains the
requested methods with matching split/partition/model-initialization values.

Example::

    python scripts/verify_pairing.py experiments/results \
        --methods zero_hop_owned_only,zero_fill_augmented,client_mean_fill_augmented \
        --pairing-key dataset,beta,num_clients,model,hop,aggregation

The default method set is the six primary downstream conditions.  Sweeps can
override it with ``--methods``; this is important for small smoke panels.
Malformed and failed runs are excluded from pairing groups but are reported so
an incomplete result tree cannot look complete.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


DEFAULT_METHODS = (
    "zero_hop_owned_only",
    "zero_fill_augmented",
    "client_mean_fill_augmented",
    "fedprop_adjacency_v1",
    "fedprop_diffusion_v1",
    "full_features_augmented",
)

# Keep the default key explicit and method-independent.  Users can narrow or
# extend it with --pairing-key for a particular study without editing code.
DEFAULT_PAIRING_FIELDS = (
    "dataset",
    "beta",
    "num_clients",
    "model",
    "num_rounds",
    "epochs",
    "lr",
    "optimizer",
    "decay",
    "use_pe",
    "partition_label_policy",
    "aggregation",
    "evaluation_checkpoint",
    "experiment_seed",
    "data_split_seed",
    "partition_seed",
    "model_init_seed",
    "client_training_seed",
    "dataloader_seed",
    "positional_encoding_seed",
)

DEFAULT_SHARED_FIELDS = (
    "split_hash",
    "partition_hash",
    "model_init_hash",
    "data_split_seed",
    "partition_seed",
    "model_init_seed",
)

_MISSING = object()


def _csv_values(value: str | None, *, default: Sequence[str]) -> tuple[str, ...]:
    """Parse a comma-separated CLI field list, preserving declared order."""
    if value is None:
        return tuple(default)
    fields = tuple(item.strip() for item in value.split(",") if item.strip())
    if not fields:
        raise ValueError("field list must contain at least one non-empty name")
    return fields


def _canonical(value: Any) -> str:
    """Make arbitrary YAML/JSON values deterministic and hashable for keys."""
    if value is _MISSING:
        return "<missing>"
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return repr(value)


def _display_value(value: Any) -> Any:
    """Return a compact JSON-safe display value for report entries."""
    if value is _MISSING:
        return "<missing>"
    if isinstance(value, Mapping):
        return {str(key): _display_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_display_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _lookup(record: Mapping[str, Any], field: str) -> Any:
    """Look up a canonical field across config/result compatibility shapes."""
    config = record.get("config", {})
    result = record.get("result", {})
    if not isinstance(config, Mapping):
        config = {}
    if not isinstance(result, Mapping):
        result = {}

    aliases = {
        "dataset": ("dataset", "dataset_name"),
        "method": ("method", "data_loading_option", "data_loading"),
        "model": ("model", "model_type"),
        "num_rounds": ("num_rounds", "rounds"),
        "decay": ("decay", "weight_decay"),
    }
    candidates = aliases.get(field, (field,))
    for candidate in candidates:
        if candidate in config:
            return config[candidate]
    for candidate in candidates:
        if candidate in result:
            return result[candidate]

    # Seed bundles are represented with short names in some historical result
    # files and flat *_seed names in simple configs.
    bundle_names = {
        "experiment_seed": ("experiment_seed",),
        "data_split_seed": ("data_split", "data_split_seed"),
        "partition_seed": ("partition", "partition_seed"),
        "model_init_seed": ("model_init", "model_init_seed"),
        "client_training_seed": ("client_training", "client_training_seed"),
        "dataloader_seed": ("dataloader", "dataloader_seed"),
        "positional_encoding_seed": ("positional_encoding", "positional_encoding_seed"),
    }
    if field in bundle_names:
        for source in (config, result):
            bundle = source.get("seed_bundle")
            if isinstance(bundle, Mapping):
                for candidate in bundle_names[field]:
                    if candidate in bundle:
                        return bundle[candidate]
    for source in (config, result):
        for container_name in ("partition_settings", "metadata", "metrics", "summary"):
            container = source.get(container_name)
            if isinstance(container, Mapping) and field in container:
                return container[field]
            if isinstance(container, Mapping):
                for nested_name in ("scientific_hashes", "hashes", "seed_bundle"):
                    nested = container.get(nested_name)
                    if isinstance(nested, Mapping):
                        if field in nested:
                            return nested[field]
                        if field in bundle_names:
                            for candidate in bundle_names[field]:
                                if candidate in nested:
                                    return nested[candidate]
    return _MISSING


def _load_mapping(path: Path) -> dict[str, Any]:
    """Read one JSON/YAML mapping, raising a useful parse/type error."""
    if path.name == "result.json":
        value = json.loads(path.read_text(encoding="utf-8"))
    else:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"{path.name} must contain a mapping")
    return dict(value)


@dataclass(frozen=True)
class RunRecord:
    path: str
    config: dict[str, Any]
    result: dict[str, Any]
    method: str


@dataclass
class PairingReport:
    pairing_fields: tuple[str, ...]
    expected_methods: tuple[str, ...]
    successful_runs: list[RunRecord]
    groups: list[dict[str, Any]]
    failures: list[dict[str, str]]
    malformed: list[dict[str, str]]
    missing: list[dict[str, Any]]
    duplicates: list[dict[str, Any]]
    missing_shared: list[dict[str, Any]]
    mismatches: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        return not (
            self.failures
            or self.malformed
            or self.missing
            or self.duplicates
            or self.missing_shared
            or self.mismatches
        ) and bool(self.groups)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pairing_fields": list(self.pairing_fields),
            "expected_methods": list(self.expected_methods),
            "successful_runs": len(self.successful_runs),
            "groups": self.groups,
            "failures": self.failures,
            "malformed": self.malformed,
            "missing": self.missing,
            "duplicates": self.duplicates,
            "missing_shared": self.missing_shared,
            "mismatches": self.mismatches,
        }


def discover_runs(results_root: str | Path) -> tuple[list[RunRecord], list[dict[str, str]], list[dict[str, str]]]:
    """Discover successful, failed, and malformed run directories recursively."""
    root = Path(results_root)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"results root is not a directory: {root}")
    directories = {path.parent for path in root.rglob("result.json")}
    # run_sweep stores generated scalar inputs in this directory alongside
    # output runs; they are inputs, not incomplete result cells.
    directories.update(
        path.parent
        for path in root.rglob("config.yaml")
        if ".sweep_configs" not in path.parts
    )
    successful: list[RunRecord] = []
    failures: list[dict[str, str]] = []
    malformed: list[dict[str, str]] = []
    for directory in sorted(directories):
        result_path = directory / "result.json"
        config_path = directory / "config.yaml"
        if not result_path.exists():
            malformed.append({"path": str(directory), "error": "missing result.json"})
            continue
        try:
            result = _load_mapping(result_path)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            malformed.append({"path": str(directory), "error": f"result.json: {exc}"})
            continue
        status = result.get("status")
        if status in {"failure", "failed", "error"}:
            failures.append(
                {"path": str(directory), "error": str(result.get("error") or "run reported failure")}
            )
            continue
        if status != "success":
            malformed.append({"path": str(directory), "error": f"invalid status: {status!r}"})
            continue
        if not config_path.exists():
            malformed.append({"path": str(directory), "error": "missing config.yaml"})
            continue
        try:
            config = _load_mapping(config_path)
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            malformed.append({"path": str(directory), "error": f"config.yaml: {exc}"})
            continue
        method_value = _lookup({"config": config, "result": result}, "method")
        if method_value is _MISSING or not isinstance(method_value, (str, int, float)):
            malformed.append({"path": str(directory), "error": "successful run has no scalar method"})
            continue
        successful.append(RunRecord(str(directory), config, result, str(method_value)))
    return successful, failures, malformed


def verify_pairing(
    results_root: str | Path,
    *,
    methods: Iterable[str] | None = None,
    pairing_fields: Iterable[str] | None = None,
    shared_fields: Iterable[str] | None = None,
) -> PairingReport:
    """Verify method cells and shared scientific values for a results root."""
    expected_methods = tuple(
        str(method) for method in (DEFAULT_METHODS if methods is None else methods)
    )
    if not expected_methods:
        raise ValueError("at least one expected method is required")
    key_fields = tuple(
        pairing_fields if pairing_fields is not None else DEFAULT_PAIRING_FIELDS
    )
    if not key_fields:
        raise ValueError("at least one pairing field is required")
    common_fields = tuple(
        shared_fields if shared_fields is not None else DEFAULT_SHARED_FIELDS
    )
    successful, failures, malformed = discover_runs(results_root)

    grouped: dict[tuple[str, ...], list[RunRecord]] = {}
    display_keys: dict[tuple[str, ...], dict[str, Any]] = {}
    for run in successful:
        source = {"config": run.config, "result": run.result}
        key = tuple(_canonical(_lookup(source, field)) for field in key_fields)
        grouped.setdefault(key, []).append(run)
        display_keys[key] = {
            field: _display_value(_lookup(source, field)) for field in key_fields
        }

    groups: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    missing_shared: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for key in sorted(grouped):
        runs = grouped[key]
        by_method: dict[str, list[RunRecord]] = {}
        for run in runs:
            by_method.setdefault(run.method, []).append(run)
        observed = sorted(by_method)
        absent = [method for method in expected_methods if method not in by_method]
        group_info = {
            "key": display_keys[key],
            "methods": observed,
            "run_paths": sorted(run.path for run in runs),
        }
        groups.append(group_info)
        if absent:
            missing.append({"key": display_keys[key], "methods": absent})
        for method, method_runs in sorted(by_method.items()):
            if len(method_runs) > 1:
                duplicates.append(
                    {
                        "key": display_keys[key],
                        "method": method,
                        "paths": sorted(run.path for run in method_runs),
                    }
                )
        for field in common_fields:
            values: dict[str, list[str]] = {}
            for run in runs:
                value = _lookup({"config": run.config, "result": run.result}, field)
                values.setdefault(_canonical(value), []).append(run.method)
            absent_methods = sorted(
                run.method
                for run in runs
                if _lookup({"config": run.config, "result": run.result}, field) is _MISSING
            )
            if absent_methods:
                missing_shared.append(
                    {
                        "key": display_keys[key],
                        "field": field,
                        "methods": absent_methods,
                    }
                )
            if len(values) > 1:
                mismatches.append(
                    {
                        "key": display_keys[key],
                        "field": field,
                        "values": {
                            canonical: sorted(methods_for_value)
                            for canonical, methods_for_value in values.items()
                        },
                    }
                )

    return PairingReport(
        pairing_fields=key_fields,
        expected_methods=expected_methods,
        successful_runs=successful,
        groups=groups,
        failures=failures,
        malformed=malformed,
        missing=missing,
        duplicates=duplicates,
        missing_shared=missing_shared,
        mismatches=mismatches,
    )


def format_report(report: PairingReport) -> str:
    """Render a compact human-readable pairing report."""
    lines = [
        f"PAIRING CHECK: {'PASS' if report.ok else 'FAIL'}",
        f"successful runs: {len(report.successful_runs)}; groups: {len(report.groups)}",
        f"expected methods: {', '.join(report.expected_methods)}",
    ]
    for title, entries in (
        ("missing cells", report.missing),
        ("duplicate cells", report.duplicates),
        ("missing shared fields", report.missing_shared),
        ("shared-field mismatches", report.mismatches),
        ("failed runs", report.failures),
        ("malformed runs", report.malformed),
    ):
        lines.append(f"{title}: {len(entries)}")
        for entry in entries:
            lines.append("  - " + json.dumps(entry, sort_keys=True, default=str))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", nargs="?", help="root directory searched recursively")
    parser.add_argument("--root", dest="root_option", help="results root (alternative to positional)")
    parser.add_argument(
        "--methods",
        default=None,
        help="comma-separated expected method names (default: six primary methods)",
    )
    parser.add_argument(
        "--pairing-key",
        "--key",
        "--pairing-fields",
        dest="pairing_key",
        default=None,
        help="comma-separated method-independent fields used as the pairing key",
    )
    parser.add_argument(
        "--shared-fields",
        default=None,
        help="comma-separated fields that must match across methods",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    root = args.root_option or args.results_root
    if not root:
        parser.error("a results root is required")
    try:
        methods = _csv_values(args.methods, default=DEFAULT_METHODS)
        pairing_fields = _csv_values(args.pairing_key, default=DEFAULT_PAIRING_FIELDS)
        shared_fields = _csv_values(args.shared_fields, default=DEFAULT_SHARED_FIELDS)
        report = verify_pairing(
            root,
            methods=methods,
            pairing_fields=pairing_fields,
            shared_fields=shared_fields,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True, default=str))
    else:
        print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
