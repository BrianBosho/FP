"""Strict, small study specifications for the canonical experiment runner."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
from typing import Any, Iterable, TypedDict

import yaml
from omegaconf import OmegaConf

from src.fedgnn.methods import PRIMARY_METHODS


SCHEMA_VERSION = 1
ROLES = {"smoke", "exploratory", "confirmatory", "reproduction", "benchmark"}
# PRIMARY_METHODS re-exported from src.fedgnn.methods for existing importers.
MATRIX_KEYS = {
    "dataset",
    "method",
    "model",
    "num_clients",
    "beta",
    "hop",
    "seed",
    "use_pe",
    "num_iterations",
    "diffusion_t",
    "alpha",
}
_TOP_LEVEL_KEYS = {
    "schema_version",
    "study_id",
    "study_type",
    "role",
    "base_config",
    "matrix",
    "overrides",
    "protocol",
}
_REQUIRED_MATRIX_KEYS = {"dataset", "method", "model", "num_clients", "beta", "hop", "seed"}


class StudyValidationError(ValueError):
    """Raised when a canonical study document is ambiguous or incomplete."""


class SeedBundle(TypedDict):
    """Explicit, independently-consumed RNG seed streams.

    Every field here MUST have exactly one real, grep-able consumer in
    ``src/``. Do not add a field until you can point at the code that reads
    it, and delete a field the moment its last consumer goes away -- an
    unread seed recorded in a result manifest is provenance fiction. See the
    per-field consumer map below (kept here so it travels with the type):

      data_split          -> src/fedgnn/data/datasets.py (_load_webkb node-split RNG)
      partition            -> src/fedgnn/data/partitioning.py (label_dirichlet_partition draw)
      model_init            -> src/fedgnn/fl/run.py (global model construction, scoped reseed)
      client_training        -> src/fedgnn/fl/client.py -> fl/train.py train()/train_with_minibatch()
      dataloader              -> src/fedgnn/fl/train.py train_with_minibatch() NeighborLoader(generator=...)
      positional_encoding      -> src/fedgnn/data/positional_encoding.py generate_rfp_encoding()

    ``study`` (root-level, unread) and ``propagation`` (no reachable
    stochastic propagation code path; the only propagation-adjacent
    randomness is the out-of-scope ``adaptive_t`` diameter sampler) were
    dropped: recording them would be fiction.
    """

    data_split: int
    partition: int
    model_init: int
    client_training: int
    dataloader: int
    positional_encoding: int


@dataclass(frozen=True)
class AtomicCondition:
    """One scalar scientific condition produced from a study matrix."""

    study_id: str
    study_type: str
    role: str
    requested: dict[str, Any]
    resolved: dict[str, Any]
    seed_bundle: SeedBundle


def _as_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _resolve_base_config(study_path: Path, value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate
    local = (study_path.parent / candidate).resolve()
    if local.exists():
        return local
    # Repository-relative paths make tracked study files location-independent.
    from src.fedgnn.utils.project_paths import find_repo_root

    return (find_repo_root(study_path) / candidate).resolve()


def _validate_document(document: dict[str, Any], source: Path) -> None:
    unknown = sorted(set(document) - _TOP_LEVEL_KEYS)
    if unknown:
        raise StudyValidationError(f"Unknown study key(s) in {source}: {unknown}")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise StudyValidationError(
            f"{source} must declare schema_version: {SCHEMA_VERSION}"
        )
    study_id = document.get("study_id")
    if not isinstance(study_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", study_id):
        raise StudyValidationError(
            "study_id must use lowercase letters, digits, underscores, or hyphens"
        )
    role = document.get("role")
    if role not in ROLES:
        raise StudyValidationError(f"role must be one of {sorted(ROLES)}; got {role!r}")

    matrix = document.get("matrix")
    if not isinstance(matrix, dict):
        raise StudyValidationError("matrix must be a mapping of dimension names to lists")
    unknown_matrix = sorted(set(matrix) - MATRIX_KEYS)
    if unknown_matrix:
        raise StudyValidationError(f"Unknown matrix dimension(s): {unknown_matrix}")
    missing = sorted(_REQUIRED_MATRIX_KEYS - set(matrix))
    if missing:
        raise StudyValidationError(f"Missing required matrix dimension(s): {missing}")
    for key, values in matrix.items():
        if not isinstance(values, list) or not values:
            raise StudyValidationError(f"matrix.{key} must be a non-empty list")

    seeds = matrix["seed"]
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise StudyValidationError("matrix.seed must contain integers only")
    if len(set(seeds)) != len(seeds):
        raise StudyValidationError("matrix.seed must not contain duplicates")

    methods = set(matrix["method"])
    unknown_methods = sorted(methods - PRIMARY_METHODS)
    if unknown_methods:
        raise StudyValidationError(f"Unknown stable method ID(s): {unknown_methods}")

    protocol = document.get("protocol") or {}
    if not isinstance(protocol, dict):
        raise StudyValidationError("protocol must be a mapping")
    required_methods = set(protocol.get("required_methods") or [])
    if required_methods - PRIMARY_METHODS:
        raise StudyValidationError(
            f"protocol.required_methods contains unknown IDs: "
            f"{sorted(required_methods - PRIMARY_METHODS)}"
        )
    missing_methods = sorted(required_methods - methods)
    if missing_methods:
        raise StudyValidationError(
            f"Study does not cover protocol.required_methods: {missing_methods}"
        )


def load_study(path: str | Path) -> dict[str, Any]:
    """Load and validate a canonical study YAML document."""

    source = Path(path).expanduser().resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise StudyValidationError(f"{source} must contain a YAML mapping")
    _validate_document(raw, source)
    raw["_source"] = str(source)
    return raw


def _seed_bundle(root_seed: int) -> SeedBundle:
    # Every field here is fed to exactly one real RNG consumer (see
    # SeedBundle's docstring). Do not add a field back without wiring it.
    return {
        "data_split": root_seed,
        "partition": root_seed,
        "model_init": root_seed,
        "client_training": root_seed,
        "dataloader": root_seed,
        "positional_encoding": root_seed,
    }


def _merged_defaults(document: dict[str, Any]) -> dict[str, Any]:
    source = Path(document["_source"])
    base_path = _resolve_base_config(source, document.get("base_config"))
    if base_path is not None and not base_path.exists():
        raise StudyValidationError(f"base_config does not exist: {base_path}")
    base = OmegaConf.load(base_path) if base_path is not None else OmegaConf.create({})
    overrides = document.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise StudyValidationError("overrides must be a mapping")
    merged = OmegaConf.merge(base, OmegaConf.create(overrides))
    plain = _as_plain(merged)
    if not isinstance(plain, dict):
        raise StudyValidationError("resolved defaults must be a mapping")

    training = plain.get("training") or {}
    if isinstance(training, dict):
        if "lr" in training:
            plain["lr"] = training["lr"]
        if "optimizer" in training:
            plain["optimizer"] = training["optimizer"]
        if "weight_decay" in training:
            plain["decay"] = training["weight_decay"]
        if "epochs" in training:
            plain["epochs"] = training["epochs"]
        if "patience" in training:
            plain["early_stopping_patience"] = training["patience"]
    return plain


def expand_study(document_or_path: dict[str, Any] | str | Path) -> list[AtomicCondition]:
    """Expand a validated study into deterministic scalar conditions."""

    document = (
        load_study(document_or_path)
        if isinstance(document_or_path, (str, Path))
        else dict(document_or_path)
    )
    if "_source" not in document:
        raise StudyValidationError("Pass a path or a document returned by load_study()")

    defaults = _merged_defaults(document)
    matrix = document["matrix"]
    keys = sorted(matrix)
    conditions: list[AtomicCondition] = []
    for values in product(*(matrix[key] for key in keys)):
        requested = dict(zip(keys, values))
        seed = int(requested["seed"])
        seed_bundle = _seed_bundle(seed)
        resolved = dict(defaults)
        resolved.update(
            {
                "schema_version": SCHEMA_VERSION,
                "study_id": document["study_id"],
                "study_type": document.get("study_type", "downstream"),
                "role": document["role"],
                "dataset_name": requested["dataset"],
                "data_loading_option": requested["method"],
                "model_type": requested["model"],
                "clients_num": int(requested["num_clients"]),
                "num_clients": int(requested["num_clients"]),
                "beta": requested["beta"],
                "hop": int(requested["hop"]),
                # `experiment_seed` is kept only for legacy, non-canonical
                # config paths (e.g. run_experiments.py) that still read it
                # directly. Canonical execution reads the explicit
                # `*_seed` keys below instead, one per independently
                # consumed RNG stream.
                "experiment_seed": seed,
                "partition_seed": seed_bundle["partition"],
                "data_split_seed": seed_bundle["data_split"],
                "model_init_seed": seed_bundle["model_init"],
                "client_training_seed": seed_bundle["client_training"],
                "dataloader_seed": seed_bundle["dataloader"],
                "positional_encoding_seed": seed_bundle["positional_encoding"],
                "seed_bundle": seed_bundle,
                "repetitions": 1,
                "use_wandb": bool(defaults.get("use_wandb", False)),
            }
        )
        for optional in MATRIX_KEYS - _REQUIRED_MATRIX_KEYS:
            if optional in requested:
                resolved[optional] = requested[optional]
        conditions.append(
            AtomicCondition(
                study_id=document["study_id"],
                study_type=document.get("study_type", "downstream"),
                role=document["role"],
                requested=requested,
                resolved=resolved,
                seed_bundle=seed_bundle,
            )
        )
    return conditions


def iter_condition_rows(conditions: Iterable[AtomicCondition]) -> Iterable[dict[str, Any]]:
    """Return compact rows suitable for CLI plan output."""

    for index, condition in enumerate(conditions, start=1):
        yield {"index": index, **condition.requested}
