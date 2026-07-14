"""Deterministic identities for scientific experiment conditions and runs.

The public API is intentionally small:

``canonical_hash(value)``
    Hash a recursively canonical JSON representation.
``make_condition_id(study_id, scientific_config)``
    Identify a scientific condition while ignoring output/orchestration fields.
``make_run_id(study_id, condition_id, execution_identity)``
    Identify one execution identity (code, data and environment fingerprints).

Callers should put every scientifically meaningful value, including the complete
seed bundle, in ``scientific_config``.  Unknown Python objects are rejected rather
than converted with ``str()`` because a string fallback is not a stable scientific
serialization contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Collection


class CanonicalizationError(ValueError):
    """Raised when a value cannot be represented by the identity contract."""


# These fields can alter where/how a job executes, but not the scientific
# condition it represents.  Exclusions apply recursively by exact mapping key.
# Scientific runtime choices (for example AMP or numerical dtype) are
# deliberately *not* excluded.
IDENTITY_EXCLUDED_FIELDS: frozenset[str] = frozenset(
    {
        "results_dir",
        "output_dir",
        "summary_dir",
        "run_dir",
        "log_dir",
        "checkpoint_dir",
        "cache_dir",
        "shard_cache_dir",
        "wandb_dir",
        "paths",
        "save_results",
        "resume_completed",
        "use_wandb",
        "wandb_mode",
        "wandb_project",
        "wandb_entity",
        "device",
        "feature_prop_device",
        "data_loading_device",
        "keep_data_on_gpu",
        "max_concurrent_clients",
        "client_num_gpus",
        "ray_num_gpus",
        "ray_port",
        "ray_object_store_memory_bytes",
        "ray_include_dashboard",
        "ray_object_spilling_threshold",
        "ray_max_io_workers",
        "num_workers",
        "workers",
        "jobs",
    }
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _as_plain_container(value: Any) -> Any:
    """Convert an OmegaConf container without making it a required import here."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True, enum_to_str=True)
    except ImportError:
        pass
    return value


def canonicalize(
    value: Any,
    *,
    exclude_fields: Collection[str] = (),
    _path: str = "$",
) -> Any:
    """Return a JSON-compatible, recursively canonical representation.

    Supported values are ``None``, booleans, integers, finite floats, strings,
    mappings with string keys, and list/tuple sequences. Mapping key order is
    normalized. Sets, paths, bytes, NumPy scalars, dataclasses and arbitrary
    objects are rejected explicitly.
    """
    value = _as_plain_container(value)
    excluded = frozenset(exclude_fields)

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"non-finite float at {_path}: {value!r}")
        # Normalize signed zero, whose distinction is irrelevant to configs.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key in sorted(value.keys(), key=lambda item: str(item)):
            if not isinstance(key, str):
                raise CanonicalizationError(
                    f"mapping key at {_path} must be a string, got {type(key).__name__}"
                )
            if key in excluded:
                continue
            normalized[key] = canonicalize(
                value[key], exclude_fields=excluded, _path=f"{_path}.{key}"
            )
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            canonicalize(item, exclude_fields=excluded, _path=f"{_path}[{index}]")
            for index, item in enumerate(value)
        ]

    raise CanonicalizationError(
        f"unsupported value at {_path}: {type(value).__module__}.{type(value).__qualname__}"
    )


def canonical_json(
    value: Any,
    *,
    exclude_fields: Collection[str] = (),
) -> str:
    """Serialize a value using the canonical experiment JSON contract."""
    normalized = canonicalize(value, exclude_fields=exclude_fields)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_hash(
    value: Any,
    *,
    exclude_fields: Collection[str] = (),
) -> str:
    """Return the full SHA-256 hex digest of a canonicalized value."""
    payload = canonical_json(value, exclude_fields=exclude_fields).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_id_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(
            f"{label} must match {_SAFE_ID_RE.pattern!r}; got {value!r}"
        )
    return value


def make_condition_id(
    study_id: str,
    scientific_config: Any,
    *,
    exclude_fields: Collection[str] = IDENTITY_EXCLUDED_FIELDS,
    digest_length: int = 16,
) -> str:
    """Return a stable ID for one scientific condition.

    ``scientific_config`` must include its seed bundle and method contract.
    Output locations and orchestration fields are excluded by default.
    """
    study_id = _validate_id_component(study_id, "study_id")
    if not 12 <= digest_length <= 64:
        raise ValueError("digest_length must be between 12 and 64")
    digest = canonical_hash(
        {
            "identity_schema_version": 1,
            "study_id": study_id,
            "scientific_config": scientific_config,
        },
        exclude_fields=exclude_fields,
    )
    return f"{study_id}-{digest[:digest_length]}"


def make_run_id(
    study_id: str,
    condition_id: str,
    execution_identity: Any,
    *,
    exclude_fields: Collection[str] = IDENTITY_EXCLUDED_FIELDS,
    digest_length: int = 16,
) -> str:
    """Return a stable ID for an executed condition.

    ``execution_identity`` should contain code, environment, dataset, split,
    partition, graph and effective-method hashes. It must not contain timestamps
    or attempt IDs.
    """
    study_id = _validate_id_component(study_id, "study_id")
    _validate_id_component(condition_id, "condition_id")
    if not 12 <= digest_length <= 64:
        raise ValueError("digest_length must be between 12 and 64")
    digest = canonical_hash(
        {
            "identity_schema_version": 1,
            "study_id": study_id,
            "condition_id": condition_id,
            "execution_identity": execution_identity,
        },
        exclude_fields=exclude_fields,
    )
    return f"{study_id}-{digest[:digest_length]}"


__all__ = [
    "CanonicalizationError",
    "IDENTITY_EXCLUDED_FIELDS",
    "canonicalize",
    "canonical_json",
    "canonical_hash",
    "make_condition_id",
    "make_run_id",
]
