"""Versioned materialization of scientific inputs before experiment execution."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch

from src.fedgnn.data.loaders import load_dataset
from src.fedgnn.data.partitioning import (
    make_partition_assignment,
    validate_partition_assignment,
)
from src.fedgnn.experiments.identity import canonical_hash, canonical_json
from src.fedgnn.experiments.study import AtomicCondition
from src.fedgnn.methods import FEATURE_PROP_METHODS, method_spec


MATERIALIZATION_SCHEMA_VERSION = 1
PARTITION_ALGORITHM = "label_dirichlet_bfs_v1"
GRAPH_CONSTRUCTION_SCHEMA = "training_topology_contract_v1"
_FEATURE_PROP_METHODS = FEATURE_PROP_METHODS  # re-exported from src.fedgnn.methods


@dataclass(frozen=True)
class MaterializedInputs:
    """Immutable inputs and hashes that execution must observe exactly."""

    scientific_hashes: dict[str, str]
    split_indices: dict[str, list[int]]
    partition_assignment: list[list[int]]
    dataset_name: str
    num_nodes: int
    input_dim: int
    num_classes: int
    input_path: Path

    def execution_payload(self) -> dict[str, Any]:
        return {
            "schema_version": MATERIALIZATION_SCHEMA_VERSION,
            "scientific_hashes": dict(self.scientific_hashes),
            "dataset_name": self.dataset_name,
            "num_nodes": self.num_nodes,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "shared_input_path": str(self.input_path),
        }


def _update_tensor(hasher: Any, label: str, tensor: torch.Tensor) -> None:
    value = tensor.detach().cpu().contiguous()
    hasher.update(canonical_json({
        "label": label,
        "dtype": str(value.dtype),
        "shape": list(value.shape),
    }).encode("utf-8"))
    hasher.update(b"\0")
    memory = memoryview(value.view(torch.uint8).numpy())
    for offset in range(0, memory.nbytes, 8 * 1024 * 1024):
        hasher.update(memory[offset : offset + 8 * 1024 * 1024])
    hasher.update(b"\0")


def dataset_fingerprint(data: Any, dataset_name: str) -> str:
    """Hash exact features, labels, and stored topology; masks are separate."""
    hasher = hashlib.sha256()
    hasher.update(
        canonical_json(
            {
                "schema": "dataset_content_v1",
                "dataset": dataset_name.lower(),
                "num_nodes": int(data.num_nodes),
            }
        ).encode("utf-8")
    )
    for label in ("x", "y", "edge_index"):
        _update_tensor(hasher, label, getattr(data, label))
    return hasher.hexdigest()


def topology_hash(data: Any) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"stored_topology_v1\0")
    _update_tensor(hasher, "edge_index", data.edge_index)
    return hasher.hexdigest()


def split_indices(data: Any) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for name in ("train", "val", "test"):
        mask = getattr(data, f"{name}_mask", None)
        if mask is None:
            raise ValueError(f"dataset is missing required {name}_mask")
        flat = mask.detach().cpu().bool()
        if flat.ndim != 1 or int(flat.numel()) != int(data.num_nodes):
            raise ValueError(f"{name}_mask must be one-dimensional with num_nodes entries")
        result[name] = torch.where(flat)[0].tolist()
    return result


def split_hash(indices: dict[str, list[int]], num_nodes: int) -> str:
    return canonical_hash({
        "schema": "node_split_v1",
        "num_nodes": int(num_nodes),
        **{name: sorted(map(int, indices[name])) for name in ("train", "val", "test")},
    })


def apply_split_indices(data: Any, indices: dict[str, list[int]]) -> None:
    """Replace loader-provided masks with the persisted materialized split."""
    num_nodes = int(data.num_nodes)
    occupied: set[int] = set()
    for name in ("train", "val", "test"):
        values = indices.get(name)
        if not isinstance(values, list):
            raise ValueError(f"materialized split.{name} must be a list")
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        for raw_index in values:
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise ValueError(f"materialized split index must be integer: {raw_index!r}")
            if not 0 <= raw_index < num_nodes:
                raise ValueError(f"materialized split index {raw_index} outside [0, {num_nodes})")
            if raw_index in occupied:
                raise ValueError(f"materialized split index {raw_index} occurs in multiple masks")
            occupied.add(raw_index)
            mask[raw_index] = True
        setattr(data, f"{name}_mask", mask.to(data.x.device))


def partition_hash(assignment: list[list[int]]) -> str:
    return canonical_hash({
        "schema": "client_partition_v1",
        "assignment": [sorted(map(int, values)) for values in assignment],
    })


def graph_hash(
    *,
    full_topology_hash: str,
    partition_digest: str,
    method: str,
    hop: int,
) -> str:
    family = method_spec(method).graph_family
    effective_hop = 0 if family == "owned_only" else int(hop)
    return canonical_hash({
        "schema": GRAPH_CONSTRUCTION_SCHEMA,
        "full_topology_hash": full_topology_hash,
        "partition_hash": partition_digest,
        "family": family,
        "hop": effective_hop,
    })


def effective_method_hash(method: str, config: dict[str, Any]) -> str:
    propagation_keys = (
        "num_iterations", "feature_prop_tolerance", "feature_prop_init_strategy",
        "diffusion_t", "alpha",
    )
    spec = method_spec(method)
    return canonical_hash({
        "schema": "effective_method_v1", "requested_method": method,
        "graph_family": spec.graph_family,
        "use_pe": spec.is_feature_propagation and bool(config.get("use_pe", True)),
        "propagation": {key: config[key] for key in propagation_keys if key in config},
    })


def hash_model_state(model: torch.nn.Module) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"model_state_dict_v1\0")
    for name, value in sorted(model.state_dict().items()):
        _update_tensor(hasher, name, value)
    return hasher.hexdigest()


def model_init_hash(
    *,
    model_type: str,
    input_dim: int,
    num_classes: int,
    dataset_name: str,
    config: dict[str, Any],
    seed: int,
) -> str:
    """Instantiate the real model while preserving all caller RNG state."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        from src.fedgnn.fl.run import instantiate_model

        with redirect_stdout(io.StringIO()):
            model = instantiate_model(
                model_type, input_dim, num_classes, "cpu", dataset_name, config
            )
        return hash_model_state(model)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _persist_input(path: Path, payload: dict[str, Any]) -> None:
    """Create an immutable JSON record atomically, serialized by a file lock."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != payload:
                raise RuntimeError(f"materialized input conflict at {path}")
            return
        encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def _effective_input_dim(data: Any, condition: AtomicCondition) -> int:
    dimension = int(data.x.size(1))
    if method_spec(condition.requested["method"]).is_feature_propagation and bool(
        condition.resolved.get("use_pe", True)
    ):
        dimension += int(condition.resolved.get("pe_r", 64))
    return dimension


def materialize_condition(
    condition: AtomicCondition,
    inputs_root: str | Path,
    *,
    cache: dict[tuple[Any, ...], tuple[Any, Any, dict[str, list[int]], list[list[int]]]] | None = None,
) -> MaterializedInputs:
    """Materialize exact inputs before a final run ID or training is created."""
    method_spec(condition.requested["method"])  # fail loudly before any data loading
    config = dict(condition.resolved)
    dataset_name = str(config["dataset_name"])
    num_clients = int(config["clients_num"])
    beta = config["beta"]
    partition_seed = int(condition.seed_bundle["partition"])
    label_policy = str(config.get("partition_label_policy", "train_only"))
    cache_key = (
        dataset_name,
        condition.seed_bundle["data_split"],
        num_clients,
        beta,
        partition_seed,
        label_policy,
    )
    prepared = cache.get(cache_key) if cache is not None else None
    if prepared is None:
        data, dataset = load_dataset(dataset_name, "cpu", config=config)
        indices = split_indices(data)
        assignment = make_partition_assignment(
            data,
            num_clients,
            beta,
            partition_seed=partition_seed,
            partition_label_policy=label_policy,
        )
        prepared = (data, dataset, indices, assignment)
        if cache is not None:
            cache[cache_key] = prepared
    data, dataset, indices, assignment = prepared

    data_digest = dataset_fingerprint(data, dataset_name)
    split_digest = split_hash(indices, int(data.num_nodes))
    partition_digest = partition_hash(assignment)
    topology_digest = topology_hash(data)
    method = condition.requested["method"]
    graph_digest = graph_hash(
        full_topology_hash=topology_digest,
        partition_digest=partition_digest,
        method=method,
        hop=int(config["hop"]),
    )
    input_dim = _effective_input_dim(data, condition)
    num_classes = int(dataset.num_classes)
    model_digest = model_init_hash(
        model_type=str(config["model_type"]),
        input_dim=input_dim,
        num_classes=num_classes,
        dataset_name=dataset_name,
        config=config,
        seed=int(condition.seed_bundle["model_init"]),
    )
    method_digest = effective_method_hash(method, config)
    hashes = {
        "dataset_fingerprint": data_digest,
        "split_hash": split_digest,
        "partition_hash": partition_digest,
        "graph_hash": graph_digest,
        "model_init_hash": model_digest,
        "effective_method_hash": method_digest,
    }
    input_key = canonical_hash(
        {
            "schema": "shared_data_inputs_v1",
            "dataset_fingerprint": data_digest,
            "split_hash": split_digest,
            "partition_hash": partition_digest,
            "partition_contract": {
                "algorithm": PARTITION_ALGORITHM,
                "label_policy": label_policy,
                "num_clients": num_clients,
                "beta": beta,
                "seed": partition_seed,
            },
        }
    )
    input_path = (
        Path(inputs_root).expanduser().resolve()
        / dataset_name.lower()
        / f"{input_key[:24]}.json"
    )
    payload = {
        "schema_version": MATERIALIZATION_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "num_nodes": int(data.num_nodes),
        "partition_contract": {
            "algorithm": PARTITION_ALGORITHM,
            "label_policy": label_policy,
            "num_clients": num_clients,
            "beta": beta,
            "seed": partition_seed,
        },
        "scientific_hashes": {
            "dataset_fingerprint": data_digest,
            "split_hash": split_digest,
            "partition_hash": partition_digest,
            "topology_hash": topology_digest,
        },
        "split_indices": indices,
        "partition_assignment": assignment,
    }
    _persist_input(input_path, payload)
    return MaterializedInputs(
        scientific_hashes=hashes,
        split_indices={key: list(value) for key, value in indices.items()},
        partition_assignment=[list(values) for values in assignment],
        dataset_name=dataset_name,
        num_nodes=int(data.num_nodes),
        input_dim=input_dim,
        num_classes=num_classes,
        input_path=input_path,
    )


def verify_loaded_data(data: Any, materialized: MaterializedInputs) -> dict[str, str]:
    if int(data.num_nodes) != materialized.num_nodes:
        raise RuntimeError("loaded dataset node count differs from materialized inputs")
    observed_dataset = dataset_fingerprint(data, materialized.dataset_name)
    if observed_dataset != materialized.scientific_hashes["dataset_fingerprint"]:
        raise RuntimeError("loaded dataset fingerprint differs from materialized inputs")
    apply_split_indices(data, materialized.split_indices)
    observed_split = split_hash(split_indices(data), int(data.num_nodes))
    if observed_split != materialized.scientific_hashes["split_hash"]:
        raise RuntimeError("applied split differs from materialized inputs")
    return {
        "dataset_fingerprint": observed_dataset,
        "split_hash": observed_split,
        "partition_hash": partition_hash(materialized.partition_assignment),
        "graph_hash": materialized.scientific_hashes["graph_hash"],
        "effective_method_hash": materialized.scientific_hashes["effective_method_hash"],
    }


__all__ = [
    "MaterializedInputs",
    "apply_split_indices",
    "dataset_fingerprint",
    "effective_method_hash",
    "graph_hash",
    "hash_model_state",
    "materialize_condition",
    "model_init_hash",
    "partition_hash",
    "split_hash",
    "split_indices",
    "topology_hash",
    "verify_loaded_data",
]
