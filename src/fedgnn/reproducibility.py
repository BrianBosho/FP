"""Small, dependency-light metadata helpers for local experiment outputs.

The helpers here intentionally use only the standard library and duck typing.
They do not import the experiment platform, Ray, W&B, or pandas. A caller may
pass a PyTorch model/Data object; CUDA peak memory is queried opportunistically
at collection time when PyTorch is already available.
"""

from __future__ import annotations

import subprocess
import time
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import resource
except ImportError:  # pragma: no cover - Windows does not expose getrusage.
    resource = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_state(repo: str | Path | None = None) -> dict[str, Any]:
    """Return the current commit and whether the repository has changes."""

    cwd = Path(repo) if repo is not None else _repo_root()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status)}


def _parameter_summary(model: Any) -> dict[str, int] | None:
    if model is None or not callable(getattr(model, "parameters", None)):
        return None
    try:
        parameters = list(model.parameters())
        return {
            "count": int(sum(int(parameter.numel()) for parameter in parameters)),
            "bytes": int(sum(int(parameter.numel()) * int(parameter.element_size()) for parameter in parameters)),
        }
    except (AttributeError, TypeError, ValueError):
        return None


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tensor_bytes(value: Any) -> tuple[str, list[int], bytes] | None:
    """Convert a tensor-like object to deterministic dtype/shape/raw bytes."""
    try:
        item = value.detach().cpu().contiguous() if hasattr(value, "detach") else value
        if hasattr(item, "numpy"):
            array = item.numpy()
            return str(getattr(item, "dtype", array.dtype)), list(array.shape), array.tobytes()
    except (AttributeError, TypeError, ValueError):
        return None
    return None


def _tensor_hash(value: Any) -> str | None:
    converted = _tensor_bytes(value)
    if converted is None:
        return None
    dtype, shape, raw = converted
    hasher = hashlib.sha256()
    hasher.update(json.dumps({"dtype": dtype, "shape": shape}, sort_keys=True).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(raw)
    return hasher.hexdigest()


def model_state_hash(model: Any) -> str | None:
    """Hash a model state dict without importing torch at module import time."""
    if model is None or not callable(getattr(model, "state_dict", None)):
        return None
    try:
        state = model.state_dict()
        payload = []
        for name in sorted(state):
            digest = _tensor_hash(state[name])
            if digest is None:
                return None
            payload.append((str(name), digest))
        return _json_hash({"schema": "model_state_v1", "state": payload})
    except (AttributeError, TypeError, ValueError):
        return None


def _length(value: Any) -> int | None:
    try:
        return int(len(value))
    except (TypeError, ValueError):
        return None


def _id_list(value: Any) -> list[int] | None:
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().reshape(-1).tolist()
        return sorted(int(item) for item in value)
    except (AttributeError, TypeError, ValueError):
        return None


def _mask_indices(data: Any, name: str) -> list[int] | None:
    mask = getattr(data, f"{name}_mask", None)
    if mask is None:
        return None
    try:
        if hasattr(mask, "detach"):
            mask = mask.detach().cpu().bool()
            return [int(index) for index in mask.nonzero(as_tuple=False).reshape(-1).tolist()]
        return [index for index, value in enumerate(mask) if bool(value)]
    except (AttributeError, TypeError, ValueError):
        return None


def _edge_pairs(data: Any) -> list[tuple[int, int]] | None:
    edge_index = getattr(data, "edge_index", None)
    try:
        if hasattr(edge_index, "detach"):
            values = edge_index.detach().cpu()
            return [(int(a), int(b)) for a, b in zip(values[0].tolist(), values[1].tolist())]
    except (AttributeError, TypeError, ValueError, IndexError):
        return None
    return None


# Above this many edges (full graph plus all clients) the JSON edge-list hash is
# replaced by a byte-level hash ("training_graph_v2_bytes"); small graphs keep the
# original schema so earlier pairing checks are unchanged.
_LARGE_GRAPH_EDGES = 5_000_000


def _edge_array(data: Any):
    """Edge index as a contiguous CPU int64 tensor of shape [2, E], or None."""
    edge_index = getattr(data, "edge_index", None)
    if edge_index is None or not hasattr(edge_index, "detach"):
        return None
    try:
        import torch
        values = edge_index.detach().cpu().to(torch.long).contiguous()
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    if values.dim() != 2 or values.shape[0] != 2:
        return None
    return values


def _large_graph_hash(config: Mapping[str, Any], full_data: Any, client_data: Sequence[Any]) -> str | None:
    full = _edge_array(full_data)
    if full is None:
        return None
    digest = hashlib.sha256()
    digest.update(_json_hash({
        "schema": "training_graph_v2_bytes",
        "method": config.get("method", config.get("data_loading_option")),
        "hop": config.get("hop"),
    }).encode())
    digest.update(full.numpy().tobytes())
    for client in client_data:
        for name in ("owned_global_ids", "communicate_global_ids"):
            ids = getattr(client, name, None)
            digest.update(b"|" + name.encode() + b"|")
            if ids is not None and hasattr(ids, "detach"):
                digest.update(ids.detach().cpu().long().contiguous().numpy().tobytes())
        edges = _edge_array(client)
        digest.update(b"|edges|")
        if edges is not None:
            digest.update(edges.numpy().tobytes())
    return digest.hexdigest()


def _scientific_hashes(
    config: Mapping[str, Any] | None,
    full_data: Any,
    client_data: Sequence[Any],
    model_init_hash: str | None,
) -> dict[str, str | None]:
    config = config or {}
    num_nodes = getattr(full_data, "num_nodes", None)
    split_payload = {
        "schema": "node_split_v1",
        "num_nodes": None if num_nodes is None else int(num_nodes),
        "splits": {name: _mask_indices(full_data, name) for name in ("train", "val", "test")},
    }
    split_hash = None if any(value is None for value in split_payload["splits"].values()) else _json_hash(split_payload)

    total_edges = 0
    for item in [full_data, *client_data]:
        edges = getattr(item, "edge_index", None)
        if edges is not None and getattr(edges, "shape", None) is not None and len(edges.shape) == 2:
            total_edges += int(edges.shape[1])
    if total_edges > _LARGE_GRAPH_EDGES:
        ownership_large = [_id_list(getattr(client, "owned_global_ids", None)) or [] for client in client_data]
        return {
            "split_hash": split_hash,
            "partition_hash": _json_hash({"schema": "client_partition_v1", "assignment": ownership_large}) if any(ownership_large) else None,
            "graph_hash": _large_graph_hash(config, full_data, client_data),
            "model_init_hash": model_init_hash,
        }

    ownership: list[list[int]] = []
    graph_clients: list[dict[str, Any]] = []
    for client in client_data:
        owned = _id_list(getattr(client, "owned_global_ids", None))
        if owned is None:
            # `mapping` is local for k-hop graphs, so it is not a valid global
            # partition assignment. Preserve the absence instead of hashing a
            # misleading substitute.
            owned = []
        communicated = _id_list(getattr(client, "communicate_global_ids", None)) or []
        ownership.append(owned)
        graph_clients.append({
            "owned": owned,
            "communicated": communicated,
            "edges": _edge_pairs(client),
        })
    partition_hash = _json_hash({"schema": "client_partition_v1", "assignment": ownership}) if any(ownership) else None
    full_edges = _edge_pairs(full_data)
    graph_hash = _json_hash({
        "schema": "training_graph_v1",
        "full_edges": full_edges,
        "clients": graph_clients,
        "method": config.get("method", config.get("data_loading_option")),
        "hop": config.get("hop"),
    }) if full_edges is not None else None
    return {
        "split_hash": split_hash,
        "partition_hash": partition_hash,
        "graph_hash": graph_hash,
        "model_init_hash": model_init_hash,
    }


def _data_summary(full_data: Any = None, client_data: Sequence[Any] | None = None) -> dict[str, Any]:
    clients = list(client_data or [])
    summary: dict[str, Any] = {"client_count": len(clients)}
    if full_data is not None:
        for field in ("num_nodes",):
            value = getattr(full_data, field, None)
            if value is not None:
                summary[field] = int(value)
        edge_index = getattr(full_data, "edge_index", None)
        if edge_index is not None and getattr(edge_index, "shape", None) is not None:
            summary["num_edges"] = int(edge_index.shape[1])
        features = getattr(full_data, "x", None)
        shape = getattr(features, "shape", None)
        if shape is not None and len(shape) >= 2:
            summary["feature_dim"] = int(shape[1])
            summary["feature_element_bytes"] = int(
                getattr(features, "element_size", lambda: 4)()
            )

    node_counts: list[int] = []
    edge_counts: list[int] = []
    train_counts: list[int] = []
    owned_counts: list[int] = []
    communicated_counts: list[int] = []
    remote_counts: list[int] = []
    boundary_edges: list[int] = []
    boundary_fractions: list[float] = []
    for client in clients:
        num_nodes = getattr(client, "num_nodes", None)
        if num_nodes is not None:
            node_counts.append(int(num_nodes))
        edge_index = getattr(client, "edge_index", None)
        if edge_index is not None and getattr(edge_index, "shape", None) is not None:
            edge_counts.append(int(edge_index.shape[1]))
        mask = getattr(client, "train_mask", None)
        try:
            train_counts.append(int(mask.sum())) if mask is not None else train_counts.append(0)
        except (AttributeError, TypeError, ValueError):
            train_counts.append(0)
        mapping = getattr(client, "mapping", None)
        owned_ids = _id_list(getattr(client, "owned_global_ids", None))
        communicate_ids = _id_list(getattr(client, "communicate_global_ids", None))
        mapped = len(owned_ids) if owned_ids is not None else _length(mapping)
        if mapped is not None:
            owned_counts.append(mapped)
        if communicate_ids is not None:
            communicated_counts.append(len(communicate_ids))
            remote_counts.append(max(0, len(communicate_ids) - (len(owned_ids) if owned_ids is not None else 0)))
        edges = _edge_array(client)
        if edges is not None and owned_ids is not None:
            import torch
            owned_local_ids = _id_list(getattr(client, "owned_local_ids", None)) or []
            if not owned_local_ids:
                # For the usual relabelled graph, owned nodes occupy the first
                # len(owned_global_ids) positions when no local IDs are stored.
                owned_local_ids = list(range(len(owned_ids)))
            size = int(max(int(edges.max()) + 1 if edges.numel() else 0, max(owned_local_ids, default=-1) + 1))
            owned_mask = torch.zeros(size, dtype=torch.bool)
            if owned_local_ids:
                owned_mask[torch.tensor(owned_local_ids, dtype=torch.long)] = True
            num_edges = int(edges.shape[1])
            boundary = int((owned_mask[edges[0]] != owned_mask[edges[1]]).sum()) if num_edges else 0
            boundary_edges.append(boundary)
            boundary_fractions.append(float(boundary / num_edges) if num_edges else 0.0)
    if node_counts:
        summary["client_node_counts"] = node_counts
        summary["client_sizes"] = node_counts
    if edge_counts:
        summary["client_edge_counts"] = edge_counts
    summary["client_train_counts"] = train_counts
    if owned_counts:
        summary["partition_owned_counts"] = owned_counts
        summary["owned_node_counts"] = owned_counts
    if communicated_counts:
        summary["communicated_node_counts"] = communicated_counts
    if remote_counts:
        summary["remote_node_counts"] = remote_counts
    if boundary_edges:
        summary["boundary_edge_counts"] = boundary_edges
        summary["boundary_edge_fractions"] = boundary_fractions
        summary["boundary_edges"] = int(sum(boundary_edges))
        total_edges = int(sum(edge_counts)) if edge_counts else 0
        summary["boundary_edge_fraction"] = float(sum(boundary_edges) / total_edges) if total_edges else 0.0
    if owned_counts and communicated_counts:
        summary["owned_nodes_total"] = int(sum(owned_counts))
        summary["communicated_nodes_total"] = int(sum(communicated_counts))
        summary["remote_nodes_total"] = int(sum(remote_counts))
    # Derive full-graph cross-client edges when owned global IDs are available.
    has_global_ownership = any(
        _id_list(getattr(client, "owned_global_ids", None)) is not None
        for client in clients
    )
    if full_data is not None and has_global_ownership:
        import torch
        full_edges = _edge_array(full_data)
        num_full_edges = int(full_edges.shape[1]) if full_edges is not None else 0
        owned_lists = [_id_list(getattr(client, "owned_global_ids", None)) or [] for client in clients]
        size = max(
            int(full_edges.max()) + 1 if num_full_edges else 0,
            max((max(ids) + 1 for ids in owned_lists if ids), default=0),
        )
        owner = torch.full((size,), -1, dtype=torch.long)
        for client_id, ids in enumerate(owned_lists):
            if ids:
                owner[torch.tensor(ids, dtype=torch.long)] = client_id
        if num_full_edges:
            src_owner = owner[full_edges[0]]
            dst_owner = owner[full_edges[1]]
            cross = int(((src_owner >= 0) & (dst_owner >= 0) & (src_owner != dst_owner)).sum())
        else:
            cross = 0
        summary["cross_client_edges"] = int(cross)
        summary["cross_client_edge_fraction"] = float(cross / num_full_edges) if num_full_edges else 0.0
    return summary


def _resource_summary() -> dict[str, int | None]:
    try:
        # Linux reports KiB; normalize to bytes for a portable result schema.
        cpu_bytes = None if resource is None else int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except (AttributeError, OSError, ValueError):
        cpu_bytes = None
    gpu_bytes = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_bytes = int(torch.cuda.max_memory_allocated())
    except (ImportError, AttributeError, RuntimeError):
        pass
    return {"peak_cpu_rss_bytes": cpu_bytes, "peak_gpu_memory_bytes": gpu_bytes}


def collect_reproducibility_metadata(
    *,
    config: Mapping[str, Any] | None = None,
    device: Any = None,
    model: Any = None,
    full_data: Any = None,
    client_data: Sequence[Any] | None = None,
    total_seconds: float | None = None,
    training_seconds: float | None = None,
    evaluation_seconds: float | None = None,
    model_init_hash: str | None = None,
    num_rounds: int | None = None,
    repo: str | Path | None = None,
) -> dict[str, Any]:
    """Collect JSON-safe metadata for a successful local experiment."""

    resolved_device = device
    if resolved_device is None and model is not None:
        try:
            resolved_device = next(model.parameters()).device
        except (AttributeError, StopIteration):
            resolved_device = None
    metadata: dict[str, Any] = {
        "git": git_state(repo),
        "device": None if resolved_device is None else str(resolved_device),
        "timing_seconds": {
            "total": None if total_seconds is None else float(total_seconds),
            "training": None if training_seconds is None else float(training_seconds),
            "evaluation": None if evaluation_seconds is None else float(evaluation_seconds),
        },
        "data": _data_summary(full_data, client_data),
        "scientific_hashes": _scientific_hashes(config, full_data, list(client_data or []), model_init_hash),
        "resources": _resource_summary(),
    }
    parameters = _parameter_summary(model)
    if parameters is not None:
        metadata["model"] = {"parameter_count": parameters["count"], "parameter_bytes": parameters["bytes"]}
        rounds = int(num_rounds if num_rounds is not None else (config or {}).get("num_rounds", (config or {}).get("rounds", 1)))
        clients = int(metadata["data"].get("client_count", 0))
        per_round = int(parameters["bytes"] * clients * 2)
        metadata["communication"] = {
            "model_update_bytes_per_round": per_round,
            "total_model_update_bytes": int(per_round * rounds),
            "formula": "2 * client_count * model_parameter_bytes per round",
        }
        feature_dim = int(metadata["data"].get("feature_dim", 0))
        feature_element_bytes = int(metadata["data"].get("feature_element_bytes", 0))
        communicated_nodes = int(metadata["data"].get("communicated_nodes_total", 0))
        feature_bytes = communicated_nodes * feature_dim * feature_element_bytes
        metadata["communication"].update({
            "feature_payload_bytes_per_round": feature_bytes,
            "total_feature_payload_bytes": int(feature_bytes * rounds),
            "feature_formula": "sum communicated nodes * feature_dim * element_size",
        })
    if config is not None:
        metadata["protocol"] = {
            "evaluation_checkpoint": config.get("evaluation_checkpoint", "best_validation"),
            "checkpoint_metric": config.get("checkpoint_metric", "validation_accuracy"),
            "checkpoint_surface": config.get("checkpoint_surface", "global_full_graph"),
        }
        metadata["config_seed_fields"] = {
            key: int(value) for key, value in config.items()
            if key.endswith("_seed") and isinstance(value, int) and not isinstance(value, bool)
        }
    return metadata


def monotonic_seconds() -> float:
    """Expose a monotonic clock for callers measuring phase durations."""

    return time.perf_counter()


__all__ = ["collect_reproducibility_metadata", "git_state", "model_state_hash", "monotonic_seconds"]
