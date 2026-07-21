"""Minimal one-config FedProp runner.

Usage::

    fedprop --config configs/simple/cora.yaml --output runs/cora_zero_hop

This path avoids W&B, studies, run IDs, and the run store. Multi-client runs
use Ray actors by default; ``client_execution: sequential`` remains available
as an explicit reference/debugging mode.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from src.fedgnn.data.loaders import load_dataset
from src.fedgnn.data.partitioning import partition_data
from src.fedgnn.data.propagation import resolve_effective_mode
from src.fedgnn.analysis.baselines import (
    harmonic_imputation,
    known_neighbor_mean,
    one_step_adjacency,
)
from src.fedgnn.fl.reference import run_reference
from src.fedgnn.methods import method_spec
from src.fedgnn.simple_results import ExperimentOutput


# This is intentionally a small, flat schema.  Sweep dimensions belong in a
# script which invokes this one-config path repeatedly; they are not valid
# values for one run.  Keep aliases here (rather than accepting arbitrary
# legacy config keys) so the simple interface remains auditable.
_SIMPLE_ALLOWED_KEYS = frozenset(
    {
        "dataset",
        "dataset_name",  # alias for dataset
        "method",
        "data_loading_option",  # alias for method
        "model",
        "model_type",  # alias for model
        "num_clients",
        "beta",
        "num_rounds",
        "rounds",  # alias for num_rounds
        "early_stopping_patience",
        "epochs",
        "lr",
        "optimizer",
        "decay",
        "weight_decay",  # alias for decay
        "momentum",
        "grad_clip_norm",
        "hop",
        "device",
        "feature_prop_device",
        "aggregation",
        "evaluation_checkpoint",
        "checkpoint_metric",
        "checkpoint_surface",
        "partition_label_policy",
        "fulltraining_flag",
        "use_pe",
        "pe_r",
        "pe_P",
        "rfp_qr_max_nodes",
        "normalize",
        "num_iterations",
        "feature_prop_tolerance",
        "feature_prop_relative_tolerance",
        "feature_prop_init_strategy",
        "fp_max_concurrent",
        "client_execution",
        "max_concurrent_clients",
        "client_num_gpus",
        "ray_num_gpus",
        "ray_include_dashboard",
        "ray_object_store_memory_bytes",
        "keep_data_on_gpu",
        "use_amp",
        "fuse_train_get_params",
        "require_all_clients",
        "optimizer_state_policy",
        "diffusion_t",
        "diffusion_backend",
        "chebyshev_t",
        "chebyshev_k",
        "appnp_alpha",
        "alpha",
        "force_chebyshev_for_large_graphs",
        "adaptive_t",
        "t_base",
        "reference_diameter",
        "webkb_split_index",
        "experiment_seed",
        "data_split_seed",
        "partition_seed",
        "model_init_seed",
        "client_training_seed",
        "dataloader_seed",
        "positional_encoding_seed",
        "seed_bundle",  # generated resolved-config field; also accepted as input
        "use_wandb",  # generated fixed-off field
        "wandb_mode",  # generated fixed-disabled field
        "model_architecture",
    }
)

_SIMPLE_SCALAR_KEYS = _SIMPLE_ALLOWED_KEYS - {"model_architecture"}
_SEED_BUNDLE_FIELDS = {
    "data_split",
    "partition",
    "model_init",
    "client_training",
    "dataloader",
    "positional_encoding",
}
_SEED_FIELD_BY_BUNDLE_FIELD = {
    "data_split": "data_split_seed",
    "partition": "partition_seed",
    "model_init": "model_init_seed",
    "client_training": "client_training_seed",
    "dataloader": "dataloader_seed",
    "positional_encoding": "positional_encoding_seed",
}


def _is_sequence_value(value: Any) -> bool:
    """Return whether a value represents a sweep/cartesian-product field."""
    return (
        isinstance(value, (Sequence, set, frozenset))
        and not isinstance(value, (str, bytes, bytearray))
    )


def _validate_simple_config(raw: Mapping[str, Any]) -> None:
    """Reject platform keys and sweep-shaped values before resolving defaults."""
    if not isinstance(raw, Mapping):
        raise ValueError("simple config must be a YAML mapping")

    unknown = sorted(set(raw) - _SIMPLE_ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            "unknown top-level key(s) for simple config: " + ", ".join(map(str, unknown))
        )

    for key, value in raw.items():
        if key in _SIMPLE_SCALAR_KEYS and key != "seed_bundle" and _is_sequence_value(value):
            raise ValueError(
                f"simple config field '{key}' must be scalar; lists/cartesian-product "
                "values belong in a sweep script"
            )
        if key == "seed_bundle":
            if not isinstance(value, Mapping):
                raise ValueError("simple config field 'seed_bundle' must be a mapping")
            unknown_seed_fields = sorted(set(value) - _SEED_BUNDLE_FIELDS)
            if unknown_seed_fields:
                raise ValueError(
                    "unknown seed_bundle field(s): " + ", ".join(map(str, unknown_seed_fields))
                )
            if any(_is_sequence_value(item) for item in value.values()):
                raise ValueError("seed_bundle values must be scalar")
        if key == "model_architecture":
            if not isinstance(value, Mapping):
                raise ValueError("simple config field 'model_architecture' must be a mapping")
            for architecture, params in value.items():
                if not isinstance(params, Mapping):
                    raise ValueError(
                        f"model_architecture.{architecture} must be a scalar-parameter mapping"
                    )
                if any(_is_sequence_value(item) for item in params.values()):
                    raise ValueError(
                        f"model_architecture.{architecture} contains a list/cartesian-product value"
                    )


def _coalesce_alias(config: Mapping[str, Any], canonical: str, *aliases: str) -> Any:
    """Resolve a canonical key and aliases, rejecting conflicting values."""
    present = [(key, config[key]) for key in (canonical, *aliases) if key in config]
    if not present:
        return None
    first_key, first_value = present[0]
    for key, value in present[1:]:
        if value != first_value:
            raise ValueError(
                f"conflicting simple config aliases: '{first_key}' and '{key}'"
            )
    return first_value


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return value


def _resolve_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    _validate_simple_config(raw)
    config = dict(raw)
    # A resolved config can be passed back to run_experiment (the CLI does
    # this when loading YAML).  Flatten an explicitly supplied/generated seed
    # bundle first, while rejecting disagreements with flat seed aliases.
    seed_bundle = config.get("seed_bundle")
    if seed_bundle is not None:
        for bundle_field, seed_field in _SEED_FIELD_BY_BUNDLE_FIELD.items():
            if bundle_field not in seed_bundle:
                continue
            bundle_value = seed_bundle[bundle_field]
            if seed_field in config and config[seed_field] != bundle_value:
                raise ValueError(
                    f"conflicting simple config aliases: '{seed_field}' and "
                    f"'seed_bundle.{bundle_field}'"
                )
            config.setdefault(seed_field, bundle_value)
    dataset = _coalesce_alias(config, "dataset", "dataset_name")
    method = _coalesce_alias(config, "method", "data_loading_option")
    model = _coalesce_alias(config, "model", "model_type")
    if model is None:
        model = "GCN"
    if not dataset:
        raise ValueError("simple config requires 'dataset'")
    if not method:
        raise ValueError("simple config requires 'method'")
    spec = method_spec(str(method))
    resolved_hop = 0 if spec.graph_family == "owned_only" else int(config.get("hop", 1))
    num_rounds = _coalesce_alias(config, "num_rounds", "rounds")
    if num_rounds is None:
        num_rounds = 1
    decay = _coalesce_alias(config, "decay", "weight_decay")
    if decay is None:
        decay = 0.0
    early_stopping_patience = config.get("early_stopping_patience")
    if early_stopping_patience is not None:
        if isinstance(early_stopping_patience, bool):
            raise ValueError("early_stopping_patience must be a positive integer")
        early_stopping_patience = int(early_stopping_patience)
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be a positive integer")
    diffusion_backend = str(config.get("diffusion_backend", "auto")).lower()
    if diffusion_backend not in {"auto", "taylor", "chebyshev"}:
        raise ValueError("diffusion_backend must be 'auto', 'taylor', or 'chebyshev'")

    config.update(
        {
            "dataset": str(dataset),
            "dataset_name": str(dataset),
            "method": str(method),
            "data_loading_option": str(method),
            "model": str(model),
            "model_type": str(model),
            "num_clients": int(config.get("num_clients", 1)),
            "beta": float(config.get("beta", 1.0)),
            "num_rounds": int(num_rounds),
            "epochs": int(config.get("epochs", 1)),
            "decay": float(decay),
            "diffusion_backend": diffusion_backend,
            "hop": resolved_hop,
            "device": str(config.get("device", "cpu")),
            "aggregation": str(config.get("aggregation", "fedavg_weighted")),
            "evaluation_checkpoint": str(config.get("evaluation_checkpoint", "best_validation")),
            "checkpoint_metric": str(
                config.get("checkpoint_metric", "validation_accuracy")
            ),
            "checkpoint_surface": str(
                config.get("checkpoint_surface", "global_full_graph")
            ),
            # The new paper path must not silently use validation/test labels
            # when constructing Dirichlet client assignments. Legacy callers
            # retain their explicit all_nodes configuration separately.
            "partition_label_policy": str(config.get("partition_label_policy", "train_only")),
            "use_pe": _as_bool(config.get("use_pe", False)),
            "use_wandb": False,
            "wandb_mode": "disabled",
            # The compact runner never changes the requested operator unless
            # the caller opts into the legacy safety substitution explicitly.
            "force_chebyshev_for_large_graphs": _as_bool(
                config.get("force_chebyshev_for_large_graphs", False)
            ),
        }
    )
    client_execution = str(
        config.get(
            "client_execution",
            "ray" if config["num_clients"] > 1 else "sequential",
        )
    ).lower()
    if client_execution not in {"ray", "sequential"}:
        raise ValueError("client_execution must be 'ray' or 'sequential'")
    optimizer_state_policy = str(
        config.get(
            "optimizer_state_policy",
            "per_round_reset",
        )
    )
    if optimizer_state_policy != "per_round_reset":
        raise ValueError(
            "the simple runner requires optimizer_state_policy='per_round_reset'"
        )
    max_concurrent = int(config.get("max_concurrent_clients", config["num_clients"]))
    if max_concurrent < 1 or max_concurrent > config["num_clients"]:
        raise ValueError("max_concurrent_clients must be between 1 and num_clients")
    config.update(
        {
            "client_execution": client_execution,
            "max_concurrent_clients": max_concurrent,
            "optimizer_state_policy": optimizer_state_policy,
            "require_all_clients": _as_bool(config.get("require_all_clients", True)),
        }
    )
    if early_stopping_patience is not None:
        config["early_stopping_patience"] = early_stopping_patience

    if config["checkpoint_metric"] not in {"validation_accuracy", "validation_loss"}:
        raise ValueError(
            "checkpoint_metric must be 'validation_accuracy' or 'validation_loss'"
        )
    if config["checkpoint_surface"] not in {"global_full_graph", "client_macro"}:
        raise ValueError(
            "checkpoint_surface must be 'global_full_graph' or 'client_macro'"
        )

    seed = config.get("experiment_seed", 0)
    for field in (
        "data_split_seed",
        "partition_seed",
        "model_init_seed",
        "client_training_seed",
        "dataloader_seed",
        "positional_encoding_seed",
    ):
        config.setdefault(field, seed)
    config["seed_bundle"] = {
        "data_split": config["data_split_seed"],
        "partition": config["partition_seed"],
        "model_init": config["model_init_seed"],
        "client_training": config["client_training_seed"],
        "dataloader": config["dataloader_seed"],
        "positional_encoding": config["positional_encoding_seed"],
    }
    return config


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("simple config must be a YAML mapping")
    return _resolve_config(raw)


def run_experiment(config: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Run one scalar experiment and write ``config.yaml``, metrics, and result."""
    resolved = _resolve_config(config)
    output = ExperimentOutput(output_dir, _json_safe(resolved))
    try:
        dataset_name = resolved["dataset_name"]
        spec = method_spec(resolved["method"])
        device = resolved["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        data, dataset = load_dataset(dataset_name, "cpu", config=resolved)

        # Canonical methods determine graph family and feature access. The
        # pure partition path does not create result directories or logs.
        hop = 0 if spec.graph_family == "owned_only" else int(resolved["hop"])
        clients, _initial, _assignment = partition_data(
            data,
            resolved["num_clients"],
            resolved["beta"],
            "cpu",
            hop=hop,
            use_feature_prop=spec.is_feature_propagation,
            full_data=spec.is_oracle,
            fulltraining_flag=bool(resolved.get("fulltraining_flag", False)),
            mode=spec.loader_key,
            config=resolved,
        )
        if spec.remote_imputation in {
            "known_neighbor_mean", "harmonic_exact", "one_step_adjacency"
        }:
            clients = _apply_analysis_baseline(clients, spec.remote_imputation)
        propagation_contract = None
        if spec.is_feature_propagation:
            requested = spec.loader_key
            effective = sorted(
                {
                    resolve_effective_mode(
                        requested,
                        int(client.num_nodes),
                        int(client.edge_index.shape[1]),
                        resolved,
                    )
                    for client in clients
                }
            )
            propagation_contract = {
                "requested_mode": requested,
                "effective_modes": effective,
                "diffusion_backend": resolved["diffusion_backend"],
                "operator_substitution_opt_in": bool(
                    resolved["diffusion_backend"] == "chebyshev"
                    or resolved["force_chebyshev_for_large_graphs"]
                ),
            }
        if resolved["client_execution"] == "ray":
            from src.fedgnn.fl.ray_reference import run_ray_reference

            result = run_ray_reference(
                data,
                clients,
                dataset,
                resolved,
                dataset_name=dataset_name,
                model_type=resolved["model_type"],
                device=device,
                capture_checkpoint=True,
            )
        else:
            result = run_reference(
                data,
                clients,
                resolved,
                dataset_name=dataset_name,
                model_type=resolved["model_type"],
                device=device,
                capture_checkpoint=True,
            )
        checkpoint = result.pop("_checkpoint")
        checkpoint_buffer = io.BytesIO()
        torch.save(
            {
                "state_dict": checkpoint["state_dict"],
                "metadata": checkpoint["metadata"],
            },
            checkpoint_buffer,
        )
        output.write_checkpoint(
            checkpoint_buffer.getvalue(), _json_safe(checkpoint["metadata"])
        )
        for row in result.get("rounds", []):
            output.append_metrics(
                _json_safe(
                    {
                        "round": row.get("round"),
                        "validation_loss": row.get("validation_loss"),
                        "validation_accuracy": row.get("validation_accuracy"),
                        "client_macro_validation_loss": row.get("client_macro_validation_loss"),
                        "client_macro_validation_accuracy": row.get("client_macro_validation_accuracy"),
                        "client_micro_validation_loss": row.get("client_micro_validation_loss"),
                        "client_micro_validation_accuracy": row.get("client_micro_validation_accuracy"),
                        # Test labels are touched only after checkpoint
                        # selection; per-round files contain validation only.
                    }
                )
            )
        for row in result.get("client_metrics", []):
            output.append_client_metrics(_json_safe(row))
        result_metadata = _json_safe(result.get("metadata", {}))
        # Keep execution semantics explicit for both backends.  Ray supplies
        # richer actor memory telemetry; the in-process path records the same
        # scheduling contract without inventing actor statistics.
        execution = result_metadata.setdefault("execution", {})
        execution.update({
            "backend": resolved["client_execution"],
            "client_execution": resolved["client_execution"],
            "num_clients": int(resolved["num_clients"]),
            "max_concurrent_clients": int(resolved["max_concurrent_clients"]),
            "all_clients_simultaneous": (
                resolved["client_execution"] == "ray"
                and int(resolved["max_concurrent_clients"]) == int(resolved["num_clients"])
            ),
        })
        record = {
            "status": "success",
            "error": None,
            "dataset": dataset_name,
            "method": resolved["method"],
            "model": resolved["model_type"],
            "seed_bundle": resolved["seed_bundle"],
            # Keep provenance and compute information easy to discover without
            # removing the complete reference-loop result under ``metrics``.
            "metadata": result_metadata,
            "metrics": _json_safe(result),
        }
        if propagation_contract is not None:
            record["propagation"] = propagation_contract
        output.finish(record)
        return record
    except Exception as exc:
        output.fail(
            str(exc),
            dataset=resolved.get("dataset"),
            method=resolved.get("method"),
            model=resolved.get("model"),
        )
        raise


def _apply_analysis_baseline(clients: list[Any], baseline: str) -> list[Any]:
    """Apply one reconstruction imputer to zero-filled client graphs.

    This is deliberately a small adapter around the pure analysis functions;
    it does not add a second training loop or alter the primary method
    registry.  Each client receives a private copy so callers can compare
    reconstruction conditions without mutating the zero-fill fixture.
    """
    functions = {
        "known_neighbor_mean": known_neighbor_mean,
        "harmonic_exact": harmonic_imputation,
        "one_step_adjacency": one_step_adjacency,
    }
    try:
        function = functions[baseline]
    except KeyError as exc:  # pragma: no cover - only internal callers
        raise ValueError(f"unknown analysis baseline: {baseline}") from exc
    outputs: list[Any] = []
    for client in clients:
        result = copy.deepcopy(client)
        owned_local_ids = getattr(result, "owned_local_ids", None)
        if owned_local_ids is None:
            raise ValueError("analysis baselines require owned_local_ids on each client graph")
        owned_mask = torch.zeros(result.num_nodes, dtype=torch.bool, device=result.x.device)
        owned_mask[owned_local_ids.to(result.x.device)] = True
        imputed = function(result.x, result.edge_index, owned_mask)
        if isinstance(imputed, tuple):
            imputed = imputed[0]
        result.x = imputed
        outputs.append(result)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one scalar FedProp experiment")
    parser.add_argument("--config", required=True, help="Scalar YAML experiment configuration")
    parser.add_argument("--output", required=True, help="Output directory for this run")
    args = parser.parse_args(argv)
    config = _load_yaml(args.config)
    record = run_experiment(config, args.output)
    print(json.dumps({"status": record["status"], "output": str(Path(args.output).resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
