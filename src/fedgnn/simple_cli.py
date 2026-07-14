"""Minimal one-config FedProp runner.

Usage::

    fedprop --config configs/simple/cora.yaml --output runs/cora_zero_hop

This path deliberately avoids Ray, W&B, studies, run IDs, and the run store.
It is the small reference path used for smoke tests and later parity checks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from src.fedgnn.data.loaders import load_dataset
from src.fedgnn.data.partitioning import partition_data
from src.fedgnn.fl.reference import run_reference
from src.fedgnn.methods import method_spec
from src.fedgnn.simple_results import ExperimentOutput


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
    config = dict(raw)
    dataset = config.get("dataset", config.get("dataset_name"))
    method = config.get("method", config.get("data_loading_option"))
    model = config.get("model", config.get("model_type", "GCN"))
    if not dataset:
        raise ValueError("simple config requires 'dataset'")
    if not method:
        raise ValueError("simple config requires 'method'")
    spec = method_spec(str(method))
    resolved_hop = 0 if spec.graph_family == "owned_only" else int(config.get("hop", 1))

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
            "num_rounds": int(config.get("num_rounds", config.get("rounds", 1))),
            "epochs": int(config.get("epochs", 1)),
            "hop": resolved_hop,
            "device": str(config.get("device", "cpu")),
            "aggregation": str(config.get("aggregation", "fedavg_weighted")),
            "evaluation_checkpoint": str(config.get("evaluation_checkpoint", "best_validation")),
            "partition_label_policy": str(config.get("partition_label_policy", "all_nodes")),
            "use_pe": _as_bool(config.get("use_pe", False)),
            "use_wandb": False,
            "wandb_mode": "disabled",
        }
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
        result = run_reference(
            data,
            clients,
            resolved,
            dataset_name=dataset_name,
            model_type=resolved["model_type"],
            device=device,
        )
        for row in result.get("rounds", []):
            output.append_metrics(
                _json_safe(
                    {
                        "round": row.get("round"),
                        "validation_loss": row.get("validation_loss"),
                        "validation_accuracy": row.get("validation_accuracy"),
                        "test_accuracy": row.get("test_accuracy"),
                    }
                )
            )
        record = {
            "status": "success",
            "error": None,
            "dataset": dataset_name,
            "method": resolved["method"],
            "model": resolved["model_type"],
            "seed_bundle": resolved["seed_bundle"],
            "metrics": _json_safe(result),
        }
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one FedProp experiment without Ray")
    parser.add_argument("--config", required=True, help="Scalar YAML experiment configuration")
    parser.add_argument("--output", required=True, help="Output directory for this run")
    args = parser.parse_args(argv)
    config = _load_yaml(args.config)
    record = run_experiment(config, args.output)
    print(json.dumps({"status": record["status"], "output": str(Path(args.output).resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
