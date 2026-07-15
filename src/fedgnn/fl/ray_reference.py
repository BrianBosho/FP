"""Ray-backed execution for the small one-config experiment interface.

The experiment driver remains deliberately small: data materialisation happens
in :mod:`src.fedgnn.simple_cli`, while this module only executes one already
materialised federated condition.  Ten Ray actors train the ten client models
at the same time unless ``max_concurrent_clients`` records an explicit,
memory-safe dataset exception.
"""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral
import time
from typing import Any, Mapping, Sequence

import torch

from src.fedgnn.evaluation import compute_classification_metrics, summarize_client_predictions
from src.fedgnn.fl.reference import (
    _build_model,
    _masked_metrics,
    _prediction_pair,
)
from src.fedgnn.reproducibility import collect_reproducibility_metadata, model_state_hash
from src.fedgnn.utils.rng import fork_global_rng, seed_all


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _seed(config: Mapping[str, Any], field: str) -> int:
    value = config.get(field, config.get("experiment_seed", 0))
    return int(value)


def run_ray_reference(
    full_data: Any,
    client_data: Sequence[Any],
    dataset: Any,
    config: Mapping[str, Any],
    *,
    dataset_name: str,
    model_type: str,
    device: str | torch.device,
) -> dict[str, Any]:
    """Run one federated condition with concurrent, persistent Ray clients."""

    # Importing Ray and the actor implementation only at this execution
    # boundary keeps ``import src.fedgnn.simple_cli`` dependency-light.
    import ray

    from src.fedgnn.fl.client import FLClient
    from src.fedgnn.fl.server import Server

    if not client_data:
        raise ValueError("client_data must contain at least one client graph")
    rounds = _positive_int(config.get("num_rounds", 1), "num_rounds")
    epochs = _positive_int(config.get("epochs", 1), "epochs")
    num_clients = len(client_data)
    max_concurrent = _positive_int(
        config.get("max_concurrent_clients", num_clients),
        "max_concurrent_clients",
    )
    if max_concurrent > num_clients:
        raise ValueError("max_concurrent_clients cannot exceed num_clients")
    checkpoint = str(config.get("evaluation_checkpoint", "best_validation"))
    if checkpoint not in {"best_validation", "terminal"}:
        raise ValueError("evaluation_checkpoint must be 'best_validation' or 'terminal'")
    checkpoint_metric = str(config.get("checkpoint_metric", "validation_accuracy"))
    if checkpoint_metric not in {"validation_accuracy", "validation_loss"}:
        raise ValueError("checkpoint_metric must be validation_accuracy or validation_loss")
    patience_value = config.get("early_stopping_patience")
    patience = None if patience_value is None else _positive_int(
        patience_value, "early_stopping_patience"
    )
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA execution requested but torch.cuda.is_available() is false")

    ray_created_here = False
    actors: list[Any] = []
    run_started = time.perf_counter()
    training_seconds = 0.0
    evaluation_seconds = 0.0
    try:
        if not ray.is_initialized():
            ray.init(
                num_gpus=float(config.get("ray_num_gpus", torch.cuda.device_count() if target.type == "cuda" else 0)),
                include_dashboard=bool(config.get("ray_include_dashboard", False)),
                object_store_memory=int(config.get("ray_object_store_memory_bytes", 2 * 1024**3)),
                ignore_reinit_error=True,
            )
            ray_created_here = True

        input_dim = int(full_data.x.size(1))
        num_classes = int(full_data.y.max().item()) + 1
        with fork_global_rng():
            seed_all(_seed(config, "model_init_seed"))
            global_model = _build_model(
                model_type, input_dim, num_classes, dataset_name, config
            ).cpu()
        initial_model_hash = model_state_hash(global_model)

        client_num_gpus = float(
            config.get(
                "client_num_gpus",
                (1.0 / num_clients) if target.type == "cuda" else 0.0,
            )
        )
        if target.type == "cuda" and client_num_gpus <= 0:
            raise ValueError("CUDA Ray clients require client_num_gpus > 0")
        actor_class = FLClient.options(num_gpus=client_num_gpus)
        actors = [
            actor_class.remote(item, dataset, index, dict(config), str(target), model_type)
            for index, item in enumerate(client_data)
        ]
        # Force actor construction and capture the actual CUDA visibility before
        # round one. A placement or CUDA failure must fail the scalar condition.
        initial_memory = ray.get([actor.get_memory_stats.remote() for actor in actors])
        server = Server(actors, global_model, "cpu", dict(config))

        full = deepcopy(full_data).to(target)
        eval_model = deepcopy(global_model).to(target)
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf") if checkpoint_metric == "validation_loss" else float("-inf")
        best_accuracy = float("-inf")
        best_round = 0
        rounds_without_improvement = 0
        stopped_early = False
        round_rows: list[dict[str, Any]] = []

        for round_index in range(1, rounds + 1):
            started = time.perf_counter()
            train_results, _, _ = server.train_clients(round_index - 1)
            training_seconds += time.perf_counter() - started

            started = time.perf_counter()
            eval_model.load_state_dict(server.model.state_dict())
            val_loss, val_accuracy = _masked_metrics(eval_model, full, "val_mask")
            evaluation_seconds += time.perf_counter() - started
            candidate = val_loss if checkpoint_metric == "validation_loss" else val_accuracy
            improved = candidate < best_metric if checkpoint_metric == "validation_loss" else candidate > best_metric
            if improved:
                best_metric = candidate
                best_accuracy = val_accuracy
                best_round = round_index
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in server.model.state_dict().items()
                }
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            round_rows.append(
                {
                    "round": round_index,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "client_validation_loss": [float(item[0]) for item in train_results],
                    "client_validation_accuracy": [float(item[1]) for item in train_results],
                    "client_train_samples": [
                        int(getattr(item, "train_mask").sum()) for item in client_data
                    ],
                    "is_best_checkpoint": improved,
                    "rounds_without_improvement": rounds_without_improvement,
                }
            )
            if patience is not None and rounds_without_improvement >= patience:
                stopped_early = True
                break

        rounds_executed = len(round_rows)
        if checkpoint == "best_validation" and best_state is not None:
            server.model.load_state_dict(best_state)
        eval_model.load_state_dict(server.model.state_dict())

        started = time.perf_counter()
        final_val_loss, final_val_accuracy = _masked_metrics(eval_model, full, "val_mask")
        final_test_loss, final_test_accuracy = _masked_metrics(eval_model, full, "test_mask")
        global_true, global_pred = _prediction_pair(eval_model, full, "test_mask")
        client_predictions = {}
        for index, item in enumerate(client_data):
            client = deepcopy(item).to(target)
            client_predictions[index] = _prediction_pair(eval_model, client, "test_mask")
            del client
        evaluation_seconds += time.perf_counter() - started

        final_memory = ray.get([actor.get_memory_stats.remote() for actor in actors])
        metadata = collect_reproducibility_metadata(
            config=config,
            device=target,
            model=eval_model,
            full_data=full_data,
            client_data=client_data,
            total_seconds=time.perf_counter() - run_started,
            training_seconds=training_seconds,
            evaluation_seconds=evaluation_seconds,
            model_init_hash=initial_model_hash,
            num_rounds=rounds_executed,
        )
        metadata["execution"] = {
            "backend": "ray",
            "num_clients": num_clients,
            "max_concurrent_clients": max_concurrent,
            "all_clients_simultaneous": max_concurrent == num_clients,
            "client_num_gpus": client_num_gpus,
            "ray_num_gpus": float(config.get("ray_num_gpus", 1 if target.type == "cuda" else 0)),
            "optimizer_state_policy": str(config.get("optimizer_state_policy")),
            "require_all_clients": bool(config.get("require_all_clients", False)),
            "actor_memory_initial": initial_memory,
            "actor_memory_final": final_memory,
        }
        metadata["protocol"].update(
            {
                "rounds_requested": rounds,
                "rounds_executed": rounds_executed,
                "early_stopping_patience": patience,
                "stopped_early": stopped_early,
                "client_execution": "ray",
                "optimizer_state_policy": str(config.get("optimizer_state_policy")),
            }
        )
        return {
            "model_type": model_type,
            "dataset": dataset_name,
            "num_clients": num_clients,
            "num_rounds": rounds,
            "rounds_requested": rounds,
            "rounds_executed": rounds_executed,
            "early_stopping_patience": patience,
            "stopped_early": stopped_early,
            "epochs": epochs,
            "aggregation": str(config.get("aggregation", "fedavg_weighted")),
            "evaluation_checkpoint": checkpoint,
            "checkpoint_metric": checkpoint_metric,
            "best_round": best_round if checkpoint == "best_validation" else rounds_executed,
            "best_validation_accuracy": best_accuracy,
            "validation_loss": final_val_loss,
            "validation_accuracy": final_val_accuracy,
            "test_loss": final_test_loss,
            "test_accuracy": final_test_accuracy,
            "metadata": metadata,
            "evaluation": {
                "global_test": compute_classification_metrics(global_true, global_pred),
                "client_test": summarize_client_predictions(client_predictions),
            },
            "rounds": round_rows,
        }
    finally:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        if ray_created_here:
            ray.shutdown()


__all__ = ["run_ray_reference"]
