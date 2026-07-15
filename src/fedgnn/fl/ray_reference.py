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
    _add_client_losses,
    _build_model,
    _metric_record,
    _masked_metrics,
    _prediction_pair,
    _require_complete_client_records,
    _summarize_client_records,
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
    capture_checkpoint: bool = False,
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
    checkpoint_surface = str(config.get("checkpoint_surface", "global_full_graph"))
    if checkpoint_surface not in {"global_full_graph", "client_macro"}:
        raise ValueError("checkpoint_surface must be global_full_graph or client_macro")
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
        client_records: list[dict[str, Any]] = []
        client_val_counts = [
            int(getattr(item, "val_mask").sum()) if getattr(item, "val_mask", None) is not None else 0
            for item in client_data
        ]

        for round_index in range(1, rounds + 1):
            started = time.perf_counter()
            train_results, _, _ = server.train_clients(round_index - 1)
            training_seconds += time.perf_counter() - started

            started = time.perf_counter()
            eval_model.load_state_dict(server.model.state_dict())
            val_loss, val_accuracy = _masked_metrics(eval_model, full, "val_mask")
            # train_clients has already applied FedAvg and dispatched the
            # aggregated parameters back to every actor. Actor call ordering
            # guarantees these evaluations observe the broadcast model.
            aggregated_results = server.evaluate_clients()
            local_records = [
                _metric_record(
                    client_id=index,
                    round_index=round_index,
                    model_surface="local_post_train",
                    split="validation",
                    loss=float(item[0]),
                    accuracy=float(item[1]),
                    n_samples=client_val_counts[index],
                )
                for index, item in enumerate(train_results)
            ]
            aggregated_records = [
                _metric_record(
                    client_id=index,
                    round_index=round_index,
                    model_surface="aggregated_global_post_fedavg",
                    split="validation",
                    loss=float(item[0]),
                    accuracy=float(item[1]),
                    n_samples=client_val_counts[index],
                )
                for index, item in enumerate(aggregated_results)
            ]
            _require_complete_client_records(
                aggregated_records,
                num_clients=num_clients,
                context=f"round {round_index} aggregated validation",
            )
            client_records.extend(local_records)
            client_records.extend(aggregated_records)
            client_summary = _summarize_client_records(aggregated_records)
            evaluation_seconds += time.perf_counter() - started
            if checkpoint_surface == "client_macro":
                candidate = (
                    client_summary["client_macro_loss"]
                    if checkpoint_metric == "validation_loss"
                    else client_summary["client_macro_accuracy"]
                )
            else:
                candidate = val_loss if checkpoint_metric == "validation_loss" else val_accuracy
            if candidate is None:
                raise ValueError(
                    f"checkpoint metric is undefined on {checkpoint_surface} validation surface"
                )
            improved = candidate < best_metric if checkpoint_metric == "validation_loss" else candidate > best_metric
            if improved:
                best_metric = candidate
                best_accuracy = (
                    float(client_summary["client_macro_accuracy"])
                    if checkpoint_surface == "client_macro"
                    else val_accuracy
                )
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
                    "client_macro_validation_loss": client_summary["client_macro_loss"],
                    "client_macro_validation_accuracy": client_summary["client_macro_accuracy"],
                    "client_micro_validation_loss": client_summary["client_micro_loss"],
                    "client_micro_validation_accuracy": client_summary["client_micro_accuracy"],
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
        final_client_records = []
        for index, item in enumerate(client_data):
            client = deepcopy(item).to(target)
            client_predictions[index] = _prediction_pair(eval_model, client, "test_mask")
            client_test_loss, client_test_accuracy = _masked_metrics(eval_model, client, "test_mask")
            test_mask = getattr(client, "test_mask", None)
            final_client_records.append(
                _metric_record(
                    client_id=index,
                    round_index=best_round if checkpoint == "best_validation" else rounds_executed,
                    model_surface="selected_global_checkpoint",
                    split="test",
                    loss=client_test_loss,
                    accuracy=client_test_accuracy,
                    n_samples=0 if test_mask is None else int(test_mask.sum()),
                )
            )
            del client
        client_records.extend(final_client_records)
        client_test_summary = _add_client_losses(
            summarize_client_predictions(client_predictions), final_client_records
        )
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
                "checkpoint_surface": checkpoint_surface,
                "client_execution": "ray",
                "optimizer_state_policy": str(config.get("optimizer_state_policy")),
            }
        )
        result = {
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
            "checkpoint_surface": checkpoint_surface,
            "best_round": best_round if checkpoint == "best_validation" else rounds_executed,
            "best_validation_accuracy": best_accuracy,
            "validation_loss": final_val_loss,
            "validation_accuracy": final_val_accuracy,
            "test_loss": final_test_loss,
            "test_accuracy": final_test_accuracy,
            "metadata": metadata,
            "evaluation": {
                "global_test": compute_classification_metrics(global_true, global_pred),
                "client_test": client_test_summary,
            },
            "rounds": round_rows,
            "client_metrics": client_records,
        }
        if capture_checkpoint:
            result["_checkpoint"] = {
                "state_dict": {
                    name: value.detach().cpu().clone()
                    for name, value in server.model.state_dict().items()
                },
                "metadata": {
                    "selected_round": best_round if checkpoint == "best_validation" else rounds_executed,
                    "rounds_executed": rounds_executed,
                    "evaluation_checkpoint": checkpoint,
                    "checkpoint_metric": checkpoint_metric,
                    "checkpoint_surface": checkpoint_surface,
                    "selected_metric_value": float(
                        best_metric if checkpoint == "best_validation" else candidate
                    ),
                    "model_state_hash": model_state_hash(server.model),
                },
            }
        return result
    finally:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        if ray_created_here:
            ray.shutdown()


__all__ = ["run_ray_reference"]
