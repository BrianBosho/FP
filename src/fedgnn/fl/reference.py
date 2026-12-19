"""Small, in-process federated training loop.

This module is deliberately independent of the production Ray runner.  It is
intended as a reference path for smoke tests, small experiments, and for
checking the scientific protocol without actors, W&B, or a run registry.

The caller supplies an already materialized full graph and a list of client
graphs.  Each round trains clients sequentially from the same global model,
aggregates their state dictionaries, evaluates the global graph, and restores
the best validation checkpoint when requested.
"""

from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from src.fedgnn.evaluation import compute_classification_metrics, summarize_client_predictions
from src.fedgnn.models import (
    GAT,
    GAT_Arxiv,
    GCN,
    GCN_arxiv,
    GraphSAGEProducts,
    MLP,
    PubmedGAT,
    SparseVanillaGNN,
    VanillaGNN,
    get_model_config,
)
from src.fedgnn.utils.rng import fork_global_rng, seed_all
from src.fedgnn.reproducibility import collect_reproducibility_metadata, model_state_hash


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _seed(config: Mapping[str, Any], field: str, default: int = 0) -> int:
    value = config.get(field)
    if value is None:
        value = config.get("experiment_seed", default)
    return int(value)


def _build_model(
    model_type: str,
    input_dim: int,
    num_classes: int,
    dataset_name: str,
    config: Mapping[str, Any],
) -> torch.nn.Module:
    """Build the small-loop model without importing the Ray runner."""

    model_type = str(model_type)
    params = get_model_config(config, model_type, dataset_name)
    hidden = int(params.get("hidden_dim", 16))
    layers = int(params.get("num_layers", 2))
    dropout = float(params.get("dropout", 0.5))
    normalization = str(params.get("normalization", "none"))

    if model_type == "GCN":
        if dataset_name == "ogbn-arxiv" and not params.get("use_unified_model", True):
            return GCN_arxiv(input_dim, hidden, num_classes, dropout, layers, normalization)
        if dataset_name == "ogbn-products":
            return GraphSAGEProducts(input_dim, hidden, num_classes, dropout, layers)
        return GCN(input_dim, hidden, num_classes, layers, dropout, normalization)
    if model_type == "GCN_arxiv":
        return GCN_arxiv(input_dim, hidden, num_classes, dropout, layers, normalization)
    if model_type == "GAT":
        heads = int(params.get("num_heads", 8))
        if dataset_name == "Pubmed":
            return PubmedGAT(input_dim, hidden, num_classes, heads, dropout, layers, normalization)
        return GAT(input_dim, hidden, num_classes, heads, dropout, layers, normalization)
    if model_type == "GAT_Arxiv":
        return GAT_Arxiv(
            input_dim=input_dim,
            hidden_dim=hidden,
            output_dim=num_classes,
            dropout=dropout,
            num_layers=layers,
            normalization=normalization,
            heads_hidden=int(params.get("heads_hidden", 4)),
            heads_out=int(params.get("heads_out", 6)),
        )
    if model_type == "MLP":
        return MLP(input_dim, hidden, num_classes)
    if model_type == "VanillaGNN":
        return VanillaGNN(input_dim, hidden, num_classes)
    if model_type == "SparseVanillaGNN":
        return SparseVanillaGNN(input_dim, hidden, num_classes)
    raise ValueError(f"Unsupported model type for reference loop: {model_type}")


def _forward(model: torch.nn.Module, data: Any) -> torch.Tensor:
    if isinstance(model, VanillaGNN):
        n = int(data.num_nodes)
        adjacency = torch.zeros((n, n), dtype=data.x.dtype, device=data.x.device)
        edge_index = data.edge_index
        adjacency[edge_index[0], edge_index[1]] = 1.0
        adjacency.fill_diagonal_(1.0)
        return model(data.x, adjacency)
    if isinstance(model, MLP):
        return model(data.x)
    edge_weight = getattr(data, "edge_weight", None)
    if edge_weight is not None:
        # Mechanism controls (analysis/controls.py) carry edge weights; only GCN takes them.
        if not isinstance(model, GCN):
            raise ValueError(f"edge-weighted client graphs need model GCN, got {type(model).__name__}")
        return model(data.x, data.edge_index, edge_weight.to(data.x.dtype),
                     prenormalized=bool(getattr(data, "gcn_prenormalized", False)))
    adj_t = getattr(data, "adj_t", None)
    if adj_t is not None:
        # sparse_adjacency: message passing by SpMM over a transposed SparseTensor
        # (same result as edge_index on a coalesced graph, far less memory).
        return model(data.x, adj_t)
    return model(data.x, data.edge_index)


def _masked_metrics(model: torch.nn.Module, data: Any, mask_name: str) -> tuple[float, float]:
    mask = getattr(data, mask_name, None)
    if mask is None:
        return float("nan"), float("nan")
    mask = mask.bool()
    if int(mask.sum()) == 0:
        return float("nan"), float("nan")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = _forward(model, data)
            loss = F.nll_loss(output[mask], data.y[mask])
            accuracy = (output[mask].argmax(dim=1) == data.y[mask]).float().mean()
    finally:
        if was_training:
            model.train()
    return float(loss.detach().cpu()), float(accuracy.detach().cpu())


def _metric_record(
    *,
    client_id: int,
    round_index: int,
    model_surface: str,
    split: str,
    loss: float,
    accuracy: float,
    n_samples: int,
) -> dict[str, Any]:
    """Return one explicit, JSON-friendly client evaluation record."""

    def finite_or_none(value: float) -> float | None:
        value = float(value)
        return value if math.isfinite(value) else None

    return {
        "client_id": int(client_id),
        "round": int(round_index),
        "model_surface": str(model_surface),
        "split": str(split),
        "loss": finite_or_none(loss),
        "accuracy": finite_or_none(accuracy),
        "n_samples": int(n_samples),
    }


def _evaluate_clients(
    model: torch.nn.Module,
    clients: Sequence[Any],
    *,
    mask_name: str,
    round_index: int,
    model_surface: str,
) -> list[dict[str, Any]]:
    """Evaluate one model on each client graph without pooling clients."""
    split = {"val_mask": "validation", "test_mask": "test"}.get(
        mask_name, mask_name.removesuffix("_mask")
    )
    records: list[dict[str, Any]] = []
    for client_id, data in enumerate(clients):
        mask = getattr(data, mask_name, None)
        n_samples = 0 if mask is None else int(mask.sum())
        loss, accuracy = _masked_metrics(model, data, mask_name)
        records.append(
            _metric_record(
                client_id=client_id,
                round_index=round_index,
                model_surface=model_surface,
                split=split,
                loss=loss,
                accuracy=accuracy,
                n_samples=n_samples,
            )
        )
    return records


def _summarize_client_records(records: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Compute equal-client macro and sample-weighted micro diagnostics."""
    nonempty = [row for row in records if row.get("n_samples", 0) and row.get("loss") is not None]
    if not nonempty:
        return {
            "client_macro_loss": None,
            "client_macro_accuracy": None,
            "client_micro_loss": None,
            "client_micro_accuracy": None,
        }
    total = sum(int(row["n_samples"]) for row in nonempty)
    return {
        "client_macro_loss": sum(float(row["loss"]) for row in nonempty) / len(nonempty),
        "client_macro_accuracy": sum(float(row["accuracy"]) for row in nonempty) / len(nonempty),
        "client_micro_loss": sum(float(row["loss"]) * int(row["n_samples"]) for row in nonempty) / total,
        "client_micro_accuracy": sum(float(row["accuracy"]) * int(row["n_samples"]) for row in nonempty) / total,
    }


def _require_complete_client_records(
    records: Sequence[Mapping[str, Any]],
    *,
    num_clients: int,
    context: str,
) -> None:
    """Fail when a client-macro surface is incomplete or non-finite."""

    expected_ids = set(range(num_clients))
    observed_ids = [int(row["client_id"]) for row in records]
    if len(records) != num_clients or set(observed_ids) != expected_ids:
        raise RuntimeError(
            f"{context}: expected exactly one record for clients "
            f"{sorted(expected_ids)}, got {observed_ids}"
        )
    invalid = [
        int(row["client_id"])
        for row in records
        if int(row.get("n_samples") or 0) <= 0
        or row.get("loss") is None
        or row.get("accuracy") is None
    ]
    if invalid:
        raise RuntimeError(
            f"{context}: client metrics are empty or non-finite for clients {invalid}"
        )


def _add_client_losses(
    summary: dict[str, Any], records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Attach per-client and aggregate losses to classification summaries."""
    by_client = {int(row["client_id"]): row.get("loss") for row in records}
    for row in summary.get("per_client_metrics", []):
        row["loss"] = by_client.get(int(row["client_id"]))
    aggregates = _summarize_client_records(records)
    summary["client_macro_loss"] = aggregates["client_macro_loss"]
    summary["client_micro_loss"] = aggregates["client_micro_loss"]
    return summary


def _prediction_pair(model: torch.nn.Module, data: Any, mask_name: str):
    """Return CPU labels/predictions for one evaluation surface."""
    mask = getattr(data, mask_name, None)
    if mask is None or int(mask.sum()) == 0:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = _forward(model, data)
            return data.y[mask].detach().cpu(), output[mask].argmax(dim=1).detach().cpu()
    finally:
        if was_training:
            model.train()


def _optimizer(model: torch.nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    name = str(config.get("optimizer", "Adam")).lower()
    lr = float(config.get("lr", 1e-2))
    decay = float(config.get("decay", config.get("weight_decay", 0.0)))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=decay,
            momentum=float(config.get("momentum", 0.0)),
        )
    raise ValueError(f"Unsupported optimizer for reference loop: {name}")


def _train_client(
    model: torch.nn.Module,
    data: Any,
    epochs: int,
    config: Mapping[str, Any],
    seed: int,
) -> dict[str, float | int]:
    train_mask = getattr(data, "train_mask", None)
    if train_mask is None or int(train_mask.sum()) == 0:
        raise ValueError("Each reference-loop client must have train_mask nodes")
    criterion = torch.nn.NLLLoss()
    optimizer = _optimizer(model, config)
    losses: list[float] = []
    with fork_global_rng():
        seed_all(seed)
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, data)
            loss = criterion(output[train_mask], data.y[train_mask])
            loss.backward()
            clip = config.get("grad_clip_norm", 1.0)
            if clip is not None and float(clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    val_loss, val_accuracy = _masked_metrics(model, data, "val_mask")
    return {
        "train_samples": int(train_mask.sum()),
        "train_loss": losses[-1],
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
    }


def _aggregate(global_model: torch.nn.Module, local_models: Sequence[torch.nn.Module], weights: Sequence[float]) -> None:
    if not local_models:
        raise ValueError("Cannot aggregate zero client models")
    with torch.no_grad():
        global_state = global_model.state_dict()
        local_states = [model.state_dict() for model in local_models]
        for name, target in global_state.items():
            values = [state[name].to(target.device) for state in local_states]
            if target.dtype.is_floating_point:
                target.copy_(sum(value * weight for value, weight in zip(values, weights)))
            else:
                target.copy_(values[0])
        global_model.load_state_dict(global_state)


def run_reference(
    full_data: Any,
    client_data: Sequence[Any],
    config: Mapping[str, Any],
    *,
    dataset_name: str = "Cora",
    model_type: str | None = None,
    device: str | torch.device = "cpu",
    capture_checkpoint: bool = False,
) -> dict[str, Any]:
    """Run a deterministic, sequential FedAvg experiment in one process.

    ``full_data`` and ``client_data`` must already contain features, labels,
    edges, and train/validation/test masks.  The inputs are copied to the
    requested device; callers' Data objects are not modified.
    """

    if not client_data:
        raise ValueError("client_data must contain at least one client graph")
    rounds = _as_int(config.get("num_rounds", config.get("rounds", 1)), "num_rounds")
    epochs = _as_int(config.get("epochs", 1), "epochs")
    if rounds < 1 or epochs < 1:
        raise ValueError("num_rounds and epochs must be positive")
    aggregation = str(config.get("aggregation", "fedavg_weighted")).lower()
    if aggregation not in {"mean", "fedavg_weighted"}:
        raise ValueError("aggregation must be 'mean' or 'fedavg_weighted'")
    checkpoint = str(config.get("evaluation_checkpoint", "best_validation"))
    if checkpoint not in {"best_validation", "terminal"}:
        raise ValueError("evaluation_checkpoint must be 'best_validation' or 'terminal'")
    checkpoint_metric = str(config.get("checkpoint_metric", "validation_accuracy"))
    if checkpoint_metric not in {"validation_accuracy", "validation_loss"}:
        raise ValueError(
            "checkpoint_metric must be 'validation_accuracy' or 'validation_loss'"
        )
    checkpoint_surface = str(config.get("checkpoint_surface", "global_full_graph"))
    if checkpoint_surface not in {"global_full_graph", "client_macro"}:
        raise ValueError(
            "checkpoint_surface must be 'global_full_graph' or 'client_macro'"
        )
    patience_value = config.get("early_stopping_patience")
    if patience_value is None:
        early_stopping_patience = None
    else:
        if isinstance(patience_value, bool):
            raise ValueError("early_stopping_patience must be a positive integer")
        early_stopping_patience = _as_int(
            patience_value, "early_stopping_patience"
        )
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be a positive integer")

    run_started = time.perf_counter()
    target = torch.device(device)
    full = deepcopy(full_data).to(target)
    clients = [deepcopy(item).to(target) for item in client_data]
    full_val_mask = getattr(full, "val_mask", None)
    if full_val_mask is None or int(full_val_mask.sum()) == 0:
        raise ValueError("full_data must have a non-empty val_mask for checkpoint selection")
    input_dim = int(full.x.size(1))
    num_classes = int(full.y.max().item()) + 1
    chosen_model_type = str(model_type or config.get("model_type", "GCN"))
    init_seed = _seed(config, "model_init_seed")
    with fork_global_rng():
        seed_all(init_seed)
        global_model = _build_model(chosen_model_type, input_dim, num_classes, dataset_name, config).to(target)
    initial_model_hash = model_state_hash(global_model)

    rounds_metrics: list[dict[str, Any]] = []
    client_records: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_accuracy = float("-inf")
    best_metric = float("inf") if checkpoint_metric == "validation_loss" else float("-inf")
    best_round = 0
    base_training_seed = _seed(config, "client_training_seed")
    training_seconds = 0.0
    evaluation_seconds = 0.0
    rounds_without_improvement = 0
    stopped_early = False

    for round_index in range(1, rounds + 1):
        training_started = time.perf_counter()
        local_models: list[torch.nn.Module] = []
        client_metrics: list[dict[str, float | int]] = []
        sample_counts: list[int] = []
        for client_index, data in enumerate(clients):
            local = deepcopy(global_model).to(target)
            local.load_state_dict(global_model.state_dict())
            client_seed = base_training_seed + (round_index * 1_000_003) + client_index
            metrics = _train_client(local, data, epochs, config, client_seed)
            local_models.append(local)
            client_metrics.append(metrics)
            sample_counts.append(int(metrics["train_samples"]))
            val_mask = getattr(data, "val_mask", None)
            client_records.append(
                _metric_record(
                    client_id=client_index,
                    round_index=round_index,
                    model_surface="local_post_train",
                    split="validation",
                    loss=float(metrics["validation_loss"]),
                    accuracy=float(metrics["validation_accuracy"]),
                    n_samples=0 if val_mask is None else int(val_mask.sum()),
                )
            )

        if aggregation == "fedavg_weighted" and sum(sample_counts) > 0:
            total = float(sum(sample_counts))
            weights = [count / total for count in sample_counts]
        else:
            weights = [1.0 / len(local_models)] * len(local_models)
        _aggregate(global_model, local_models, weights)
        training_seconds += time.perf_counter() - training_started
        evaluation_started = time.perf_counter()
        val_loss, val_accuracy = _masked_metrics(global_model, full, "val_mask")
        aggregated_client_records = _evaluate_clients(
            global_model,
            clients,
            mask_name="val_mask",
            round_index=round_index,
            model_surface="aggregated_global_post_fedavg",
        )
        _require_complete_client_records(
            aggregated_client_records,
            num_clients=len(clients),
            context=f"round {round_index} aggregated validation",
        )
        client_records.extend(aggregated_client_records)
        client_summary = _summarize_client_records(aggregated_client_records)
        evaluation_seconds += time.perf_counter() - evaluation_started
        round_metrics = {
            "round": round_index,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "client_macro_validation_loss": client_summary["client_macro_loss"],
            "client_macro_validation_accuracy": client_summary["client_macro_accuracy"],
            "client_micro_validation_loss": client_summary["client_micro_loss"],
            "client_micro_validation_accuracy": client_summary["client_micro_accuracy"],
            "client_validation_loss": [m["validation_loss"] for m in client_metrics],
            "client_validation_accuracy": [m["validation_accuracy"] for m in client_metrics],
            "client_train_samples": sample_counts,
        }
        if checkpoint_surface == "client_macro":
            candidate_metric = (
                client_summary["client_macro_loss"]
                if checkpoint_metric == "validation_loss"
                else client_summary["client_macro_accuracy"]
            )
        else:
            candidate_metric = val_loss if checkpoint_metric == "validation_loss" else val_accuracy
        if candidate_metric is None:
            raise ValueError(
                f"checkpoint metric is undefined on {checkpoint_surface} validation surface"
            )
        is_better = (
            candidate_metric < best_metric
            if checkpoint_metric == "validation_loss"
            else candidate_metric > best_metric
        )
        if is_better:
            best_metric = candidate_metric
            best_accuracy = (
                float(client_summary["client_macro_accuracy"])
                if checkpoint_surface == "client_macro"
                else val_accuracy
            )
            best_round = round_index
            best_state = {name: value.detach().cpu().clone() for name, value in global_model.state_dict().items()}
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1
        round_metrics["is_best_checkpoint"] = is_better
        round_metrics["rounds_without_improvement"] = rounds_without_improvement
        rounds_metrics.append(round_metrics)
        if (
            early_stopping_patience is not None
            and rounds_without_improvement >= early_stopping_patience
        ):
            stopped_early = True
            break

    rounds_executed = len(rounds_metrics)

    if checkpoint == "best_validation" and best_state is not None:
        global_model.load_state_dict(best_state)
    evaluation_started = time.perf_counter()
    final_val_loss, final_val_accuracy = _masked_metrics(global_model, full, "val_mask")
    final_test_loss, final_test_accuracy = _masked_metrics(global_model, full, "test_mask")
    global_true, global_pred = _prediction_pair(global_model, full, "test_mask")
    client_predictions = {
        index: _prediction_pair(global_model, data, "test_mask")
        for index, data in enumerate(clients)
    }
    final_client_records = _evaluate_clients(
        global_model,
        clients,
        mask_name="test_mask",
        round_index=best_round if checkpoint == "best_validation" else rounds_executed,
        model_surface="selected_global_checkpoint",
    )
    client_records.extend(final_client_records)
    client_test_summary = _add_client_losses(
        summarize_client_predictions(client_predictions), final_client_records
    )
    evaluation_seconds += time.perf_counter() - evaluation_started
    metadata = collect_reproducibility_metadata(
        config=config,
        device=target,
        model=global_model,
        full_data=full,
        client_data=clients,
        total_seconds=time.perf_counter() - run_started,
        training_seconds=training_seconds,
        evaluation_seconds=evaluation_seconds,
        model_init_hash=initial_model_hash,
        num_rounds=rounds_executed,
    )
    metadata["protocol"].update({
        "rounds_requested": rounds,
        "rounds_executed": rounds_executed,
        "early_stopping_patience": early_stopping_patience,
        "stopped_early": stopped_early,
        "checkpoint_surface": checkpoint_surface,
    })
    result = {
        "model_type": chosen_model_type,
        "dataset": dataset_name,
        "num_clients": len(clients),
        "num_rounds": rounds,
        "rounds_requested": rounds,
        "rounds_executed": rounds_executed,
        "early_stopping_patience": early_stopping_patience,
        "stopped_early": stopped_early,
        "epochs": epochs,
        "aggregation": aggregation,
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
        "rounds": rounds_metrics,
        "client_metrics": client_records,
    }
    if capture_checkpoint:
        result["_checkpoint"] = {
            "state_dict": {
                name: value.detach().cpu().clone()
                for name, value in global_model.state_dict().items()
            },
            "metadata": {
                "selected_round": best_round if checkpoint == "best_validation" else rounds_executed,
                "rounds_executed": rounds_executed,
                "evaluation_checkpoint": checkpoint,
                "checkpoint_metric": checkpoint_metric,
                "checkpoint_surface": checkpoint_surface,
                "selected_metric_value": float(
                    best_metric if checkpoint == "best_validation" else candidate_metric
                ),
                "model_state_hash": model_state_hash(global_model),
            },
        }
    return result


run_reference_experiment = run_reference


__all__ = ["run_reference", "run_reference_experiment"]
