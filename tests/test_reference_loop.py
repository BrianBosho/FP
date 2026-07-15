"""Focused tests for the Ray-free reference federated loop."""

from __future__ import annotations

import torch
from torch_geometric.data import Data

import src.fedgnn.fl.reference as reference
from src.fedgnn.fl.reference import _require_complete_client_records, run_reference


def _graphs() -> tuple[Data, list[Data]]:
    torch.manual_seed(17)
    x = torch.randn(8, 3)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    edges = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7],
         [1, 0, 2, 1, 3, 2, 5, 4, 6, 5, 7, 6]],
        dtype=torch.long,
    )
    full = Data(
        x=x,
        y=y,
        edge_index=edges,
        train_mask=torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
        val_mask=torch.tensor([0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.bool),
        test_mask=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool),
    )
    clients = []
    for start in (0, 4):
        local = Data(
            x=x[start : start + 4].clone(),
            y=y[start : start + 4].clone(),
            edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
            train_mask=torch.tensor([1, 1, 1, 1], dtype=torch.bool),
            val_mask=torch.tensor([0, 0, 1, 1], dtype=torch.bool),
            test_mask=torch.tensor([0, 0, 0, 0], dtype=torch.bool),
        )
        clients.append(local)
    return full, clients


def _config(**overrides):
    config = {
        "model_type": "GCN",
        "model_architecture": {
            "default": {"hidden_dim": 4, "num_layers": 2, "dropout": 0.0, "normalization": "none"}
        },
        "optimizer": "SGD",
        "lr": 0.05,
        "decay": 0.0,
        "epochs": 1,
        "num_rounds": 2,
        "aggregation": "fedavg_weighted",
        "evaluation_checkpoint": "best_validation",
        "model_init_seed": 11,
        "client_training_seed": 29,
    }
    config.update(overrides)
    return config


def test_reference_loop_returns_plain_metrics_and_checkpoint():
    full, clients = _graphs()
    result = run_reference(full, clients, _config())
    assert result["num_clients"] == 2
    assert result["num_rounds"] == 2
    assert result["aggregation"] == "fedavg_weighted"
    assert result["best_round"] in {1, 2}
    assert len(result["rounds"]) == 2
    assert isinstance(result["test_accuracy"], float)
    assert all(isinstance(row["round"], int) for row in result["rounds"])
    assert result["metadata"]["device"] == "cpu"
    assert result["metadata"]["data"]["client_count"] == 2
    assert result["metadata"]["model"]["parameter_count"] > 0
    assert result["metadata"]["timing_seconds"]["total"] >= 0.0
    assert len(result["metadata"]["scientific_hashes"]["model_init_hash"]) == 64
    assert result["metadata"]["communication"]["total_model_update_bytes"] > 0


def test_client_macro_rejects_missing_or_nonfinite_client_metrics():
    valid = [
        {"client_id": 0, "n_samples": 5, "loss": 0.4, "accuracy": 0.8},
        {"client_id": 1, "n_samples": 6, "loss": 0.5, "accuracy": 0.7},
    ]
    _require_complete_client_records(valid, num_clients=2, context="validation")

    invalid = [dict(valid[0]), {**valid[1], "loss": None}]
    try:
        _require_complete_client_records(invalid, num_clients=2, context="validation")
    except RuntimeError as exc:
        assert "client metrics are empty or non-finite" in str(exc)
    else:
        raise AssertionError("non-finite client metric should fail the condition")


def test_reference_loop_is_reproducible_and_does_not_mutate_inputs():
    full, clients = _graphs()
    original_x = full.x.clone()
    first = run_reference(full, clients, _config())
    second = run_reference(full, clients, _config())
    # Wall-clock metadata is expected to differ slightly; scientific outputs
    # and the immutable git/device/data fields must remain identical.
    assert {key: value for key, value in first.items() if key != "metadata"} == {
        key: value for key, value in second.items() if key != "metadata"
    }
    assert first["metadata"]["git"] == second["metadata"]["git"]
    assert first["metadata"]["device"] == second["metadata"]["device"]
    assert first["metadata"]["model"] == second["metadata"]["model"]
    assert first["metadata"]["data"] == second["metadata"]["data"]
    assert first["metadata"]["scientific_hashes"] == second["metadata"]["scientific_hashes"]
    assert torch.equal(full.x, original_x)


def test_best_checkpoint_metrics_use_eval_mode_with_dropout():
    full, clients = _graphs()
    result = run_reference(full, clients, _config(model_architecture={
        "default": {"hidden_dim": 4, "num_layers": 2, "dropout": 0.5, "normalization": "none"}
    }))
    assert result["validation_accuracy"] == result["best_validation_accuracy"]
    assert result["validation_accuracy"] == result["rounds"][result["best_round"] - 1]["validation_accuracy"]


def test_reference_loop_accepts_mean_aggregation():
    full, clients = _graphs()
    result = run_reference(full, clients, _config(aggregation="mean", evaluation_checkpoint="terminal"))
    assert result["aggregation"] == "mean"
    assert result["best_round"] == 2


def test_reference_loop_records_explicit_checkpoint_metric():
    full, clients = _graphs()
    result = run_reference(
        full,
        clients,
        _config(checkpoint_metric="validation_loss"),
    )
    assert result["checkpoint_metric"] == "validation_loss"
    assert result["metadata"]["protocol"]["checkpoint_metric"] == "validation_loss"


def test_reference_loop_early_stops_and_records_executed_rounds():
    full, clients = _graphs()
    result = run_reference(
        full,
        clients,
        _config(
            num_rounds=10,
            lr=0.0,
            checkpoint_metric="validation_loss",
            early_stopping_patience=2,
        ),
    )
    assert result["rounds_requested"] == 10
    assert result["rounds_executed"] == 3
    assert result["stopped_early"] is True
    assert result["best_round"] == 1
    assert len(result["rounds"]) == 3
    assert result["metadata"]["protocol"]["rounds_executed"] == 3
    per_round = result["metadata"]["communication"]["model_update_bytes_per_round"]
    assert result["metadata"]["communication"]["total_model_update_bytes"] == 3 * per_round


def test_reference_loop_rejects_invalid_early_stopping_patience():
    full, clients = _graphs()
    try:
        run_reference(full, clients, _config(early_stopping_patience=0))
    except ValueError as exc:
        assert "early_stopping_patience" in str(exc)
    else:
        raise AssertionError("non-positive early-stopping patience should fail loudly")


def test_reference_loop_rejects_unknown_checkpoint_metric():
    full, clients = _graphs()
    try:
        run_reference(full, clients, _config(checkpoint_metric="test_accuracy"))
    except ValueError as exc:
        assert "checkpoint_metric" in str(exc)
    else:
        raise AssertionError("unknown checkpoint metric should fail loudly")


def test_reference_loop_rejects_unknown_protocol_values():
    full, clients = _graphs()
    try:
        run_reference(full, clients, _config(aggregation="mystery"))
    except ValueError as exc:
        assert "aggregation" in str(exc)
    else:
        raise AssertionError("unknown aggregation should fail loudly")


def test_client_macro_checkpoint_uses_aggregated_global_model(monkeypatch):
    """Local-client and full-graph metrics must not select this checkpoint."""
    full, clients = _graphs()
    for client_id, client in enumerate(clients):
        client.client_marker = client_id
    aggregation_round = {"value": 0}

    def fake_train_client(model, data, epochs, config, seed):
        return {
            "train_samples": int(data.train_mask.sum()),
            "train_loss": 1.0,
            "validation_loss": 0.01,
            "validation_accuracy": 0.99,
        }

    def fake_aggregate(global_model, local_models, weights):
        aggregation_round["value"] += 1
        with torch.no_grad():
            for parameter in global_model.parameters():
                parameter.fill_(float(aggregation_round["value"]))

    def fake_masked_metrics(model, data, mask_name):
        if mask_name == "test_mask":
            return 0.5, 0.5
        round_index = int(round(float(next(model.parameters()).flatten()[0])))
        if int(data.num_nodes) == int(full.num_nodes):
            return (0.1, 0.9) if round_index == 1 else (0.2, 0.8)
        client_id = int(data.client_marker)
        return (
            (0.8 + 0.1 * client_id, 0.4)
            if round_index == 1
            else (0.2 + 0.1 * client_id, 0.7)
        )

    monkeypatch.setattr(reference, "_train_client", fake_train_client)
    monkeypatch.setattr(reference, "_aggregate", fake_aggregate)
    monkeypatch.setattr(reference, "_masked_metrics", fake_masked_metrics)
    result = run_reference(
        full,
        clients,
        _config(checkpoint_metric="validation_loss", checkpoint_surface="client_macro"),
    )

    assert result["checkpoint_surface"] == "client_macro"
    assert result["best_round"] == 2
    assert result["rounds"][0]["validation_loss"] < result["rounds"][1]["validation_loss"]
    assert (
        result["rounds"][1]["client_macro_validation_loss"]
        < result["rounds"][0]["client_macro_validation_loss"]
    )


def test_test_metrics_are_not_accessed_until_after_checkpoint_selection(monkeypatch):
    full, clients = _graphs()
    calls = []
    original = reference._masked_metrics

    def recording_metrics(model, data, mask_name):
        calls.append(mask_name)
        return original(model, data, mask_name)

    monkeypatch.setattr(reference, "_masked_metrics", recording_metrics)
    result = run_reference(
        full,
        clients,
        _config(checkpoint_metric="validation_loss", checkpoint_surface="client_macro"),
    )

    first_test = calls.index("test_mask")
    expected_validation_calls = result["rounds_executed"] * 5 + 1
    assert calls[:first_test] == ["val_mask"] * expected_validation_calls
    assert all(row["split"] != "test" for row in result["client_metrics"][:-2])


def test_reference_loop_preserves_explicit_client_records_and_test_losses():
    full, clients = _graphs()
    result = run_reference(
        full,
        clients,
        _config(checkpoint_metric="validation_loss", checkpoint_surface="client_macro"),
    )
    records = result["client_metrics"]
    assert len(records) == result["rounds_executed"] * len(clients) * 2 + len(clients)
    assert {row["model_surface"] for row in records} == {
        "local_post_train",
        "aggregated_global_post_fedavg",
        "selected_global_checkpoint",
    }
    expected_fields = {
        "client_id", "round", "model_surface", "split", "loss", "accuracy", "n_samples"
    }
    assert all(set(row) == expected_fields for row in records)
    assert all(
        "loss" in row
        for row in result["evaluation"]["client_test"]["per_client_metrics"]
    )


def test_checkpoint_capture_is_opt_in_and_has_recovery_metadata():
    full, clients = _graphs()
    ordinary = run_reference(full, clients, _config())
    captured = run_reference(full, clients, _config(), capture_checkpoint=True)
    assert "_checkpoint" not in ordinary
    checkpoint = captured["_checkpoint"]
    assert checkpoint["state_dict"]
    assert checkpoint["metadata"]["selected_round"] == captured["best_round"]
    assert checkpoint["metadata"]["checkpoint_surface"] == "global_full_graph"
    assert len(checkpoint["metadata"]["model_state_hash"]) == 64
