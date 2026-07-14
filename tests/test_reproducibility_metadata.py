from __future__ import annotations

import math

import torch
from torch_geometric.data import Data

from src.fedgnn.reproducibility import collect_reproducibility_metadata, git_state


def _data() -> tuple[Data, list[Data]]:
    full = Data(
        x=torch.ones(4, 3),
        y=torch.tensor([0, 1, 0, 1]),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        val_mask=torch.tensor([0, 0, 1, 1], dtype=torch.bool),
    )
    clients = [
        Data(
            x=torch.ones(2, 3),
            edge_index=torch.tensor([[0], [1]]),
            train_mask=torch.tensor([1, 0], dtype=torch.bool),
            mapping=torch.tensor([0]),
            owned_global_ids=torch.tensor([0]),
            communicate_global_ids=torch.tensor([0, 1]),
            owned_local_ids=torch.tensor([0]),
        ),
        Data(
            x=torch.ones(2, 3),
            edge_index=torch.tensor([[0], [1]]),
            train_mask=torch.tensor([0, 1], dtype=torch.bool),
            mapping=torch.tensor([1]),
            owned_global_ids=torch.tensor([1]),
            communicate_global_ids=torch.tensor([1, 2]),
            owned_local_ids=torch.tensor([0]),
        ),
    ]
    return full, clients


def test_git_state_is_json_safe_and_reports_commit():
    state = git_state()
    assert set(state) == {"commit", "dirty"}
    assert state["commit"] is None or len(state["commit"]) >= 7
    assert state["dirty"] is None or isinstance(state["dirty"], bool)


def test_metadata_records_device_model_timing_and_partition_counts():
    full, clients = _data()
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    metadata = collect_reproducibility_metadata(
        config={"model_init_seed": 7, "note": "ignored"},
        device="cpu",
        model=model,
        full_data=full,
        client_data=clients,
        total_seconds=1.25,
        training_seconds=0.75,
        evaluation_seconds=0.5,
    )
    assert metadata["device"] == "cpu"
    assert metadata["model"] == {"parameter_count": 26, "parameter_bytes": 104}
    assert metadata["timing_seconds"] == {
        "total": 1.25,
        "training": 0.75,
        "evaluation": 0.5,
    }
    assert metadata["data"]["client_count"] == 2
    assert metadata["data"]["client_train_counts"] == [1, 1]
    assert metadata["data"]["partition_owned_counts"] == [1, 1]
    assert metadata["data"]["communicated_node_counts"] == [2, 2]
    assert metadata["data"]["remote_node_counts"] == [1, 1]
    assert metadata["data"]["boundary_edges"] == 2
    assert metadata["data"]["cross_client_edges"] == 1
    assert all(len(value) == 64 for value in metadata["scientific_hashes"].values() if value is not None)
    assert metadata["resources"]["peak_cpu_rss_bytes"] is None or metadata["resources"]["peak_cpu_rss_bytes"] > 0
    assert metadata["communication"]["model_update_bytes_per_round"] == 416
    assert metadata["config_seed_fields"] == {"model_init_seed": 7}


def test_metadata_timing_is_finite_when_provided():
    metadata = collect_reproducibility_metadata(total_seconds=0.01)
    assert math.isfinite(metadata["timing_seconds"]["total"])
    assert metadata["timing_seconds"]["training"] is None
