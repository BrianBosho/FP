"""A3 first slice: partitioning is pure by default; diagnostics are explicit."""

import pytest
import torch
from torch_geometric.data import Data

from src.fedgnn.data.partitioning import (
    build_client_graphs,
    partition_data,
    partition_data_with_logs,
)


def _toy_graph() -> Data:
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
        dtype=torch.long,
    )
    return Data(
        x=torch.eye(4, dtype=torch.float32),
        y=torch.tensor([0, 1, 0, 1], dtype=torch.long),
        edge_index=edge_index,
        train_mask=torch.tensor([True, True, False, False]),
        val_mask=torch.tensor([False, False, True, False]),
        test_mask=torch.tensor([False, False, False, True]),
    )


def _config(results_dir):
    return {
        "results_dir": str(results_dir),
        "use_pe": False,
        "feature_prop_device": "cpu",
        "num_iterations": 1,
        "feature_prop_tolerance": 1e-3,
        "partition_seed": 0,
        "fp_max_concurrent": 1,
    }


def test_partition_data_does_not_write_propagation_logs_by_default(tmp_path):
    partition_data(
        _toy_graph(),
        num_clients=2,
        beta=1.0,
        device="cpu",
        hop=1,
        use_feature_prop=True,
        mode="adjacency",
        config=_config(tmp_path),
    )

    assert not (tmp_path / "propagation_stats").exists()


def test_build_client_graphs_reuses_assignment_without_drawing_or_writing(tmp_path):
    data = _toy_graph()
    assignment = [[0, 1], [2, 3]]
    clients, initial = build_client_graphs(
        data,
        assignment,
        "cpu",
        hop=1,
        full_data=False,
        fulltraining_flag=False,
        mode="zero",
    )

    assert [client.owned_global_ids.tolist() for client in clients] == assignment
    assert [client.owned_global_ids.tolist() for client in initial] == assignment
    assert not list(tmp_path.iterdir())


def test_partition_data_with_logs_preserves_explicit_legacy_diagnostics(tmp_path):
    partition_data_with_logs(
        _toy_graph(),
        num_clients=2,
        beta=1.0,
        device="cpu",
        hop=1,
        use_feature_prop=True,
        mode="adjacency",
        config=_config(tmp_path),
    )

    log_files = list((tmp_path / "propagation_stats").glob("*.json"))
    assert len(log_files) == 1


def test_partition_feature_propagation_rejects_cuda_to_cpu_fallback(tmp_path, monkeypatch):
    import src.fedgnn.data.partitioning as partitioning

    config = _config(tmp_path)
    config["feature_prop_device"] = "cuda"
    monkeypatch.setattr(partitioning, "cuda_usable", lambda: False)

    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        partition_data(
            _toy_graph(),
            num_clients=2,
            beta=1.0,
            device="cpu",
            hop=1,
            use_feature_prop=True,
            mode="adjacency",
            config=config,
        )
