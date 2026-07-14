import random

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

import src.fedgnn.experiments.materialization as materialization
from src.fedgnn.data.partitioning import partition_data, validate_partition_assignment
from src.fedgnn.experiments.study import AtomicCondition


def _data():
    return Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]),
        y=torch.tensor([0, 1, 0, 1]),
        edge_index=torch.tensor([[0, 1, 2, 3, 1, 2], [1, 0, 3, 2, 2, 1]]),
        train_mask=torch.tensor([True, True, False, False]),
        val_mask=torch.tensor([False, False, True, False]),
        test_mask=torch.tensor([False, False, False, True]),
    )


def _condition(method="zero_hop_owned_only"):
    seeds = {
        "study": 3,
        "data_split": 3,
        "partition": 3,
        "model_init": 3,
        "client_training": 3,
        "dataloader": 3,
        "propagation": 3,
    }
    requested = {
        "dataset": "Tiny",
        "method": method,
        "model": "GCN",
        "num_clients": 2,
        "beta": 1.0,
        "hop": 1,
        "seed": 3,
    }
    resolved = {
        "dataset_name": "Tiny",
        "data_loading_option": method,
        "model_type": "GCN",
        "clients_num": 2,
        "num_clients": 2,
        "beta": 1.0,
        "hop": 1,
        "partition_label_policy": "train_only",
        "partition_seed": 3,
        "experiment_seed": 3,
        "use_pe": False,
        "seed_bundle": seeds,
    }
    return AtomicCondition("tiny", "downstream", "smoke", requested, resolved, seeds)


class _Dataset:
    num_classes = 2


def test_dataset_split_and_graph_hashes_are_sensitive_and_paired():
    data = _data()
    original = materialization.dataset_fingerprint(data, "Tiny")
    data.x[0, 0] += 1
    assert materialization.dataset_fingerprint(data, "Tiny") != original

    indices = materialization.split_indices(data)
    digest = materialization.split_hash(indices, data.num_nodes)
    changed = {key: list(value) for key, value in indices.items()}
    changed["train"], changed["val"] = changed["val"], changed["train"]
    assert materialization.split_hash(changed, data.num_nodes) != digest

    common = dict(full_topology_hash="topology", partition_digest="partition", hop=1)
    adjacency = materialization.graph_hash(method="fedprop_adjacency_v1", **common)
    diffusion = materialization.graph_hash(method="fedprop_diffusion_v1", **common)
    zero_fill = materialization.graph_hash(method="zero_fill_augmented", **common)
    zero_hop = materialization.graph_hash(method="zero_hop_owned_only", **common)
    assert adjacency == diffusion == zero_fill
    assert zero_hop != adjacency


def test_explicit_partition_is_validated_and_used_without_a_draw(monkeypatch):
    assignment = [[0, 2], [1, 3]]
    monkeypatch.setattr(
        "src.fedgnn.data.partitioning.make_partition_assignment",
        lambda *args, **kwargs: pytest.fail("partition should not be redrawn"),
    )
    _, _, observed = partition_data(
        _data(),
        2,
        1.0,
        "cpu",
        config={"keep_data_on_gpu": False},
        partition_assignment=assignment,
    )
    assert observed == assignment
    with pytest.raises(ValueError, match="more than once"):
        validate_partition_assignment([[0, 1], [1, 2, 3]], 4, 2)


def test_model_hash_restores_rng_state():
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    digest = materialization.model_init_hash(
        model_type="GCN",
        input_dim=2,
        num_classes=2,
        dataset_name="Cora",
        config={},
        seed=11,
    )
    assert len(digest) == 64
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)


def test_materialization_is_idempotent_and_reapplies_persisted_split(tmp_path, monkeypatch):
    monkeypatch.setattr(
        materialization,
        "load_dataset",
        lambda *args, **kwargs: (_data(), _Dataset()),
    )
    first = materialization.materialize_condition(_condition(), tmp_path)
    second = materialization.materialize_condition(_condition(), tmp_path)
    assert first.scientific_hashes == second.scientific_hashes
    assert first.input_path == second.input_path

    reloaded = _data()
    reloaded.train_mask = torch.tensor([False, False, True, True])
    reloaded.val_mask = torch.tensor([True, False, False, False])
    reloaded.test_mask = torch.tensor([False, True, False, False])
    observed = materialization.verify_loaded_data(reloaded, first)
    assert observed["split_hash"] == first.scientific_hashes["split_hash"]
    assert torch.equal(reloaded.train_mask, torch.tensor([True, True, False, False]))


def test_materialized_assignment_detects_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        materialization,
        "load_dataset",
        lambda *args, **kwargs: (_data(), _Dataset()),
    )
    inputs = materialization.materialize_condition(_condition(), tmp_path)
    assignment = [list(values) for values in inputs.partition_assignment]
    assignment[0].append(assignment[1][0])
    with pytest.raises(ValueError, match="more than once"):
        validate_partition_assignment(assignment, 4, 2)
