import pytest
import numpy as np
import torch
from torch_geometric.data import Data
from src.fedgnn.data.partitioning import reset_subgraph_features2

def test_reset_subgraph_features_imputations():
    # 5 nodes overall. Features: node 0: [1, 2], node 1: [3, 4], node 2: [5, 6]
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float)
    y = torch.tensor([0, 0, 1], dtype=torch.long)
    train_mask = torch.tensor([True, True, True], dtype=torch.bool)
    val_mask = torch.tensor([False, False, False], dtype=torch.bool)
    test_mask = torch.tensor([False, False, False], dtype=torch.bool)
    
    # A client subgraph containing nodes 0, 1, 2.
    # Node 0 and 1 are owned nodes (mapping matches their local indices).
    # Node 2 is a neighbor node.
    subset_data = Data(
        x=x,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    )
    mapping = torch.tensor([0, 1], dtype=torch.long)
    
    # 1. Zero Fill (zero_fill_augmented)
    res_zero = reset_subgraph_features2(
        subset_data, mapping, full_data=False, fulltraining_flag=False, imputation_method="zero"
    )
    assert torch.allclose(res_zero.x[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(res_zero.x[1], torch.tensor([3.0, 4.0]))
    assert torch.allclose(res_zero.x[2], torch.tensor([0.0, 0.0]))  # non-owned nodes zeroed
    assert res_zero.train_mask[0].item() is True
    assert res_zero.train_mask[1].item() is True
    assert res_zero.train_mask[2].item() is False  # non-owned mask should be False (no label leakage)
    
    # 2. Client Mean Fill (client_mean_fill_augmented)
    res_mean = reset_subgraph_features2(
        subset_data, mapping, full_data=False, fulltraining_flag=False, imputation_method="client_mean"
    )
    assert torch.allclose(res_mean.x[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(res_mean.x[1], torch.tensor([3.0, 4.0]))
    # Mean of owned [1,2] and [3,4] is [2.0, 3.0]
    assert torch.allclose(res_mean.x[2], torch.tensor([2.0, 3.0]))
    assert res_mean.train_mask[2].item() is False  # no label leakage
    
    # 3. Full Features (full_features_augmented)
    res_full = reset_subgraph_features2(
        subset_data, mapping, full_data=True, fulltraining_flag=False, imputation_method="full"
    )
    assert torch.allclose(res_full.x[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(res_full.x[1], torch.tensor([3.0, 4.0]))
    assert torch.allclose(res_full.x[2], torch.tensor([5.0, 6.0]))  # keeps original full features
    assert res_full.train_mask[2].item() is False  # no label leakage (fulltraining_flag=False)

def _numpy_rng_states_equal(left, right):
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


def test_train_only_partition_ignores_held_out_labels_and_global_numpy_rng():
    from src.fedgnn.data.partitioning import partition_data

    num_nodes = 12
    x = torch.arange(num_nodes, dtype=torch.float).unsqueeze(1)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    undirected_edges = []
    for node in range(num_nodes - 1):
        undirected_edges.extend(((node, node + 1), (node + 1, node)))
    edge_index = torch.tensor(undirected_edges, dtype=torch.long).t().contiguous()
    train_mask = torch.tensor([True] * 8 + [False] * 4, dtype=torch.bool)
    val_mask = torch.tensor([False] * 8 + [True, True, False, False], dtype=torch.bool)
    test_mask = torch.tensor([False] * 10 + [True, True], dtype=torch.bool)
    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    config_train = {"partition_label_policy": "train_only", "partition_seed": 42}

    np.random.seed(2026)
    rng_before = np.random.get_state()
    _, _, splits_original = partition_data(
        data, num_clients=2, beta=1.0, device="cpu", hop=0, config=config_train
    )
    rng_after = np.random.get_state()
    assert _numpy_rng_states_equal(rng_before, rng_after)

    held_out_permuted = data.clone()
    held_out_permuted.y = data.y.clone()
    held_out_permuted.y[~train_mask] = torch.tensor([99, 98, 97, 96])
    _, _, splits_permuted = partition_data(
        held_out_permuted,
        num_clients=2,
        beta=1.0,
        device="cpu",
        hop=0,
        config=config_train,
    )
    _, _, splits_repeated = partition_data(
        data, num_clients=2, beta=1.0, device="cpu", hop=0, config=config_train
    )

    assert splits_original == splits_permuted
    assert splits_original == splits_repeated
    assert sorted(node for split in splits_original for node in split) == list(range(num_nodes))


def test_all_nodes_partition_is_independent_of_split_masks():
    """Ownership is assigned over nodes, before any evaluation split exists."""
    from src.fedgnn.data.partitioning import make_partition_assignment

    num_nodes = 28
    data = Data(
        x=torch.arange(num_nodes, dtype=torch.float).unsqueeze(1),
        y=torch.arange(num_nodes, dtype=torch.long) % 4,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        train_mask=torch.tensor([True] * 8 + [False] * 20),
        val_mask=torch.tensor([False] * 8 + [True] * 10 + [False] * 10),
        test_mask=torch.tensor([False] * 18 + [True] * 10),
    )
    original = make_partition_assignment(
        data,
        num_clients=2,
        beta=1.0,
        partition_seed=17,
        partition_label_policy="all_nodes",
    )

    changed_masks = data.clone()
    changed_masks.train_mask = data.test_mask.clone()
    changed_masks.val_mask = data.train_mask.clone()
    changed_masks.test_mask = data.val_mask.clone()
    changed = make_partition_assignment(
        changed_masks,
        num_clients=2,
        beta=1.0,
        partition_seed=17,
        partition_label_policy="all_nodes",
    )

    assert original == changed
    assert sorted(node for client in original for node in client) == list(range(num_nodes))


def test_paired_conditions_invariants():
    import copy
    from src.fedgnn.data.partitioning import partition_data
    from src.fedgnn.fl.train import set_seed
    from src.fedgnn.models import GCN

    # 1. Generate fake data
    x = torch.randn(10, 3)
    y = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                               [1, 2, 3, 4, 0, 6, 7, 8, 9, 5]], dtype=torch.long)
    train_mask = torch.tensor([True]*8 + [False]*2)
    val_mask = torch.tensor([False]*8 + [True, False])
    test_mask = torch.tensor([False]*9 + [True])
    data = Data(x=x, y=y, edge_index=edge_index, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

    # 2. Setup configs
    cfg_base = {
        "dataset_name": "Cora",
        "num_clients": 2,
        "beta": 1.0,
        "hop": 1,
        "experiment_seed": 42,
        "partition_seed": 42,
        "model_type": "GCN",
        "lr": 0.5,
        "epochs": 1,
        "optimizer": "SGD",
        "decay": 0.0005,
        "model_architecture": {
            "default": {
                "hidden_dim": 8,
                "num_layers": 2,
                "dropout": 0.5,
                "normalization": "none",
                "activation": "relu"
            }
        }
    }

    # Configuration 1: zero_fill_augmented
    cfg1 = copy.deepcopy(cfg_base)
    cfg1["data_loading_option"] = "zero_fill_augmented"
    cfg1["imputation_method"] = "zero"

    # Configuration 2: fedprop_adjacency_v1
    cfg2 = copy.deepcopy(cfg_base)
    cfg2["data_loading_option"] = "fedprop_adjacency_v1"
    cfg2["imputation_method"] = "adjacency"

    # 3. Partition both under identical partition seed
    clients_data1, _, splits1 = partition_data(
        data, num_clients=2, beta=1.0, device="cpu", hop=1, config=cfg1
    )
    clients_data2, _, splits2 = partition_data(
        data, num_clients=2, beta=1.0, device="cpu", hop=1, config=cfg2
    )

    # Assert graph partition structure is identical
    assert len(splits1) == len(splits2)
    for s1, s2 in zip(splits1, splits2):
        assert set(s1) == set(s2)

    # 4. Initialize model weights under identical experiment seed
    set_seed(cfg_base["experiment_seed"])
    model1 = GCN(
        dim_in=3,
        dim_h=8,
        dim_out=2,
        num_layers=2,
        dropout=0.5,
        normalization="none"
    )
    
    set_seed(cfg_base["experiment_seed"])
    model2 = GCN(
        dim_in=3,
        dim_h=8,
        dim_out=2,
        num_layers=2,
        dropout=0.5,
        normalization="none"
    )

    # Assert model parameters are exactly identical
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
