import pytest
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

def test_partition_label_policy():
    from src.fedgnn.data.partitioning import partition_data
    # Create simple data
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float)
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3],
                               [1, 0, 2, 1, 3, 2]], dtype=torch.long)
    # Node 0, 1, 2 are train nodes, Node 3 is a validation node connected to Node 2.
    train_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
    val_mask = torch.tensor([False, False, False, True], dtype=torch.bool)
    test_mask = torch.tensor([False, False, False, False], dtype=torch.bool)
    data = Data(x=x, y=y, edge_index=edge_index, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    
    # 1. Default (all_nodes)
    config_all = {"partition_label_policy": "all_nodes", "partition_seed": 42}
    clients_data_all, _, _ = partition_data(data, num_clients=2, beta=1.0, device="cpu", hop=0, config=config_all)
    assert len(clients_data_all) == 2
    
    # 2. Train Only (train_only)
    config_train = {"partition_label_policy": "train_only", "partition_seed": 42}
    clients_data_train, _, _ = partition_data(data, num_clients=2, beta=1.0, device="cpu", hop=0, config=config_train)
    assert len(clients_data_train) == 2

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
