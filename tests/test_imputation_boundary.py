"""A3: client feature transformation is pure and preserves legacy semantics."""

import torch
from torch_geometric.data import Data

from src.fedgnn.data.imputation import (
    impute_client_features,
    transform_client_subgraph,
)
from src.fedgnn.data.partitioning import reset_subgraph_features2


def _expanded_graph() -> Data:
    return Data(
        x=torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0]]
        ),
        y=torch.tensor([0, 1, 2, 3]),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        train_mask=torch.tensor([True, False, True, False]),
        val_mask=torch.tensor([False, True, False, True]),
        test_mask=torch.tensor([False, False, False, False]),
    )


def test_impute_client_features_zero_and_mean_do_not_mutate_input():
    features = _expanded_graph().x
    owned = torch.tensor([True, True, False, False])
    before = features.clone()

    zero = impute_client_features(features, owned, imputation_method="zero")
    mean = impute_client_features(features, owned, imputation_method="client_mean")

    assert torch.equal(features, before)
    assert torch.equal(zero[:2], features[:2])
    assert torch.equal(zero[2:], torch.zeros_like(features[2:]))
    assert torch.equal(mean[:2], features[:2])
    assert torch.equal(mean[2:], torch.tensor([[2.0, 3.0], [2.0, 3.0]]))


def test_transform_restricts_masks_and_preserves_input():
    graph = _expanded_graph()
    before = graph.x.clone()

    transformed = transform_client_subgraph(
        graph,
        torch.tensor([0, 1]),
        full_data=False,
        fulltraining_flag=False,
        imputation_method="zero",
    )

    assert torch.equal(graph.x, before)
    assert torch.equal(transformed.train_mask, torch.tensor([True, False, False, False]))
    assert torch.equal(transformed.val_mask, torch.tensor([False, True, False, False]))
    assert not transformed.test_mask.any()
    assert torch.equal(transformed.y, graph.y)
    assert transformed.edge_index is graph.edge_index


def test_transform_full_data_and_fulltraining_match_legacy_function():
    graph = _expanded_graph()
    mapping = torch.tensor([0, 1])
    for full_data, fulltraining_flag, method in (
        (True, True, "zero"),
        (False, False, "zero"),
        (False, False, "client_mean"),
        (False, True, "propagation"),
    ):
        legacy = reset_subgraph_features2(
            graph,
            mapping,
            full_data=full_data,
            fulltraining_flag=fulltraining_flag,
            imputation_method=method,
        )
        pure = transform_client_subgraph(
            graph,
            mapping,
            full_data=full_data,
            fulltraining_flag=fulltraining_flag,
            imputation_method=method,
        )
        for field in ("x", "y", "train_mask", "val_mask", "test_mask", "edge_index", "mapping"):
            assert torch.equal(getattr(pure, field), getattr(legacy, field)), field


def test_transform_rejects_invalid_or_duplicate_mapping():
    graph = _expanded_graph()
    for mapping in (torch.tensor([-1, 1]), torch.tensor([0, 0]), torch.tensor([0, 9])):
        try:
            transform_client_subgraph(graph, mapping)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid mapping should raise ValueError")
