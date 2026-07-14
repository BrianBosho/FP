"""Focused contracts for optional reconstruction baseline conditions."""

import pytest
import torch

from src.fedgnn.analysis.baselines import (
    CONDITION_NAMES,
    harmonic_imputation,
    known_neighbor_mean,
    one_step_adjacency,
)


def _undirected(*pairs):
    edges = list(pairs) + [(b, a) for a, b in pairs]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def test_known_neighbor_mean_hand_computed_and_remote_values_are_ignored():
    # Nodes 0 and 1 are owned; remote node 2 has both as observed neighbours.
    x = torch.tensor([[2.0, 0.0], [0.0, 4.0], [100.0, 100.0]])
    owned = torch.tensor([True, True, False])
    out, uncovered = known_neighbor_mean(x, _undirected((0, 2), (1, 2)), owned)
    assert torch.equal(out[:2], x[:2])
    assert torch.allclose(out[2], torch.tensor([1.0, 2.0]))
    assert uncovered == 0


def test_known_neighbor_mean_zero_policy_counts_uncovered_remote_nodes():
    x = torch.tensor([[3.0], [7.0], [99.0], [88.0]])
    owned = torch.tensor([True, False, False, True])
    # Node 1 has an owned neighbour; node 2 is a disconnected remote node.
    out, uncovered = known_neighbor_mean(x, _undirected((0, 1), (2, 2)), owned)
    assert out[1].item() == pytest.approx(3.0)
    assert out[2].item() == pytest.approx(0.0)
    assert out[3].item() == pytest.approx(88.0)
    assert uncovered == 1


def test_harmonic_extension_satisfies_toy_dirichlet_system():
    # Path 0--1--2 with known endpoints.  The middle value is the arithmetic
    # midpoint for this regular unweighted Laplacian.
    x = torch.tensor([[0.0, 2.0], [99.0, 99.0], [4.0, 6.0]])
    owned = torch.tensor([True, False, True])
    out = harmonic_imputation(x, _undirected((0, 1), (1, 2)), owned)
    assert torch.equal(out[owned], x[owned])
    assert torch.allclose(out[1], torch.tensor([2.0, 4.0]))


def test_harmonic_extension_fails_loudly_for_unanchored_remote_component():
    x = torch.tensor([[1.0], [2.0], [3.0]])
    owned = torch.tensor([True, False, False])
    # Remote nodes 1 and 2 form a component with no owned boundary.
    with pytest.raises(ValueError, match="singular|ill-conditioned"):
        harmonic_imputation(x, _undirected((1, 2)), owned)


def test_one_step_adjacency_is_exactly_one_clamped_update():
    # One edge, one owned feature.  With A+I each degree is 2; the raw update
    # is [1, 1], then the known row is clamped back to [2].
    x = torch.tensor([[2.0], [999.0]])
    owned = torch.tensor([True, False])
    out = one_step_adjacency(x, _undirected((0, 1)), owned)
    assert torch.allclose(out, torch.tensor([[2.0], [1.0]]))


def test_condition_names_are_explicit_and_distinct_from_primary_methods():
    assert CONDITION_NAMES == (
        "known_neighbor_mean_augmented",
        "harmonic_exact_augmented",
        "one_step_adjacency_augmented",
    )
