import torch
from torch_geometric.data import Data

from src.fedgnn.methods import method_spec
from src.fedgnn.simple_cli import _apply_analysis_baseline


def _clients():
    # Node 0 is owned; node 1 is the remote neighbour.  The remote feature is
    # deliberately a sentinel to verify that imputers do not read it.
    return [
        Data(
            x=torch.tensor([[2.0, 0.0], [99.0, 99.0]]),
            edge_index=torch.tensor([[0], [1]]),
            owned_local_ids=torch.tensor([0]),
        )
    ]


def test_analysis_methods_are_explicit_registry_conditions():
    assert method_spec("known_neighbor_mean_augmented").loader_key == "zero"
    assert method_spec("harmonic_exact_augmented").remote_imputation == "harmonic_exact"
    assert method_spec("one_step_adjacency_augmented").remote_imputation == "one_step_adjacency"


def test_known_neighbor_adapter_uses_only_owned_features():
    result = _apply_analysis_baseline(_clients(), "known_neighbor_mean")[0]
    assert torch.equal(result.x[0], torch.tensor([2.0, 0.0]))
    assert torch.equal(result.x[1], torch.tensor([2.0, 0.0]))


def test_one_step_adapter_keeps_owned_rows_exact():
    result = _apply_analysis_baseline(_clients(), "one_step_adjacency")[0]
    assert torch.equal(result.x[0], torch.tensor([2.0, 0.0]))
    assert torch.all(result.x[1] != 99.0)
