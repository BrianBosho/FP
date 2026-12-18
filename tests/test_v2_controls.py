"""FedProp v2 additions: leaf knowledge model, random-walk FedProp, mechanism controls,
edge-weighted GCN, boundary statistics and config checks."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from src.fedgnn.analysis.baselines import known_neighbor_mean
from src.fedgnn.analysis.controls import anonymous_stub, degree_only, self_loop_reweight
from src.fedgnn.data.partitioning import create_k_hop_subgraph
from src.fedgnn.data.propagation import propagate_features
from src.fedgnn.fl.reference import _forward
from src.fedgnn.methods import METHOD_REGISTRY, method_spec
from src.fedgnn.models import GCN
from src.fedgnn.simple_cli import _resolve_config, boundary_statistics


def _undirected(pairs):
    src = [a for a, b in pairs] + [b for a, b in pairs]
    dst = [b for a, b in pairs] + [a for a, b in pairs]
    return torch.tensor([src, dst], dtype=torch.long)


def _full_graph() -> Data:
    # Global graph: owned {0, 1}; remote neighbours 2 and 3; 4 is two hops away.
    # Edge 2-3 is remote-remote; 3-4 lies outside the 1-hop graph.
    n = 5
    g = Data(x=torch.arange(n * 2, dtype=torch.float).view(n, 2) + 1.0,
             edge_index=_undirected([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)]),
             y=torch.zeros(n, dtype=torch.long))
    for name in ("train_mask", "val_mask", "test_mask"):
        g[name] = torch.ones(n, dtype=torch.bool)
    return g


def _edge_set(edge_index):
    return {tuple(e) for e in edge_index.t().tolist()}


def _client(remote_edges: str) -> Data:
    return create_k_hop_subgraph(_full_graph(), torch.tensor([0, 1]), 1, device="cpu",
                                 full_data=False, fulltraining_flag=False,
                                 imputation_method="zero", remote_edges=remote_edges)[0]


def test_leaf_drops_only_remote_remote_edges():
    induced, leaf = _client("induced"), _client("leaf")
    assert induced.num_nodes == leaf.num_nodes == 4
    owned = set(leaf.owned_local_ids.tolist())
    dropped = _edge_set(induced.edge_index) - _edge_set(leaf.edge_index)
    assert dropped and all(a not in owned and b not in owned for a, b in dropped)
    assert all(a in owned or b in owned for a, b in _edge_set(leaf.edge_index))
    assert len(_edge_set(induced.edge_index)) == 2 * 5 and len(_edge_set(leaf.edge_index)) == 2 * 4


def test_leaf_requires_one_hop():
    with pytest.raises(ValueError, match="hop=1"):
        create_k_hop_subgraph(_full_graph(), torch.tensor([0, 1]), 2, device="cpu", remote_edges="leaf")
    with pytest.raises(ValueError, match="remote_edges"):
        create_k_hop_subgraph(_full_graph(), torch.tensor([0, 1]), 1, device="cpu", remote_edges="bogus")


def test_rw_propagation_on_leaf_graph_is_the_owned_neighbour_mean():
    """At L=1 under the leaf model the harmonic fill is the mean of owned neighbours,
    and boundary-reset propagation with D^-1 A converges to it."""
    client = _client("leaf")
    owned = torch.zeros(client.num_nodes, dtype=torch.bool)
    owned[client.owned_local_ids] = True
    truth, _ = known_neighbor_mean(client.x, client.edge_index, owned)
    out = propagate_features(client.x.clone(), client.edge_index, owned, "cpu", num_iterations=200,
                             mode="asymmetric_random_walk", alpha=1.0, tol=1e-12, config={})
    assert torch.allclose(out, truth, atol=1e-5)
    spec = method_spec("fedprop_rw_augmented")
    assert spec.is_feature_propagation and spec.loader_key == "asymmetric_random_walk"
    assert "fedprop_rw_augmented" not in METHOD_REGISTRY  # the six-method panel is unchanged


def test_anonymous_stub_copies_boundary_features_and_forgets_identities():
    client = _client("induced")
    stub = anonymous_stub(client)
    num_owned = client.owned_local_ids.numel()
    # three cross edges (0-2, 1-2, 1-3) -> three stubs; the remote-remote edge is gone
    assert stub.num_nodes == num_owned + 3
    old = client.x[client.owned_local_ids]
    assert torch.equal(stub.x[:num_owned], old)
    for s in range(num_owned, stub.num_nodes):
        nbrs = stub.edge_index[1][stub.edge_index[0] == s].tolist()
        assert len(nbrs) == 1 and torch.equal(stub.x[s], stub.x[nbrs[0]])
    for name in ("train_mask", "val_mask", "test_mask"):
        assert not stub[name][num_owned:].any()
    assert stub.remote_local_ids.tolist() == list(range(num_owned, stub.num_nodes))
    assert stub.communicate_global_ids.numel() == stub.num_nodes


def test_degree_only_matches_true_degree_normalisation():
    client = _client("induced")
    ctrl = degree_only(client)
    num_owned = client.owned_local_ids.numel()
    assert ctrl.num_nodes == num_owned and ctrl.gcn_prenormalized
    # augmented-graph degrees (+1 self-loop) of the owned nodes, in owned order
    deg = torch.zeros(client.num_nodes)
    deg.index_add_(0, client.edge_index[0], torch.ones(client.edge_index.shape[1]))
    d = (deg + 1)[client.owned_local_ids]
    A = torch.zeros(num_owned, num_owned)
    A[ctrl.edge_index[0], ctrl.edge_index[1]] = ctrl.edge_weight
    expected = torch.zeros(num_owned, num_owned)
    for i in range(num_owned):
        expected[i, i] = 1 / d[i]
    expected[0, 1] = expected[1, 0] = 1 / torch.sqrt(d[0] * d[1])
    assert torch.allclose(A, expected)


def test_self_loop_reweight_feeds_gcn_normalisation():
    g = Data(x=torch.randn(3, 4), edge_index=_undirected([(0, 1), (1, 2)]))
    g.owned_local_ids = torch.arange(3)
    lam = 4.0
    ctrl = self_loop_reweight(g, lam)
    conv = GCNConv(4, 2, bias=False)
    out = conv(ctrl.x, ctrl.edge_index, ctrl.edge_weight)
    A = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float) + lam * torch.eye(3)
    dinv = A.sum(1).rsqrt()
    manual = (dinv[:, None] * A * dinv[None, :]) @ conv.lin(ctrl.x)
    assert torch.allclose(out, manual, atol=1e-6)
    with pytest.raises(ValueError):
        self_loop_reweight(g, 0.0)


def test_gcn_prenormalized_forward_and_flag_restored():
    model = GCN(4, 8, 3, num_layers=2, dropout=0.0).eval()
    client = _client("induced")
    client.x = torch.randn(client.num_nodes, 4)
    plain = _forward(model, client)
    assert plain.shape == (client.num_nodes, 3)
    ctrl = degree_only(client)
    out = _forward(model, ctrl)
    assert out.shape == (ctrl.num_nodes, 3)
    assert all(conv.normalize for conv in model.convs)  # restored after the call
    # without edge weights the result is unchanged by the new arguments
    assert torch.allclose(model(client.x, client.edge_index), plain)


def test_boundary_statistics_counts():
    g = _full_graph()
    clients = [_client("induced")]
    stats = boundary_statistics(clients, g, [[0, 1], [2, 3, 4]])
    assert stats["num_edges_undirected"] == 6
    assert stats["cut_edge_fraction"] == pytest.approx(3 / 6)
    assert stats["boundary_node_fraction"] == pytest.approx(4 / 5)
    assert stats["owned_nodes_total"] == 2 and stats["remote_nodes_total"] == 2
    assert stats["owned_remote_edges_total"] == 3 and stats["remote_remote_edges_total"] == 1


def test_resolve_config_v2_keys():
    base = {"dataset": "Cora", "method": "fedprop_rw_augmented", "num_clients": 10, "hop": 1}
    cfg = _resolve_config({**base, "remote_edges": "leaf", "feature_centering": "global"})
    assert cfg["remote_edges"] == "leaf" and cfg["feature_centering"] == "global"
    assert _resolve_config(base)["remote_edges"] == "induced"
    with pytest.raises(ValueError, match="remote_edges"):
        _resolve_config({**base, "remote_edges": "nope"})
    with pytest.raises(ValueError, match="hop=1"):
        _resolve_config({**base, "remote_edges": "leaf", "hop": 2})
    with pytest.raises(ValueError, match="feature_centering"):
        _resolve_config({**base, "feature_centering": "client"})
