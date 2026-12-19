"""Large-graph support: SparseTensor message passing and the vectorised
reproducibility summary must give the same answers as the edge_index paths."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, to_undirected

from src.fedgnn.fl.reference import _forward
from src.fedgnn.models import GCN, GraphSAGEProducts
from src.fedgnn.reproducibility import _data_summary
from src.fedgnn.simple_cli import _resolve_config, attach_sparse_adjacency

pytest.importorskip("torch_sparse")


def _graph(n: int = 40, e: int = 120, d: int = 6, seed: int = 0) -> Data:
    g = torch.Generator().manual_seed(seed)
    edge_index = torch.randint(0, n, (2, e), generator=g)
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    edge_index = coalesce(to_undirected(edge_index), num_nodes=n)
    return Data(x=torch.randn(n, d, generator=g), edge_index=edge_index, num_nodes=n)


@pytest.mark.parametrize("model_cls", [GCN, GraphSAGEProducts])
def test_sparse_adjacency_forward_matches_edge_index(model_cls):
    torch.manual_seed(0)
    data = _graph()
    model = model_cls(6, 16, 3).eval()
    dense_out = _forward(model, data)
    attach_sparse_adjacency(data)
    assert data.adj_t is not None
    sparse_out = _forward(model, data)
    assert torch.allclose(dense_out, sparse_out, atol=1e-5)


def test_sparse_adjacency_skips_edge_weighted_graphs():
    data = _graph()
    data.edge_weight = torch.ones(data.edge_index.shape[1])
    attach_sparse_adjacency(data)
    assert getattr(data, "adj_t", None) is None


def test_sparse_adjacency_key_only_recorded_when_set():
    base = {"dataset": "Cora", "method": "fedprop_adjacency_v1", "num_clients": 10, "hop": 1}
    assert "sparse_adjacency" not in _resolve_config(base)
    assert _resolve_config({**base, "sparse_adjacency": True})["sparse_adjacency"] is True


def _loop_reference(full, clients):
    """The original per-edge Python loops, kept here as the specification."""
    counts, fractions = [], []
    for client in clients:
        owned = set(client.owned_local_ids.tolist())
        edges = list(zip(*client.edge_index.tolist()))
        b = sum((s in owned) != (t in owned) for s, t in edges)
        counts.append(int(b))
        fractions.append(float(b / len(edges)) if edges else 0.0)
    owner = {}
    for cid, client in enumerate(clients):
        for node in client.owned_global_ids.tolist():
            owner[node] = cid
    edges = list(zip(*full.edge_index.tolist()))
    cross = sum(1 for s, t in edges if s in owner and t in owner and owner[s] != owner[t])
    return {"boundary_edge_counts": counts, "boundary_edge_fractions": fractions,
            "cross_client_edges": int(cross),
            "cross_client_edge_fraction": float(cross / len(edges)) if edges else 0.0}


def test_vectorised_summary_matches_loop_reference():
    full = _graph(n=60, e=200, seed=3)
    owners = torch.arange(60) % 3
    clients = []
    for c in range(3):
        owned = (owners == c).nonzero().view(-1)
        # Client subgraph: owned nodes first, then their neighbours.
        mask = torch.isin(full.edge_index[0], owned) | torch.isin(full.edge_index[1], owned)
        nodes = torch.unique(full.edge_index[:, mask])
        remote = nodes[~torch.isin(nodes, owned)]
        order = torch.cat([owned, remote])
        relabel = torch.full((60,), -1, dtype=torch.long)
        relabel[order] = torch.arange(order.numel())
        client = Data(x=full.x[order], edge_index=relabel[full.edge_index[:, mask]],
                      num_nodes=order.numel())
        client.owned_global_ids = owned
        client.owned_local_ids = torch.arange(owned.numel())
        clients.append(client)
    new, expected = _data_summary(full, clients), _loop_reference(full, clients)
    for key, value in expected.items():
        assert new[key] == value, key
