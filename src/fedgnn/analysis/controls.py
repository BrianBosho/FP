"""Mechanism controls for FedProp v2 (study S1).

Each control rewrites one client graph after partitioning.  It asks a narrow question about
where the gain from filling remote neighbours comes from.  The inputs are the client graphs
the partitioner already built (owned nodes plus, for the augmented family, zero-filled
remote nodes); no remote feature is ever read.

- ``anonymous_stub``: the client keeps its cross-client edges but forgets who is on the
  other end.  Every cross edge (u, r) becomes an edge to a fresh stub node that carries a
  copy of ``x_u``.  This is the *self-copy* fill: with remote identities kept, a remote
  node's self-copy is the mean of its owned neighbours, which is ``known_neighbor_mean``.
  Under the leaf model FedProp's fill differs from this control only where a remote node
  touches several owned nodes, so the gap measures what shared remote neighbours add.
- ``degree_only``: drop the remote nodes, but keep each owned node's true degree in the GCN
  normalisation.  Weights are pre-normalised, ``1/sqrt(d_u d_w)`` with ``d`` the degree in
  the augmented graph plus one, and the model must not renormalise them.  Compared with
  zero fill, this removes the second-hop messages that pass through remote nodes, and keeps
  only the degree effect.
- ``self_loop_reweight``: on the owned-only graph, give every self-loop weight ``lambda``
  (default: the number of clients).  The theory predicts that part of FedProp's gain is an
  implicit self-loop reweighting; this measures that part on its own.

The weighted controls attach ``edge_weight`` (and ``gcn_prenormalized`` for
``degree_only``) to the client graph.  Only the GCN model accepts them; see
``fl.reference._forward``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

__all__ = ["CONTROL_NAMES", "anonymous_stub", "degree_only", "self_loop_reweight"]

CONTROL_NAMES = ("anonymous_stub", "degree_only", "self_loop_reweight")

_MASKS = ("train_mask", "val_mask", "test_mask")


def _owned_mask(client: Data) -> Tensor:
    owned_local_ids = getattr(client, "owned_local_ids", None)
    if owned_local_ids is None:
        raise ValueError("mechanism controls require owned_local_ids on each client graph")
    mask = torch.zeros(int(client.num_nodes), dtype=torch.bool)
    mask[owned_local_ids.cpu().long()] = True
    return mask


def _undirected(edge_index: Tensor, num_nodes: int) -> Tensor:
    edge_index = to_undirected(edge_index.cpu().long(), num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    return remove_self_loops(edge_index)[0]


def _bookkeeping(graph: Data, owned_global: Tensor, communicate_global: Tensor, num_owned: int) -> Data:
    graph.owned_global_ids = owned_global.cpu().long()
    graph.communicate_global_ids = communicate_global.cpu().long()
    graph.owned_local_ids = torch.arange(num_owned, dtype=torch.long)
    graph.mapping = graph.owned_local_ids.clone()
    graph.remote_local_ids = torch.arange(num_owned, int(graph.num_nodes), dtype=torch.long)
    for name in _MASKS:
        graph[name.replace("_mask", "_local_ids")] = graph[name].nonzero(as_tuple=True)[0]
    return graph


def _owned_part(client: Data, owned: Tensor):
    """Owned rows in their original order, and an old-to-new id map (-1 for remote)."""
    old_owned = owned.nonzero(as_tuple=True)[0]
    new_id = torch.full((int(client.num_nodes),), -1, dtype=torch.long)
    new_id[old_owned] = torch.arange(old_owned.numel())
    owned_global = getattr(client, "owned_global_ids", None)
    if owned_global is None:
        communicate = getattr(client, "communicate_global_ids", None)
        owned_global = communicate.cpu()[old_owned] if communicate is not None else old_owned
    return old_owned, new_id, owned_global.cpu().long()


def anonymous_stub(client: Data) -> Data:
    """Replace each cross-client edge (u, r) by an edge (u, s) to a new stub with ``x_s = x_u``."""
    owned = _owned_mask(client)
    n = int(client.num_nodes)
    edges = _undirected(client.edge_index, n)
    old_owned, new_id, owned_global = _owned_part(client, owned)
    row, col = edges
    keep = owned[row] & owned[col]
    cross = owned[row] & ~owned[col]  # each undirected cross edge once (from its owned end)
    anchors = row[cross]
    num_owned, num_stubs = old_owned.numel(), anchors.numel()
    stubs = torch.arange(num_owned, num_owned + num_stubs)
    anchor_new = new_id[anchors]
    edge_index = torch.cat(
        [torch.stack([new_id[row[keep]], new_id[col[keep]]]),
         torch.stack([anchor_new, stubs]), torch.stack([stubs, anchor_new])], dim=1)
    x = client.x.cpu()
    graph = Data(
        x=torch.cat([x[old_owned], x[anchors]]),
        edge_index=edge_index,
        y=torch.cat([client.y.cpu()[old_owned], client.y.cpu()[anchors]]),
    )
    for name in _MASKS:
        graph[name] = torch.cat([client[name].cpu()[old_owned], torch.zeros(num_stubs, dtype=torch.bool)])
    communicate = torch.cat([owned_global, owned_global[anchor_new]])
    return _bookkeeping(graph, owned_global, communicate, num_owned)


def degree_only(client: Data) -> Data:
    """Owned-only graph with GCN weights pre-normalised by the augmented-graph degrees."""
    owned = _owned_mask(client)
    n = int(client.num_nodes)
    edges = _undirected(client.edge_index, n)
    old_owned, new_id, owned_global = _owned_part(client, owned)
    degree = torch.zeros(n, dtype=torch.float)
    degree.index_add_(0, edges[0], torch.ones(edges.shape[1]))
    degree = degree + 1.0  # the GCN self-loop
    row, col = edges
    keep = owned[row] & owned[col]
    r, c = row[keep], col[keep]
    loops = old_owned
    edge_index = torch.cat([torch.stack([new_id[r], new_id[c]]),
                            torch.stack([new_id[loops], new_id[loops]])], dim=1)
    weight = torch.cat([(degree[r] * degree[c]).rsqrt(), 1.0 / degree[loops]])
    graph = Data(x=client.x.cpu()[old_owned], edge_index=edge_index, y=client.y.cpu()[old_owned])
    for name in _MASKS:
        graph[name] = client[name].cpu()[old_owned]
    graph.edge_weight = weight
    graph.gcn_prenormalized = True
    return _bookkeeping(graph, owned_global, owned_global, old_owned.numel())


def self_loop_reweight(client: Data, weight: float) -> Data:
    """Owned-only graph whose self-loops carry ``weight``; GCN normalises as usual."""
    if weight <= 0:
        raise ValueError("self_loop_weight must be positive")
    owned = _owned_mask(client)
    if not bool(owned.all()):
        raise ValueError("self_loop_reweight expects an owned-only client graph (hop 0)")
    n = int(client.num_nodes)
    edges = _undirected(client.edge_index, n)
    loops = torch.arange(n)
    graph = client.clone()
    graph.edge_index = torch.cat([edges, torch.stack([loops, loops])], dim=1)
    graph.edge_weight = torch.cat([torch.ones(edges.shape[1]), torch.full((n,), float(weight))])
    return graph
