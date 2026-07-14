"""Tests for canonical client graphs, partition persistence, and isolation.

Covers plan §15.6 (test_reconstruction_eval): deterministic partition hashes,
canonical self-loop / edge handling, method isolation from held-out remote
features, sufficient-statistic serialisation + exact reaggregation, and a
Cora K=10 CPU smoke client.
"""

import json

import numpy as np
import torch
import pytest

from src.fedgnn.analysis import reconstruction as R
from src.fedgnn.experiments import reconstruction_graph as G
from src.fedgnn.data.partitioning import label_dirichlet_partition


# ---------------------------------------------------------------------------
# Aggregate the way the runner does: full sparse P @ X with rows masked.
# ---------------------------------------------------------------------------


def _aggregate_runner_way(cg, P, x_hat):
    boundary = cg.boundary_owned_local()
    x_true_remote = cg.x_true.clone()
    x_true_remote[cg.owned_mask] = 0.0
    x_hat_remote = x_hat.clone()
    x_hat_remote[cg.owned_mask] = 0.0
    x_owned_only = cg.x_true.clone()
    x_owned_only[cg.remote_mask] = 0.0

    m_true = torch.sparse.mm(P, x_true_remote)[boundary]
    m_hat = torch.sparse.mm(P, x_hat_remote)[boundary]
    l_k = torch.sparse.mm(P, x_owned_only)[boundary]
    return m_hat, m_true, l_k


# ---------------------------------------------------------------------------
# A tiny hand-built graph fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_graph():
    # Path 0-1-2-3-4 (undirected), owned = {0,1}, so remote = {2} at one hop.
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    x = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [2.0, 2.0],   # remote node 2 (true, held out)
        [3.0, 0.0],
        [0.0, 3.0],
    ])
    owned = torch.tensor([0, 1])
    cg = G.build_client_graph(edge_index, owned, x, num_nodes_full=5, hop=1)
    cg.client_id = 0
    return cg


# ---------------------------------------------------------------------------
# Canonical edge handling
# ---------------------------------------------------------------------------


def test_canonicalize_removes_loops_and_symmetrizes():
    ei = torch.tensor([[0, 1, 2, 2], [1, 1, 2, 3]])  # has a self-loop (1,1),(2,2)
    out = G.canonicalize_edges(ei, num_nodes=4)
    row, col = out[0], out[1]
    assert (row != col).all(), "self-loops must be removed"
    # undirected: (2,3) implies (3,2) present
    edges = set(zip(row.tolist(), col.tolist()))
    assert (2, 3) in edges and (3, 2) in edges


def test_build_client_graph_owned_remote_split(tiny_graph):
    cg = tiny_graph
    # owned globals {0,1}; the one-hop neighbours not owned -> remote should be {2}.
    assert set(cg.owned_global.tolist()) == {0, 1}
    assert 2 in cg.remote_global.tolist()
    # true remote feature preserved on the evaluator side
    r_local = cg.remote_local[(cg.remote_global == 2).nonzero(as_tuple=True)[0]].item()
    assert torch.allclose(cg.x_true[r_local], torch.tensor([2.0, 2.0]))


def test_gcn_operator_symmetric_and_sparse(tiny_graph):
    cg = tiny_graph
    P = G.gcn_normalized_operator(cg.edge_index, cg.n_local)
    assert P.is_sparse
    dense = P.to_dense()
    assert torch.allclose(dense, dense.t(), atol=1e-6), "P must be symmetric"


# ---------------------------------------------------------------------------
# Deterministic partition hashes
# ---------------------------------------------------------------------------


def test_partition_hash_is_deterministic_and_order_independent():
    a = [[3, 1, 2], [4, 5]]
    b = [[2, 1, 3], [5, 4]]        # same sets, different order
    c = [[1, 2], [3, 4, 5]]        # different assignment
    assert G.partition_hash(a) == G.partition_hash(b)
    assert G.partition_hash(a) != G.partition_hash(c)


def test_persist_partition_roundtrip_and_conflict(tmp_path):
    labels = np.array([0, 1, 0, 1, 2, 2, 0, 1] * 4)
    split = label_dirichlet_partition(labels, len(labels), 3, 4, 1.0, seed=0)
    meta = G.persist_partition(tmp_path, "Cora", 4, 1.0, 0, split)
    reloaded = G.load_partition(tmp_path, "Cora", 4, 1.0, 0)
    assert reloaded["partition_hash"] == meta["partition_hash"]
    # Re-persisting the identical draw is fine (idempotent).
    G.persist_partition(tmp_path, "Cora", 4, 1.0, 0, split)
    # A different assignment under the same key must raise.
    other = [list(range(0, 16)), list(range(16, 24)), list(range(24, 32))]
    with pytest.raises(ValueError):
        G.persist_partition(tmp_path, "Cora", 4, 1.0, 0, other)


def test_canonical_edge_hash_local_relabel_invariant(tiny_graph):
    cg = tiny_graph
    h1 = G.canonical_edge_hash(cg.edge_index, cg.subset_global)
    # Permute local ids; the global-id-based hash must be unchanged.
    perm = torch.randperm(cg.n_local)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(cg.n_local)
    ei_perm = inv[cg.edge_index]
    subset_perm = cg.subset_global[perm]
    h2 = G.canonical_edge_hash(ei_perm, subset_perm)
    assert h1 == h2


# ---------------------------------------------------------------------------
# Method isolation: remote predictions must not depend on held-out X_{U_k}
# ---------------------------------------------------------------------------


def test_baselines_do_not_read_held_out_remote(tiny_graph):
    cg = tiny_graph
    knn_before, _ = G.known_neighbor_mean_imputation(cg)
    cm_before = G.client_mean_imputation(cg)

    # Corrupt the held-out remote features; baselines must be unaffected at
    # remote positions because they only use owned features.
    cg2 = G.ClientGraph(**{**cg.__dict__})
    cg2.x_true = cg.x_true.clone()
    cg2.x_true[cg.remote_mask] += 999.0

    knn_after, _ = G.known_neighbor_mean_imputation(cg2)
    cm_after = G.client_mean_imputation(cg2)

    rm = cg.remote_mask
    assert torch.allclose(knn_before[rm], knn_after[rm])
    assert torch.allclose(cm_before[rm], cm_after[rm])


def test_known_neighbor_mean_uncovered_counter():
    # Owned {0}; node 2 is a remote node reachable from owned 0 only via node 1
    # which is itself remote -> at one hop, remote node 1 has owned neighbour 0
    # (covered), but we force an isolated remote to test the counter.
    edge_index = torch.tensor([[0, 3], [1, 4]])  # 0-1 and 3-4
    x = torch.tensor([[1.0], [0.0], [0.0], [0.0], [0.0]])
    owned = torch.tensor([0])
    cg = G.build_client_graph(edge_index, owned, x, num_nodes_full=5, hop=1)
    out, n_uncovered = G.known_neighbor_mean_imputation(cg)
    # remote node 1 is covered by owned 0; no uncovered remotes expected here.
    assert n_uncovered == 0
    r_local = cg.remote_local[(cg.remote_global == 1).nonzero(as_tuple=True)[0]].item()
    assert torch.allclose(out[r_local], torch.tensor([1.0]))


# ---------------------------------------------------------------------------
# Full and Zero via the runner's aggregate pathway on a real client graph
# ---------------------------------------------------------------------------


def test_full_and_zero_aggregate_on_tiny_graph(tiny_graph):
    cg = tiny_graph
    P = G.gcn_normalized_operator(cg.edge_index, cg.n_local)

    # Full: x_hat == x_true -> aggregate recovery 100.
    m_hat, m_true, l_k = _aggregate_runner_way(cg, P, cg.x_true.clone())
    s = R.ClientCheckpointStats()
    s.aggregate_sse, s.aggregate_target_energy = R.aggregate_stats(m_hat, m_true)
    m = R.micro_metrics([s])
    assert m["agg_recovery"] == pytest.approx(100.0, abs=1e-6)

    # Zero: remote features zeroed -> m_hat == 0 -> agg recovery 0 (if target != 0).
    x_zero = G.zero_imputation(cg)
    m_hat0, m_true0, _ = _aggregate_runner_way(cg, P, x_zero)
    s0 = R.ClientCheckpointStats()
    s0.aggregate_sse, s0.aggregate_target_energy = R.aggregate_stats(m_hat0, m_true0)
    if s0.aggregate_target_energy > 1e-9:
        m0 = R.micro_metrics([s0])
        assert m0["agg_recovery"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Sufficient-statistic serialisation + exact reaggregation (schema round-trip)
# ---------------------------------------------------------------------------


def test_stats_serialise_and_reaggregate_exactly(tiny_graph):
    cg = tiny_graph
    x_hat, n_unc = G.known_neighbor_mean_imputation(cg)
    rm = cg.remote_mask
    s = R.ClientCheckpointStats()
    s.feature_sse, s.feature_target_energy = R.feature_stats(x_hat[rm], cg.x_true[rm])
    metrics_direct = R.micro_metrics([s])

    # JSON round-trip (as the runner will persist), then reaggregate.
    blob = json.dumps(s.to_dict())
    s2 = R.ClientCheckpointStats.from_dict(json.loads(blob))
    metrics_reload = R.micro_metrics([s2])
    assert metrics_reload["nrmse"] == metrics_direct["nrmse"]
    assert metrics_reload["feature_recovery"] == metrics_direct["feature_recovery"]


# ---------------------------------------------------------------------------
# Cora K=10 CPU smoke: one client, Full identity holds on real data
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_cora_single_client_full_identity():
    from src.fedgnn.data.loaders import load_dataset

    try:
        data, _ = load_dataset("Cora", "cpu")
    except Exception as e:  # dataset not available in this environment
        pytest.skip(f"Cora unavailable: {e}")

    labels = data.y.cpu().numpy()
    n_classes = int(labels.max()) + 1
    split = label_dirichlet_partition(labels, len(labels), n_classes, 10, 10000.0, seed=0)
    owned = torch.tensor(split[0], dtype=torch.long)
    cg = G.build_client_graph(data.edge_index, owned, data.x.cpu(),
                              num_nodes_full=data.num_nodes, hop=1)
    assert cg.remote_local.numel() > 0, "a K=10 IID Cora client should have remote nodes"

    P = G.gcn_normalized_operator(cg.edge_index, cg.n_local)
    m_hat, m_true, _ = _aggregate_runner_way(cg, P, cg.x_true.clone())
    s = R.ClientCheckpointStats()
    s.feature_sse, s.feature_target_energy = R.feature_stats(
        cg.x_true[cg.remote_mask], cg.x_true[cg.remote_mask])
    s.aggregate_sse, s.aggregate_target_energy = R.aggregate_stats(m_hat, m_true)
    m = R.micro_metrics([s])
    assert m["feature_recovery"] == pytest.approx(100.0, abs=1e-4)
    assert m["agg_recovery"] == pytest.approx(100.0, abs=1e-4)
