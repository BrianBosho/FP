"""Canonical client graph construction and partition persistence.

Implements plan §15.2 (canonical accessible graph) and §15.3 (partition
persistence).  The central guarantee is that, for a given
``(dataset, K, beta_part, seed)``, *every* method (Zero, Full, KnownNeighborMean,
ClientMean, and each propagation operator) sees an identical accessible graph
and an identical GCN-normalised evaluation operator ``P_k``, and that the
estimator is never handed the held-out remote features ``X_{U_k}``.

Nothing in this module trains a model.  It only builds graphs, operators, and
cheap imputation baselines, and it persists / hashes the partition so that the
runner can refuse to combine incompatible results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.utils import (
    coalesce,
    k_hop_subgraph,
    remove_self_loops,
    to_undirected,
)


# ---------------------------------------------------------------------------
# Edge canonicalisation and the GCN evaluation operator
# ---------------------------------------------------------------------------


def canonicalize_edges(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Undirected, coalesced, self-loop-free local edge set ``E_k`` (plan §15.2).

    Loader-specific self-loops and duplicate/asymmetric edges are removed so the
    experiment does not depend on how a dataset happened to be stored.
    """
    ei = to_undirected(edge_index, num_nodes=num_nodes)
    ei = coalesce(ei, num_nodes=num_nodes)
    ei, _ = remove_self_loops(ei)
    return ei


def gcn_normalized_operator(edge_index_no_loops: Tensor, num_nodes: int,
                            device: torch.device | str = "cpu") -> Tensor:
    """Symmetric GCN operator ``P = D^{-1/2}(A+I)D^{-1/2}`` as a sparse COO tensor.

    Adds *exactly one* self-loop per node to the canonical loop-free edge set,
    then normalises with subgraph degrees.  This is the single evaluation
    operator ``P_k`` used for Zero, Full, and every reconstructed aggregate
    (plan §3, §15.2 point 5).  Built sparsely; no dense adjacency is ever
    materialised (plan §3.2).
    """
    device = torch.device(device)
    ei = edge_index_no_loops.to(device)
    loops = torch.arange(num_nodes, device=device).unsqueeze(0).repeat(2, 1)
    ei_full = torch.cat([ei, loops], dim=1)
    row, col = ei_full[0], ei_full[1]
    deg = torch.zeros(num_nodes, device=device, dtype=torch.float)
    deg.scatter_add_(0, row, torch.ones(row.numel(), device=device, dtype=torch.float))
    dinv_sqrt = deg.pow(-0.5)
    dinv_sqrt[torch.isinf(dinv_sqrt)] = 0.0
    vals = dinv_sqrt[row] * dinv_sqrt[col]
    return torch.sparse_coo_tensor(ei_full, vals, size=(num_nodes, num_nodes)).coalesce()


# ---------------------------------------------------------------------------
# Client graph container
# ---------------------------------------------------------------------------


@dataclass
class ClientGraph:
    """One client's canonical accessible graph and index bookkeeping.

    Local IDs index the induced subgraph ``S_k = V_k ∪ U_k``.  Owned nodes are
    ``V_k`` (features known to the estimator); remote placeholders are ``U_k``
    (features held only by the evaluator).
    """

    client_id: int
    edge_index: Tensor          # canonical E_k in LOCAL ids (undirected, no loops)
    x_true: Tensor              # [n_local, d] true features on S_k (evaluator only)
    owned_mask: Tensor          # [n_local] bool, True = owned (V_k)
    owned_local: Tensor         # local ids of V_k
    remote_local: Tensor        # local ids of U_k
    owned_global: Tensor        # global ids of V_k, in local order
    remote_global: Tensor       # global ids of U_k, in local order
    subset_global: Tensor       # global ids of all S_k nodes, in local order

    @property
    def n_local(self) -> int:
        return int(self.x_true.shape[0])

    @property
    def remote_mask(self) -> Tensor:
        return ~self.owned_mask

    def boundary_owned_local(self) -> Tensor:
        """Owned nodes with at least one remote neighbour ``B_k`` (plan §3)."""
        row, col = self.edge_index[0], self.edge_index[1]
        remote = self.remote_mask
        # An owned node u is boundary if it has an edge to a remote node.
        owned_src = self.owned_mask[row] & remote[col]
        boundary = torch.zeros(self.n_local, dtype=torch.bool, device=self.x_true.device)
        boundary[row[owned_src]] = True
        return torch.nonzero(boundary, as_tuple=True)[0]


def build_client_graph(full_edge_index: Tensor, owned_global_ids: Tensor,
                       full_x: Tensor, num_nodes_full: int, hop: int = 1,
                       device: torch.device | str = "cpu") -> ClientGraph:
    """Construct the canonical accessible graph for one client (plan §15.2).

    ``owned_global_ids`` are the global node ids owned by the client (``V_k``).
    Remote placeholders ``U_k`` are the one-hop (or ``hop``-hop) neighbours of
    ``V_k`` that the client does not own.
    """
    device = torch.device(device)
    owned_global_ids = owned_global_ids.cpu().long()
    # Neighbour discovery must be undirected so that remote placeholders U_k are
    # true graph neighbours regardless of stored edge direction (plan §1, §15.2).
    # OGBN-Arxiv in particular is stored directed.
    ei_cpu = to_undirected(full_edge_index.cpu(), num_nodes=num_nodes_full)

    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        owned_global_ids, hop, ei_cpu, relabel_nodes=True, num_nodes=num_nodes_full,
    )
    n_local = subset.numel()

    owned_mask = torch.zeros(n_local, dtype=torch.bool)
    owned_mask[mapping] = True

    edge_index = canonicalize_edges(sub_edge_index, n_local)

    owned_local = torch.nonzero(owned_mask, as_tuple=True)[0]
    remote_local = torch.nonzero(~owned_mask, as_tuple=True)[0]

    x_true = full_x[subset].to(device)

    return ClientGraph(
        client_id=-1,
        edge_index=edge_index.to(device),
        x_true=x_true,
        owned_mask=owned_mask.to(device),
        owned_local=owned_local.to(device),
        remote_local=remote_local.to(device),
        owned_global=subset[owned_local].to(device),
        remote_global=subset[remote_local].to(device),
        subset_global=subset.to(device),
    )


# ---------------------------------------------------------------------------
# Cheap imputation baselines (computed inside the evaluator, plan §7)
# ---------------------------------------------------------------------------


def zero_imputation(cg: ClientGraph) -> Tensor:
    """All remote features set to zero; owned features preserved."""
    out = cg.x_true.clone()
    out[cg.remote_mask] = 0.0
    return out


def client_mean_imputation(cg: ClientGraph) -> Tensor:
    """Every remote node receives the mean owned feature vector (plan §7)."""
    out = cg.x_true.clone()
    if cg.owned_mask.any():
        mean_owned = cg.x_true[cg.owned_mask].mean(dim=0)
        out[cg.remote_mask] = mean_owned
    else:
        out[cg.remote_mask] = 0.0
    return out


def known_neighbor_mean_imputation(cg: ClientGraph) -> tuple[Tensor, int]:
    """Unnormalised arithmetic mean over owned, non-self neighbours (plan §7).

    Returns ``(x_hat, n_uncovered_remote)``.  A remote node with no owned
    neighbour receives zero and increments the uncovered counter.  This is
    deliberately *not* normalised-adjacency propagation; it is the one-step
    average over the owned neighbourhood only.
    """
    out = cg.x_true.clone()
    out[cg.remote_mask] = 0.0

    row, col = cg.edge_index[0], cg.edge_index[1]
    # Edges whose source is an owned node; accumulate onto the target.
    owned_src = cg.owned_mask[row]
    src = row[owned_src]
    dst = col[owned_src]

    d = cg.x_true.shape[1]
    acc = torch.zeros(cg.n_local, d, device=cg.x_true.device)
    cnt = torch.zeros(cg.n_local, device=cg.x_true.device)
    acc.index_add_(0, dst, cg.x_true[src])
    cnt.index_add_(0, dst, torch.ones(dst.numel(), device=cg.x_true.device))

    remote = cg.remote_mask
    covered = remote & (cnt > 0)
    out[covered] = acc[covered] / cnt[covered].unsqueeze(1)

    n_uncovered = int((remote & (cnt == 0)).sum().item())
    return out, n_uncovered


# ---------------------------------------------------------------------------
# Partition persistence and hashing (plan §15.3)
# ---------------------------------------------------------------------------


def _canonical_assignment(split_data_indexes) -> list[list[int]]:
    """Canonical, order-independent representation of a client assignment."""
    return [sorted(int(i) for i in idx) for idx in split_data_indexes]


def partition_hash(split_data_indexes) -> str:
    """SHA-256 over the canonical serialisation of the client assignment."""
    canon = _canonical_assignment(split_data_indexes)
    blob = json.dumps(canon, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def canonical_edge_hash(edge_index_local: Tensor, subset_global: Tensor) -> str:
    """SHA-256 over the canonical edge set of one client, in GLOBAL ids.

    Mapping local edges back to global ids makes the hash invariant to the
    (arbitrary) local relabelling produced by ``k_hop_subgraph``.
    """
    sg = subset_global.cpu()
    ei = edge_index_local.cpu()
    g0 = sg[ei[0]]
    g1 = sg[ei[1]]
    # Undirected: store each edge with (min, max) then sort for a stable order.
    lo = torch.minimum(g0, g1)
    hi = torch.maximum(g0, g1)
    pairs = torch.stack([lo, hi], dim=1)
    pairs = torch.unique(pairs, dim=0)
    order = torch.argsort(pairs[:, 0] * (int(sg.max().item()) + 1) + pairs[:, 1])
    pairs = pairs[order]
    return hashlib.sha256(pairs.numpy().tobytes()).hexdigest()


def run_edge_hash(per_client_edge_hashes: list[str]) -> str:
    """Combine per-client canonical edge hashes into one run-level hash."""
    blob = json.dumps(per_client_edge_hashes, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def persist_partition(partition_root: str | Path, dataset: str, num_clients: int,
                      beta_part: float, seed: int, split_data_indexes) -> dict:
    """Write the ordered global node lists once and return metadata.

    If a persisted assignment already exists for this key, it is loaded and
    returned instead so that every method reuses the identical partition
    (plan §6.2, §15.3).  Raises if an existing assignment hashes differently.
    """
    root = Path(partition_root)
    key = f"{dataset.lower()}_K{num_clients}_beta{beta_part}_seed{seed}"
    pdir = root / key
    pdir.mkdir(parents=True, exist_ok=True)
    path = pdir / "assignment.json"
    phash = partition_hash(split_data_indexes)

    payload = {
        "dataset": dataset.lower(),
        "num_clients": num_clients,
        "beta_part": beta_part,
        "seed": seed,
        "partition_hash": phash,
        "assignment": [[int(i) for i in idx] for idx in split_data_indexes],
    }

    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("partition_hash") != phash:
            raise ValueError(
                f"Persisted partition {path} has hash {existing.get('partition_hash')} "
                f"but the newly drawn assignment hashes to {phash}. Refusing to overwrite."
            )
        return existing

    path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def load_partition(partition_root: str | Path, dataset: str, num_clients: int,
                   beta_part: float, seed: int) -> dict | None:
    """Load a persisted partition assignment, or ``None`` if absent."""
    root = Path(partition_root)
    key = f"{dataset.lower()}_K{num_clients}_beta{beta_part}_seed{seed}"
    path = root / key / "assignment.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
