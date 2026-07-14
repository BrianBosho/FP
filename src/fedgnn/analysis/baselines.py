"""Small, analysis-only imputation baselines.

These functions deliberately do not participate in the six-method downstream
training registry.  They are reconstruction conditions whose inputs are a
client's accessible graph, the true feature tensor (held by the evaluator),
and an ownership mask.  The caller is responsible for masking remote values
before exposing an output to a model.

The operators are kept here rather than in the propagation module so that a
baseline cannot accidentally run an iterative trajectory or inherit one of
the legacy propagation fallbacks.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected


def _canonical_edges(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return one undirected, loop-free copy of ``edge_index``.

    Reconstruction conditions describe graph neighbours, not storage
    direction.  Canonicalising here also prevents duplicate directed entries
    from changing an arithmetic mean or a Laplacian degree.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    edge_index = edge_index.to(dtype=torch.long)
    if edge_index.numel() and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        raise ValueError("edge_index contains a node outside the feature tensor")
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    edge_index, _ = remove_self_loops(edge_index)
    return edge_index


def _validate_inputs(x: Tensor, edge_index: Tensor, owned_mask: Tensor) -> Tensor:
    if x.ndim != 2:
        raise ValueError(f"x must have shape [num_nodes, num_features], got {tuple(x.shape)}")
    owned_mask = owned_mask.to(device=x.device, dtype=torch.bool)
    if owned_mask.ndim != 1 or owned_mask.numel() != x.shape[0]:
        raise ValueError("owned_mask must be a boolean vector with one entry per node")
    if not x.is_floating_point():
        raise ValueError("baseline feature imputers require floating-point features")
    return owned_mask


def known_neighbor_mean(
    x: Tensor, edge_index: Tensor, owned_mask: Tensor
) -> tuple[Tensor, int]:
    """Impute each remote node with the arithmetic mean of owned neighbours.

    Owned rows are copied unchanged.  A remote node with no owned neighbour is
    assigned zero and counted in the returned ``uncovered`` value.  No remote
    feature is read while computing an imputed row.
    """
    owned_mask = _validate_inputs(x, edge_index, owned_mask)
    edges = _canonical_edges(edge_index, x.shape[0]).to(x.device)
    out = torch.zeros_like(x)
    out[owned_mask] = x[owned_mask]

    row, col = edges
    owned_source = owned_mask[row]
    src, dst = row[owned_source], col[owned_source]
    sums = torch.zeros_like(x)
    counts = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    if src.numel():
        sums.index_add_(0, dst, x[src])
        counts.index_add_(0, dst, torch.ones(dst.numel(), dtype=x.dtype, device=x.device))

    remote = ~owned_mask
    covered = remote & (counts > 0)
    if covered.any():
        out[covered] = sums[covered] / counts[covered, None]
    uncovered = int((remote & (counts == 0)).sum().item())
    return out, uncovered


def harmonic_imputation(
    x: Tensor,
    edge_index: Tensor,
    owned_mask: Tensor,
    *,
    rcond: float = 1e-10,
) -> Tensor:
    """Compute the exact clamped harmonic extension on a small graph.

    For the unweighted undirected graph Laplacian ``L = D - A``, remote rows
    solve ``L_UU X_U = -L_UV X_V`` while owned rows remain exactly equal to
    their input values.  A remote component with no owned boundary makes this
    system singular; the function raises ``ValueError`` rather than inventing
    a value.  This is an analysis-sized dense solve, not a training operator.
    """
    if rcond <= 0:
        raise ValueError("rcond must be positive")
    owned_mask = _validate_inputs(x, edge_index, owned_mask)
    n = x.shape[0]
    edges = _canonical_edges(edge_index, n).to(x.device)
    out = x.clone()
    remote = ~owned_mask
    if not remote.any():
        return out
    if not owned_mask.any():
        raise ValueError("exact harmonic system is singular: no owned boundary nodes")

    adjacency = torch.zeros((n, n), dtype=x.dtype, device=x.device)
    if edges.numel():
        adjacency[edges[0], edges[1]] = 1.0
    degree = adjacency.sum(dim=1)
    laplacian = torch.diag(degree) - adjacency

    owned = torch.nonzero(owned_mask, as_tuple=True)[0]
    unknown = torch.nonzero(remote, as_tuple=True)[0]
    l_uu = laplacian[unknown][:, unknown]
    l_uv = laplacian[unknown][:, owned]

    singular_values = torch.linalg.svdvals(l_uu)
    scale = float(singular_values.max().item()) if singular_values.numel() else 0.0
    floor = scale * rcond
    if not singular_values.numel() or float(singular_values.min().item()) <= floor:
        raise ValueError(
            "exact harmonic system is singular or ill-conditioned for the "
            f"remote component (min singular value <= {floor:g})"
        )
    try:
        out[unknown] = torch.linalg.solve(l_uu, -(l_uv @ x[owned]))
    except RuntimeError as exc:
        raise ValueError(
            "exact harmonic solve failed: remote system is singular or ill-conditioned"
        ) from exc
    return out


def one_step_adjacency(
    x: Tensor, edge_index: Tensor, owned_mask: Tensor
) -> Tensor:
    """Perform exactly one clamped symmetric-normalized adjacency update.

    Remote rows start at zero, one GCN-style update uses ``A + I`` normalized
    by its subgraph degrees, and owned rows are reset to their known values.
    There is no tolerance, blending, early-stop, or second update.
    """
    owned_mask = _validate_inputs(x, edge_index, owned_mask)
    n = x.shape[0]
    edges = _canonical_edges(edge_index, n).to(x.device)
    loops = torch.arange(n, device=x.device)
    full_edges = torch.cat([edges, torch.stack([loops, loops])], dim=1)
    row, col = full_edges
    degree = torch.zeros(n, dtype=x.dtype, device=x.device)
    degree.index_add_(0, row, torch.ones(row.numel(), dtype=x.dtype, device=x.device))
    inv_sqrt = degree.clamp_min(1).rsqrt()
    values = inv_sqrt[row] * inv_sqrt[col]
    operator = torch.sparse_coo_tensor(full_edges, values, (n, n)).coalesce()

    initial = torch.zeros_like(x)
    initial[owned_mask] = x[owned_mask]
    out = torch.sparse.mm(operator, initial)
    out[owned_mask] = x[owned_mask]
    return out


# Explicit condition names for reconstruction tables.  These are intentionally
# separate from METHOD_REGISTRY's six downstream methods.
CONDITION_NAMES: tuple[str, ...] = (
    "known_neighbor_mean_augmented",
    "harmonic_exact_augmented",
    "one_step_adjacency_augmented",
)


__all__ = [
    "CONDITION_NAMES",
    "harmonic_imputation",
    "known_neighbor_mean",
    "one_step_adjacency",
]
