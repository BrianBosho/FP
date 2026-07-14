"""Pure client-feature transformations used after graph materialization.

The partitioning path historically mixed graph construction, feature
imputation, mask restriction, propagation, and diagnostics in one function.
This module provides the small, side-effect-free part of that path: given an
expanded client graph and the local positions owned by the client, construct
the input features and training masks for that client.

No function in this module reads configuration files, draws random numbers,
creates directories, or writes diagnostics.  The existing partitioning code
can adopt :func:`transform_client_subgraph` incrementally without changing
the scientific semantics of ``reset_subgraph_features2``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch_geometric.data import Data


def _owned_mask(num_nodes: int, mapping: Tensor, *, device: torch.device) -> Tensor:
    """Return a boolean mask for the owned local node positions."""
    mapping = torch.as_tensor(mapping, dtype=torch.long, device=device).reshape(-1)
    if mapping.numel() and ((mapping < 0).any() or (mapping >= num_nodes).any()):
        raise ValueError("mapping contains a local node position outside the subgraph")
    if mapping.unique().numel() != mapping.numel():
        raise ValueError("mapping contains duplicate local node positions")
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    mask[mapping] = True
    return mask


def impute_client_features(
    features: Tensor,
    owned_mask: Tensor,
    *,
    full_data: bool = False,
    imputation_method: str = "zero",
) -> Tensor:
    """Construct client-visible features without mutating ``features``.

    Parameters mirror the historical ``reset_subgraph_features2`` behavior:

    * ``full_data=True`` returns all expanded-node features (the feature
      oracle condition);
    * ``imputation_method='client_mean'`` fills remote nodes with the mean of
      owned features and preserves owned features;
    * every other method, including ``'zero'`` and the historical
      ``'propagation'`` placeholder, zeros remote features and preserves owned
      features.

    An empty owned set produces all-zero features for the client-mean
    condition, matching the previous implementation's zero initialization.
    """
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional [nodes, features] tensor")
    owned_mask = torch.as_tensor(owned_mask, dtype=torch.bool, device=features.device)
    if owned_mask.ndim != 1 or owned_mask.numel() != features.size(0):
        raise ValueError("owned_mask must have one boolean entry per feature row")

    if full_data:
        return features.clone()

    output = torch.zeros_like(features)
    if imputation_method == "client_mean" and bool(owned_mask.any()):
        output[:] = features[owned_mask].mean(dim=0)
    output[owned_mask] = features[owned_mask]
    return output


def _client_masks(
    subset_data: Data,
    owned_mask: Tensor,
    *,
    fulltraining_flag: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Clone or restrict train/validation/test masks for a client."""
    if fulltraining_flag:
        return (
            subset_data.train_mask.clone(),
            subset_data.val_mask.clone(),
            subset_data.test_mask.clone(),
        )
    return (
        subset_data.train_mask.to(device=owned_mask.device).clone() & owned_mask,
        subset_data.val_mask.to(device=owned_mask.device).clone() & owned_mask,
        subset_data.test_mask.to(device=owned_mask.device).clone() & owned_mask,
    )


def transform_client_subgraph(
    subset_data: Data,
    mapping: Tensor,
    *,
    full_data: bool = True,
    fulltraining_flag: bool = True,
    imputation_method: str = "zero",
) -> Data:
    """Return an imputed client ``Data`` object without mutating its input.

    ``mapping`` contains local positions of the client's owned nodes in the
    expanded ``subset_data``.  The output fields and mask policy intentionally
    match ``reset_subgraph_features2`` so callers can migrate to this pure
    boundary one condition at a time.
    """
    owned_mask = _owned_mask(
        int(subset_data.num_nodes), mapping, device=subset_data.x.device
    )
    train_mask, val_mask, test_mask = _client_masks(
        subset_data, owned_mask, fulltraining_flag=fulltraining_flag
    )
    return Data(
        x=impute_client_features(
            subset_data.x,
            owned_mask,
            full_data=full_data,
            imputation_method=imputation_method,
        ),
        y=subset_data.y.clone(),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        edge_index=subset_data.edge_index,
        mapping=torch.as_tensor(mapping, dtype=torch.long, device=subset_data.x.device).clone(),
    )


__all__ = ["impute_client_features", "transform_client_subgraph"]
