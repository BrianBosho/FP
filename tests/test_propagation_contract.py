"""Focused contracts for the low-level feature-propagation operator.

These tests intentionally call ``propagate_features`` directly.  The
reconstruction runner already records per-client effective methods, but the
low-level function is also used by the downstream loader and must not hide a
requested-to-effective operator substitution from its own diagnostics.
"""

from __future__ import annotations

import json

import pytest
import torch

from src.fedgnn.data.data_utils import diffusion_kernel
from src.fedgnn.data.propagation import propagate_features


def _complete_graph(n: int = 25) -> torch.Tensor:
    idx = torch.arange(n)
    src = idx.repeat_interleave(n)
    dst = idx.repeat(n)
    keep = src != dst
    return torch.stack([src[keep], dst[keep]], dim=0)


def _chain_graph() -> torch.Tensor:
    return torch.tensor(
        [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
    )


def test_materialized_diffusion_rejects_unrecorded_large_graph_fallback():
    edge_index = torch.empty((2, 0), dtype=torch.long)
    with pytest.raises(ValueError, match="select chebyshev_diffusion explicitly"):
        diffusion_kernel(edge_index, 50001, "cpu", t=0.1)


def test_intrinsic_result_exposes_requested_and_effective_mode_on_substitution():
    """A dense diffusion request is observable as Chebyshev execution."""
    x = torch.randn(25, 3, generator=torch.Generator().manual_seed(4))
    mask = torch.zeros(25, dtype=torch.bool)
    mask[0] = True

    result = propagate_features(
        x,
        _complete_graph(),
        mask,
        "cpu",
        num_iterations=1,
        mode="diffusion",
        alpha=1.0,
        config={},
        intrinsic_eval=True,
        X_true=x,
        early_stop=False,
    )

    assert result["requested_mode"] == "diffusion"
    assert result["effective_mode"] == "chebyshev_diffusion"


def test_propagation_log_exposes_requested_and_effective_mode(tmp_path):
    """The legacy ``mode`` field remains requested while effective is added."""
    x = torch.randn(25, 2, generator=torch.Generator().manual_seed(5))
    mask = torch.zeros(25, dtype=torch.bool)
    mask[0] = True
    log_file = tmp_path / "propagation.json"
    log_file.write_text(json.dumps({"clients": []}), encoding="utf-8")

    propagate_features(
        x,
        _complete_graph(),
        mask,
        "cpu",
        num_iterations=1,
        mode="diffusion",
        alpha=1.0,
        client_id=3,
        log_file=log_file,
        early_stop=False,
    )

    payload = json.loads(log_file.read_text(encoding="utf-8"))
    metrics = payload["clients"][0]
    assert metrics["mode"] == "diffusion"
    assert metrics["requested_mode"] == "diffusion"
    assert metrics["effective_mode"] == "chebyshev_diffusion"


def test_one_step_adjacency_is_normalized_neighbor_propagation():
    """One adjacency step has the expected GCN normalization and clamping."""
    x = torch.tensor([[1.0], [9.0], [7.0]])
    mask = torch.tensor([True, False, False])

    result = propagate_features(
        x,
        _chain_graph(),
        mask,
        "cpu",
        num_iterations=1,
        mode="adjacency",
        alpha=1.0,
        config={},
        intrinsic_eval=True,
        X_true=x,
        early_stop=False,
    )

    # Node 1 has degree 3 after a self-loop; node 0 has degree 2.  The
    # normalized edge weight from node 0 to node 1 is therefore 1/sqrt(6).
    expected = torch.tensor([[1.0], [1.0 / (6.0**0.5)], [0.0]])
    torch.testing.assert_close(result["X_imputed"], expected, atol=1e-6, rtol=1e-6)
    assert result["requested_mode"] == result["effective_mode"] == "adjacency"


def test_one_step_diffusion_is_distinct_from_adjacency():
    """The named diffusion operator is not silently treated as adjacency."""
    x = torch.tensor([[1.0], [9.0], [7.0]])
    mask = torch.tensor([True, False, False])
    common = dict(
        x=x,
        edge_index=_chain_graph(),
        mask=mask,
        device="cpu",
        num_iterations=1,
        alpha=1.0,
        config={"diffusion_t": 0.1},
        intrinsic_eval=True,
        X_true=x,
        early_stop=False,
    )

    adjacency = propagate_features(mode="adjacency", **common)
    diffusion = propagate_features(mode="diffusion", **common)

    assert diffusion["requested_mode"] == diffusion["effective_mode"] == "diffusion"
    assert not torch.allclose(
        adjacency["X_imputed"], diffusion["X_imputed"], atol=1e-6, rtol=1e-6
    )
