"""Unit tests for pure reconstruction metric functions (plan §15.6, §13).

These cover the sanity gates that must pass before any Stage-B run:
Full/Zero identities, the NRMSE/Recovery and Aggregate identities, cosine
zero-vector conventions, the on/off-support decomposition, node-macro AP edge
cases, remote-message-share bounds, and dense-vs-sparse aggregate agreement.
"""

import math

import torch
import pytest

from src.fedgnn.analysis import reconstruction as R


def _stats_from_features(x_hat_u, x_u, p_block=None, p_owned=None, x_owned=None):
    """Build a ClientCheckpointStats from tensors the way the runner will."""
    s = R.ClientCheckpointStats()
    s.feature_sse, s.feature_target_energy = R.feature_stats(x_hat_u, x_u)
    cs = R.cosine_stats(x_hat_u, x_u)
    s.cosine_sum, s.cosine_count, s.pred_zero_count, s.true_zero_count = cs
    on, off, pos, zero = R.support_decomposition(x_hat_u, x_u)
    s.on_support_sse, s.off_support_sse = on, off
    s.support_pos_count, s.support_zero_count = pos, zero
    ap_sum, ap_count = R.node_macro_ap_stats(x_hat_u, x_u)
    s.ap_sum, s.ap_count = ap_sum, ap_count
    if p_block is not None:
        m_true = R.aggregate_message(p_block, x_u)
        m_hat = R.aggregate_message(p_block, x_hat_u)
        s.aggregate_sse, s.aggregate_target_energy = R.aggregate_stats(m_hat, m_true)
        s.remote_message_fro = R.frobenius(m_true)
    if p_owned is not None and x_owned is not None:
        s.owned_message_fro = R.frobenius(R.aggregate_message(p_owned, x_owned))
    s.n_remote = x_u.shape[0]
    return s


@pytest.fixture
def toy():
    torch.manual_seed(0)
    n_remote, n_owned, d = 6, 5, 4
    x_u = torch.randn(n_remote, d)
    x_owned = torch.randn(n_owned, d)
    n_boundary = 3
    p_block = torch.rand(n_boundary, n_remote)      # dense operator block P[B,U]
    p_owned = torch.rand(n_boundary, n_owned)       # P[B,V]
    return x_u, x_owned, p_block, p_owned


# ---------------------------------------------------------------------------
# Gate 1 & 2: Full and Zero identities
# ---------------------------------------------------------------------------


def test_full_identity(toy):
    x_u, x_owned, p_block, p_owned = toy
    s = _stats_from_features(x_u.clone(), x_u, p_block, p_owned, x_owned)
    m = R.micro_metrics([s])
    assert m["nrmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["feature_recovery"] == pytest.approx(100.0, abs=1e-6)
    assert m["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert m["agg_nrmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["agg_recovery"] == pytest.approx(100.0, abs=1e-6)


def test_zero_identity(toy):
    x_u, x_owned, p_block, p_owned = toy
    x_hat = torch.zeros_like(x_u)
    s = _stats_from_features(x_hat, x_u, p_block, p_owned, x_owned)
    m = R.micro_metrics([s])
    assert m["nrmse"] == pytest.approx(1.0, abs=1e-9)
    assert m["feature_recovery"] == pytest.approx(0.0, abs=1e-6)
    # cosine of zero prediction against nonzero target is 0 by convention.
    assert m["cosine"] == pytest.approx(0.0, abs=1e-9)
    assert m["pred_zero_count"] == x_u.shape[0]
    assert m["agg_nrmse"] == pytest.approx(1.0, abs=1e-9)
    assert m["agg_recovery"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Gate 3: the recovery/NRMSE and aggregate identities
# ---------------------------------------------------------------------------


def test_recovery_nrmse_identity(toy):
    x_u, x_owned, p_block, p_owned = toy
    x_hat = x_u + 0.3 * torch.randn_like(x_u)
    s = _stats_from_features(x_hat, x_u, p_block, p_owned, x_owned)
    m = R.micro_metrics([s])
    assert m["feature_recovery"] == pytest.approx(100.0 * (1.0 - m["nrmse"] ** 2), abs=1e-6)
    assert m["agg_recovery"] == pytest.approx(100.0 * (1.0 - m["agg_nrmse"] ** 2), abs=1e-6)


def test_support_decomposition_identity(toy):
    x_u, x_owned, p_block, p_owned = toy
    # Make x_u sparse (bag-of-words-like) so on/off support are both exercised.
    x_u = (torch.rand_like(x_u) < 0.4).float() * torch.rand_like(x_u)
    x_hat = x_u + 0.2 * torch.randn_like(x_u)
    s = _stats_from_features(x_hat, x_u)
    m = R.micro_metrics([s])
    # nrmse^2 == E_on + E_off
    assert m["nrmse"] ** 2 == pytest.approx(m["e_on"] + m["e_off"], abs=1e-9)
    # on + off sse == total feature sse
    assert s.on_support_sse + s.off_support_sse == pytest.approx(s.feature_sse, abs=1e-6)


# ---------------------------------------------------------------------------
# Cosine conventions
# ---------------------------------------------------------------------------


def test_cosine_excludes_true_zero_rows():
    x_u = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    x_hat = torch.tensor([[5.0, 5.0], [1.0, 0.0], [0.0, 1.0]])
    csum, ccount, pred_zero, true_zero = R.cosine_stats(x_hat, x_u)
    assert true_zero == 1          # first row excluded
    assert ccount == 2             # two nonzero-target rows
    assert pred_zero == 0
    assert csum == pytest.approx(2.0, abs=1e-6)   # both aligned -> cos 1 each


def test_cosine_pred_zero_convention():
    x_u = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    x_hat = torch.tensor([[0.0, 0.0], [0.0, 1.0]])  # first prediction is zero
    csum, ccount, pred_zero, true_zero = R.cosine_stats(x_hat, x_u)
    assert ccount == 2
    assert pred_zero == 1
    assert csum == pytest.approx(1.0, abs=1e-6)     # 0 + 1


# ---------------------------------------------------------------------------
# Node-macro AP edge cases
# ---------------------------------------------------------------------------


def test_node_macro_ap_perfect_ranking():
    # One row; active coords get the highest scores -> AP == 1.
    x_u = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    x_hat = torch.tensor([[0.9, 0.1, 0.8, 0.2]])
    ap_sum, ap_count = R.node_macro_ap_stats(x_hat, x_u)
    assert ap_count == 1
    assert ap_sum == pytest.approx(1.0, abs=1e-6)


def test_node_macro_ap_excludes_all_zero_rows():
    x_u = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    x_hat = torch.tensor([[0.5, 0.5], [0.9, 0.1]])
    ap_sum, ap_count = R.node_macro_ap_stats(x_hat, x_u)
    assert ap_count == 1           # all-zero row excluded


def test_node_macro_ap_tie_aware_zero_predictor():
    # A zero predictor ties every coordinate; a naive stable-sort tie-break
    # picks an arbitrary (implementation-dependent) position for the
    # positives, biasing the score. The correct value under ties is the
    # prevalence: n_pos / n_total = 2/6.
    x_u = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    x_hat = torch.zeros_like(x_u)
    ap_sum, ap_count = R.node_macro_ap_stats(x_hat, x_u)
    assert ap_count == 1
    assert ap_sum == pytest.approx(2.0 / 6.0, abs=1e-6)


def test_node_macro_ap_tie_aware_partial_ties():
    # Two of the four coordinates are tied at the top; one of the tied pair is
    # a true positive. Tie-aware AP scores both tied items at the precision
    # computed after the whole tied group (1/2), not favorably at rank 1.
    x_u = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    x_hat = torch.tensor([[0.9, 0.9, 0.1, 0.0]])  # coords 0,1 tied at 0.9
    ap_sum, ap_count = R.node_macro_ap_stats(x_hat, x_u)
    # group1 = {0,1} tp=1 -> precision 1/2; group2={2} tp=0; group3={3} tp=0
    # AP = (1 * 0.5) / 1 = 0.5
    assert ap_sum == pytest.approx(0.5, abs=1e-6)


def test_support_applicable_flag():
    # Decomposition never run (support_pos_count == support_zero_count == 0,
    # as happens for datasets the runner deliberately skips, e.g. dense
    # OGBN-Arxiv) must report e_on/e_off as None, not a spurious 0.0.
    s = R.ClientCheckpointStats(feature_sse=1.0, feature_target_energy=4.0)
    m = R.micro_metrics([s])
    assert m["support_applicable"] is False
    assert m["e_on"] is None
    assert m["e_off"] is None

    s2 = R.ClientCheckpointStats(
        feature_sse=1.0, feature_target_energy=4.0,
        on_support_sse=0.5, off_support_sse=0.5,
        support_pos_count=3, support_zero_count=1,
    )
    m2 = R.micro_metrics([s2])
    assert m2["support_applicable"] is True
    assert m2["e_on"] == pytest.approx(0.125, abs=1e-9)
    assert m2["e_off"] == pytest.approx(0.125, abs=1e-9)


# ---------------------------------------------------------------------------
# Remote-message share bounds
# ---------------------------------------------------------------------------


def test_remote_share_bounds(toy):
    x_u, x_owned, p_block, p_owned = toy
    x_hat = x_u.clone()
    s = _stats_from_features(x_hat, x_u, p_block, p_owned, x_owned)
    m = R.micro_metrics([s])
    assert 0.0 <= m["rho_remote"] <= 1.0


def test_remote_share_pure_remote_is_one():
    # No owned contribution -> rho_remote == 1.
    s = R.ClientCheckpointStats(owned_message_fro=0.0, remote_message_fro=3.0)
    m = R.micro_metrics([s])
    assert m["rho_remote"] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Gate 6: dense vs sparse aggregate agreement
# ---------------------------------------------------------------------------


def test_dense_sparse_aggregate_agree(toy):
    x_u, x_owned, p_block, p_owned = toy
    x_hat = x_u + 0.1 * torch.randn_like(x_u)
    m_dense = R.aggregate_message(p_block, x_hat)
    p_sparse = p_block.to_sparse_coo()
    m_sparse = R.aggregate_message(p_sparse, x_hat)
    assert torch.allclose(m_dense, m_sparse, atol=1e-6)


# ---------------------------------------------------------------------------
# Gate 11: degenerate (zero-energy) denominators are flagged, not stabilised
# ---------------------------------------------------------------------------


def test_zero_energy_target_is_undefined():
    x_u = torch.zeros(3, 4)
    x_hat = torch.zeros(3, 4)
    s = _stats_from_features(x_hat, x_u)
    m = R.micro_metrics([s])
    assert m["nrmse"] is None
    assert m["feature_recovery"] is None
    assert m["feature_target_energy_zero"] is True


# ---------------------------------------------------------------------------
# Micro aggregation must equal summed-statistic aggregation (plan §9)
# ---------------------------------------------------------------------------


def test_micro_is_sum_before_ratio(toy):
    x_u, x_owned, p_block, p_owned = toy
    # Two "clients" with different target energies; micro must weight by energy.
    s1 = _stats_from_features(x_u * 0.1 + 0.05, x_u * 0.1, p_block, p_owned, x_owned)
    s2 = _stats_from_features(x_u * 10 + 1.0, x_u * 10, p_block, p_owned, x_owned)
    combined = R.micro_metrics([s1, s2])
    summed = R.sum_stats([s1, s2])
    expected_nrmse = math.sqrt(summed.feature_sse / summed.feature_target_energy)
    assert combined["nrmse"] == pytest.approx(expected_nrmse, abs=1e-9)
