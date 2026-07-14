"""Pure reconstruction metric functions for the intrinsic reconstruction study.

This module implements the metric hierarchy of
``docs/reports/RECONSTRUCTION_EXPERIMENT_PLAN.md``.  Every function here is
**pure**: it takes tensors (and, for aggregation, plain dictionaries) and
returns numbers or dictionaries.  It performs no file I/O, holds no global
state, and never reads a persisted result.  The runner is responsible for
building tensors and persisting the sufficient statistics these functions
produce; the summariser re-derives every reported metric from those same
sufficient statistics.

Design contract (see plan §12, §15.4):

* The authoritative record is the *sufficient statistic*, not the pre-averaged
  metric.  A "sufficient statistic" here is a quantity that is additive across
  clients, so a seed-level micro score can be reconstructed by summing.
* Micro metrics sum squared errors / energies across the whole workload before
  taking a ratio.  Macro metrics summarise the distribution of per-client
  scores.
* All Frobenius norms are computed over the *remote* block ``U_k`` unless a
  function name says otherwise.

The canonical identities the tests pin down:

    FeatureRecovery = 100 * (1 - NRMSE_micro**2)
    NRMSE_micro**2  = sum(feature_sse) / sum(feature_target_energy)
    NRMSE_micro**2  = E_on + E_off           (support decomposition)
    AggRecovery     = 100 * (1 - AggNRMSE**2)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, Sequence

import torch
from torch import Tensor

# Numerical floor used only to *detect* degenerate (zero-energy) cases.  We do
# not add it into denominators of reported metrics; instead undefined cases are
# counted and reported (plan §13 gate 11).
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Sufficient-statistic container
# ---------------------------------------------------------------------------


@dataclass
class ClientCheckpointStats:
    """Additive sufficient statistics for one (client, checkpoint) workload.

    Every field is either a sum of squared quantities, a sum, or a count, so
    that a seed-level micro score is obtained by summing the corresponding
    fields across all clients.  Nothing here is pre-averaged.
    """

    # Literal feature reconstruction (over the remote block U_k).
    feature_sse: float = 0.0            # ||Xhat_U - X_U||_F^2
    feature_target_energy: float = 0.0  # ||X_U||_F^2

    # Node-wise cosine similarity (over nonzero-target remote occurrences).
    cosine_sum: float = 0.0
    cosine_count: int = 0
    pred_zero_count: int = 0            # nonzero target but zero prediction
    true_zero_count: int = 0            # excluded true-zero target rows

    # Cross-boundary aggregate message reconstruction.
    aggregate_sse: float = 0.0          # ||Mhat - M||_F^2
    aggregate_target_energy: float = 0.0  # ||M||_F^2

    # Remote-message share exposure statistic (per-client Frobenius norms).
    owned_message_fro: float = 0.0      # ||L_k||_F  (owned contribution)
    remote_message_fro: float = 0.0     # ||M_k||_F  (remote contribution)

    # Sparse support decomposition (Cora/Citeseer/Pubmed).
    on_support_sse: float = 0.0         # ||(Xhat-X) ⊙ 1[X!=0]||_F^2
    off_support_sse: float = 0.0        # ||Xhat ⊙ 1[X==0]||_F^2
    support_pos_count: int = 0          # number of active target coordinates
    support_zero_count: int = 0         # number of inactive target coordinates

    # Node-macro average precision for support prediction (Cora/Citeseer).
    ap_sum: float = 0.0
    ap_count: int = 0

    # Structural counts.
    n_owned: int = 0
    n_remote: int = 0
    n_boundary_owned: int = 0
    n_edges: int = 0
    n_uncovered_remote: int = 0

    def add(self, other: "ClientCheckpointStats") -> "ClientCheckpointStats":
        """Return the field-wise sum of two stat blocks."""
        out = ClientCheckpointStats()
        for k in self.__dataclass_fields__:  # type: ignore[attr-defined]
            setattr(out, k, getattr(self, k) + getattr(other, k))
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClientCheckpointStats":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}  # type: ignore[attr-defined]
        return cls(**known)


# ---------------------------------------------------------------------------
# Per-client feature statistics (pure tensor -> scalars)
# ---------------------------------------------------------------------------


def feature_stats(x_hat_u: Tensor, x_u: Tensor) -> tuple[float, float]:
    """Return (feature_sse, feature_target_energy) over the remote block.

    ``x_hat_u`` and ``x_u`` are ``[n_remote, d]`` tensors of predicted and true
    remote features.  Empty blocks return ``(0.0, 0.0)``.
    """
    if x_u.numel() == 0:
        return 0.0, 0.0
    diff = x_hat_u - x_u
    sse = float(torch.sum(diff * diff).item())
    energy = float(torch.sum(x_u * x_u).item())
    return sse, energy


def cosine_stats(x_hat_u: Tensor, x_u: Tensor) -> tuple[float, int, int, int]:
    """Node-wise cosine sufficient statistics.

    Returns ``(cosine_sum, cosine_count, pred_zero_count, true_zero_count)``.

    Convention (plan §2.3):

    * True zero-norm rows are excluded and counted in ``true_zero_count``.
    * Among the retained rows, a row whose prediction has zero norm contributes
      cosine 0 and is counted in ``pred_zero_count``.
    * ``cosine_sum`` divided by ``cosine_count`` gives the mean cosine for the
      seed once summed across clients.
    """
    if x_u.numel() == 0:
        return 0.0, 0, 0, 0
    true_norm = torch.linalg.norm(x_u, dim=1)
    pred_norm = torch.linalg.norm(x_hat_u, dim=1)

    true_nonzero = true_norm > _EPS
    true_zero_count = int((~true_nonzero).sum().item())
    cosine_count = int(true_nonzero.sum().item())
    if cosine_count == 0:
        return 0.0, 0, 0, true_zero_count

    xh = x_hat_u[true_nonzero]
    xt = x_u[true_nonzero]
    pn = pred_norm[true_nonzero]

    pred_zero = pn <= _EPS
    pred_zero_count = int(pred_zero.sum().item())

    # Cosine is 0 for pred-zero rows; compute the rest normally.
    dot = torch.sum(xh * xt, dim=1)
    denom = pn * true_norm[true_nonzero]
    cos = torch.zeros_like(dot)
    ok = ~pred_zero
    cos[ok] = dot[ok] / denom[ok]
    cosine_sum = float(cos.sum().item())
    return cosine_sum, cosine_count, pred_zero_count, true_zero_count


def support_decomposition(x_hat_u: Tensor, x_u: Tensor) -> tuple[float, float, int, int]:
    """On/off-support squared error decomposition (plan §4).

    Returns ``(on_support_sse, off_support_sse, support_pos_count,
    support_zero_count)`` such that
    ``on_support_sse + off_support_sse == feature_sse`` exactly, because the
    active and inactive coordinate sets partition the feature matrix.
    """
    if x_u.numel() == 0:
        return 0.0, 0.0, 0, 0
    active = x_u != 0
    diff = x_hat_u - x_u
    on = diff * active
    off = x_hat_u * (~active)
    on_sse = float(torch.sum(on * on).item())
    off_sse = float(torch.sum(off * off).item())
    pos = int(active.sum().item())
    zero = int((~active).sum().item())
    return on_sse, off_sse, pos, zero


def _tie_aware_ap(scores: Tensor, labels: Tensor) -> float:
    """Average precision with correct tie handling.

    Ties in ``scores`` (most commonly all-zero predictions) are common for the
    cheap baselines. Breaking them by an arbitrary stable sort order silently
    picks a favorable-or-unfavorable position for the positives and biases the
    score. Instead every tied group is scored at the precision computed *after*
    the whole group has been consumed — the standard tie convention used by
    threshold-based PR curves (e.g. scikit-learn) — which for an all-tied group
    reduces exactly to prevalence, matching the expected value under a uniformly
    random tie-break.
    """
    order = torch.argsort(scores, descending=True)
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    n_pos = sorted_labels.sum()
    if n_pos <= 0:
        return 0.0

    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    group_end = torch.cumsum(counts, dim=0)               # 1-indexed cumulative size
    cum_tp_all = torch.cumsum(sorted_labels, dim=0)
    cum_tp_at_group_end = cum_tp_all[group_end - 1]        # tp through end of each group
    precision_per_group = cum_tp_at_group_end / group_end.to(cum_tp_at_group_end.dtype)
    zero = torch.zeros(1, dtype=cum_tp_at_group_end.dtype, device=cum_tp_at_group_end.device)
    group_tp = cum_tp_at_group_end - torch.cat([zero, cum_tp_at_group_end[:-1]])
    return float((group_tp * precision_per_group).sum().item() / n_pos.item())


def node_macro_ap_stats(x_hat_u: Tensor, x_u: Tensor) -> tuple[float, int]:
    """Node-macro average precision for support prediction (plan §4).

    For each remote node with at least one active coordinate, rank feature
    coordinates by the continuous reconstructed value and compute average
    precision against the binary support ``1[x != 0]``, with tie-aware scoring
    (see ``_tie_aware_ap``). Returns ``(ap_sum, ap_count)`` where the mean AP is
    ``ap_sum / ap_count``.

    Rows with no active coordinate are excluded (undefined AP) and not counted.
    """
    if x_u.numel() == 0:
        return 0.0, 0
    active = x_u != 0
    row_pos = active.sum(dim=1)
    rows = torch.nonzero(row_pos > 0, as_tuple=True)[0]
    if rows.numel() == 0:
        return 0.0, 0

    ap_sum = 0.0
    for r in rows.tolist():
        ap_sum += _tie_aware_ap(x_hat_u[r], active[r].float())
    return ap_sum, int(rows.numel())


# ---------------------------------------------------------------------------
# Cross-boundary aggregate statistics (sparse operator blocks)
# ---------------------------------------------------------------------------


def aggregate_message(p_block: Tensor, x: Tensor) -> Tensor:
    """Apply a (possibly sparse) operator block ``P[B, *]`` to features ``X``.

    ``p_block`` is a ``[n_boundary, n_cols]`` operator restricted to boundary
    rows and either the remote (U) or owned (V) columns.  ``x`` is the matching
    ``[n_cols, d]`` feature block.  Supports both dense and sparse COO tensors;
    sparse is used for large graphs (plan §3.2: no dense adjacency).
    """
    if p_block.is_sparse:
        return torch.sparse.mm(p_block, x)
    return p_block @ x


def aggregate_stats(m_hat: Tensor, m_true: Tensor) -> tuple[float, float]:
    """Return (aggregate_sse, aggregate_target_energy) for a message block.

    ``m_hat = P[B,U] Xhat_U`` and ``m_true = P[B,U] X_U`` are ``[n_boundary, d]``
    tensors.  Empty boundary blocks return ``(0.0, 0.0)``.
    """
    if m_true.numel() == 0:
        return 0.0, 0.0
    diff = m_hat - m_true
    sse = float(torch.sum(diff * diff).item())
    energy = float(torch.sum(m_true * m_true).item())
    return sse, energy


def frobenius(x: Tensor) -> float:
    """Frobenius norm of a tensor as a Python float (0.0 for empty)."""
    if x.numel() == 0:
        return 0.0
    return float(torch.linalg.norm(x).item())


# ---------------------------------------------------------------------------
# Seed-level aggregation from sufficient statistics
# ---------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float | None:
    """Return num/den or None when the denominator is (near) zero.

    ``None`` propagates as an undefined metric rather than a silently-stabilised
    plausible value (plan §13 gate 11).
    """
    if den is None or abs(den) <= _EPS:
        return None
    return num / den


def sum_stats(stats: Iterable[ClientCheckpointStats]) -> ClientCheckpointStats:
    """Field-wise sum of an iterable of per-client stat blocks."""
    total = ClientCheckpointStats()
    for s in stats:
        total = total.add(s)
    return total


def micro_metrics(stats: Sequence[ClientCheckpointStats] | ClientCheckpointStats) -> dict:
    """Seed-level micro metrics derived purely from summed sufficient statistics.

    Accepts either a sequence of per-client stats or an already-summed block.
    Returns a dict with the reported metrics; ratio metrics are ``None`` when
    their denominator is degenerate, and ``n_undefined_*`` flags record which.
    """
    total = stats if isinstance(stats, ClientCheckpointStats) else sum_stats(stats)

    out: dict = {}

    # --- literal feature reconstruction -----------------------------------
    nrmse_sq = _ratio(total.feature_sse, total.feature_target_energy)
    if nrmse_sq is None:
        out["nrmse"] = None
        out["feature_recovery"] = None
        out["feature_target_energy_zero"] = True
    else:
        out["nrmse"] = float(nrmse_sq ** 0.5)
        out["feature_recovery"] = float(100.0 * (1.0 - nrmse_sq))
        out["feature_target_energy_zero"] = False

    # --- support decomposition (satisfies nrmse^2 = E_on + E_off) ----------
    # support_pos_count + support_zero_count == 0 means the decomposition was
    # never computed for this (dataset, checkpoint) — e.g. dense OGBN-Arxiv,
    # which the runner deliberately skips (plan §4: "do not define support AP
    # for dense OGBN-Arxiv features"). Without this guard, untouched sse fields
    # default to 0.0 and silently ratio to a spurious "perfect" e_on=e_off=0.0
    # instead of "not computed".
    support_applicable = (total.support_pos_count + total.support_zero_count) > 0
    out["support_applicable"] = support_applicable
    if support_applicable:
        e_on = _ratio(total.on_support_sse, total.feature_target_energy)
        e_off = _ratio(total.off_support_sse, total.feature_target_energy)
        out["e_on"] = None if e_on is None else float(e_on)
        out["e_off"] = None if e_off is None else float(e_off)
    else:
        out["e_on"] = None
        out["e_off"] = None

    # --- cosine ------------------------------------------------------------
    out["cosine"] = _ratio(total.cosine_sum, total.cosine_count)
    out["cosine_count"] = int(total.cosine_count)
    out["pred_zero_count"] = int(total.pred_zero_count)
    out["true_zero_count"] = int(total.true_zero_count)

    # --- cross-boundary aggregate -----------------------------------------
    agg_sq = _ratio(total.aggregate_sse, total.aggregate_target_energy)
    if agg_sq is None:
        out["agg_nrmse"] = None
        out["agg_recovery"] = None
        out["aggregate_target_energy_zero"] = True
    else:
        out["agg_nrmse"] = float(agg_sq ** 0.5)
        out["agg_recovery"] = float(100.0 * (1.0 - agg_sq))
        out["aggregate_target_energy_zero"] = False

    # --- remote-message share ---------------------------------------------
    out["rho_remote"] = _ratio(
        total.remote_message_fro,
        total.owned_message_fro + total.remote_message_fro,
    )

    # --- node-macro AP -----------------------------------------------------
    out["node_macro_ap"] = _ratio(total.ap_sum, total.ap_count)
    out["ap_count"] = int(total.ap_count)

    # --- exposure / counts -------------------------------------------------
    out["n_owned"] = int(total.n_owned)
    out["n_remote"] = int(total.n_remote)
    out["n_boundary_owned"] = int(total.n_boundary_owned)
    out["n_edges"] = int(total.n_edges)
    out["n_uncovered_remote"] = int(total.n_uncovered_remote)
    return out


def macro_summary(per_client_metric: Sequence[float]) -> dict:
    """Client-macro median and IQR of a per-client scalar metric (plan §9)."""
    vals = [float(v) for v in per_client_metric if v is not None]
    if not vals:
        return {"median": None, "iqr": None, "n": 0}
    t = torch.tensor(vals, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    return {
        "median": float(q[1].item()),
        "iqr": float((q[2] - q[0]).item()),
        "q25": float(q[0].item()),
        "q75": float(q[2].item()),
        "n": len(vals),
    }


def seed_mean_std(seed_scores: Sequence[float]) -> dict:
    """Mean and (population-of-seeds) std of seed-level micro scores (plan §9).

    Uncertainty in this study is across partition seeds, so this operates on a
    list of one micro score per seed.  Uses sample std (ddof=1) when possible.
    """
    vals = [float(v) for v in seed_scores if v is not None]
    n = len(vals)
    if n == 0:
        return {"mean": None, "std": None, "n": 0}
    t = torch.tensor(vals, dtype=torch.float64)
    mean = float(t.mean().item())
    std = float(t.std(unbiased=True).item()) if n > 1 else 0.0
    return {"mean": mean, "std": std, "n": n}
