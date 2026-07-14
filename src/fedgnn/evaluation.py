"""Small, pure classification metrics for federated evaluation.

The functions in this module deliberately do not know about models, Ray, or
PyG.  They accept one-dimensional ``y_true``/``y_pred`` arrays (NumPy arrays,
Python sequences, or tensors exposing ``detach().cpu().numpy()``) and return
only JSON-safe Python values.

``compute_classification_metrics`` computes metrics for one prediction set.
``summarize_client_predictions`` combines client prediction sets and reports:

* micro accuracy: all examples pooled before scoring;
* client macro accuracy: the mean of non-empty client accuracies;
* lower-tail client accuracy: the mean of the lowest 20% of non-empty client
  accuracies by default (at least one client is always included);
* macro-F1: classes present in ``labels`` or in either input are included;
* balanced accuracy: recall averaged over classes with at least one true
  example (classes absent from the true labels are excluded).

Empty inputs and metrics that cannot be defined return ``None`` rather than
``NaN``.  This keeps result dictionaries valid for strict JSON serialization.

``compute_binary_ranking_metrics`` treats label ``1`` as positive when it is
present; otherwise the larger of the two observed labels is positive.  ROC-AUC
uses half credit for tied positive/negative scores.  Average precision scores
distinct score thresholds, so tied scores receive the precision after the
whole tied group (the standard threshold-based convention).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


def _json_scalar(value: Any) -> Any:
    """Convert NumPy scalar identifiers to their Python equivalents."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_array(values: Any, name: str) -> np.ndarray:
    """Convert a prediction/label vector to a one-dimensional NumPy array."""
    # Avoid importing torch just to support tensors.  This also keeps the
    # module usable in lightweight analysis environments.
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    return array


def _validate_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    true = _as_array(y_true, "y_true")
    pred = _as_array(y_pred, "y_pred")
    if len(true) != len(pred):
        raise ValueError(
            f"y_true and y_pred must have the same length; got {len(true)} and {len(pred)}"
        )
    return true, pred


def _label_values(true: np.ndarray, pred: np.ndarray, labels: Iterable[Any] | None) -> list[Any]:
    if labels is not None:
        # Preserve caller order while removing duplicates.  This supports
        # integer labels and ordinary string labels without assuming ordering.
        result: list[Any] = []
        for label in labels:
            if label not in result:
                result.append(label)
        return result
    if true.size == 0 and pred.size == 0:
        return []
    # np.unique gives deterministic class order and works for the scalar label
    # types normally used by classification datasets.
    return np.unique(np.concatenate((true, pred))).tolist()


def _accuracy(true: np.ndarray, pred: np.ndarray) -> float | None:
    if true.size == 0:
        return None
    return float(np.mean(true == pred))


def _macro_f1(true: np.ndarray, pred: np.ndarray, labels: list[Any]) -> float | None:
    if true.size == 0 or not labels:
        return None
    scores: list[float] = []
    for label in labels:
        true_positive = int(np.sum((true == label) & (pred == label)))
        false_positive = int(np.sum((true != label) & (pred == label)))
        false_negative = int(np.sum((true == label) & (pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        # Match the usual zero_division=0 convention: an absent class, or a
        # class with no correctly predicted examples, contributes zero.
        scores.append(2.0 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores))


def _balanced_accuracy(true: np.ndarray, pred: np.ndarray, labels: list[Any]) -> float | None:
    if true.size == 0:
        return None
    recalls: list[float] = []
    for label in labels:
        support = int(np.sum(true == label))
        if support == 0:
            # Balanced accuracy is the mean recall over observed classes.  A
            # predicted-only class has no recall and must not dilute the score.
            continue
        recalls.append(float(np.sum((true == label) & (pred == label))) / support)
    return float(np.mean(recalls)) if recalls else None


def _binary_positive_mask(y_true: np.ndarray) -> np.ndarray | None:
    """Return a positive-class mask, or ``None`` for empty/one-class labels."""
    if y_true.size == 0:
        return None
    labels = np.unique(y_true)
    if labels.size != 2:
        return None
    # Classification datasets conventionally use 0/1.  The fallback keeps
    # arbitrary binary labels useful without adding a positive-label argument.
    positive = 1 if np.any(labels == 1) else labels[-1]
    return y_true == positive


def compute_binary_ranking_metrics(y_true: Any, y_score: Any) -> dict[str, float | None]:
    """Compute tie-aware ROC-AUC and average precision for binary labels.

    ``y_score`` is a one-dimensional score for the positive class, not a
    hard-label prediction.  Empty inputs, one-class labels, and labels with no
    positive/negative examples return ``None`` for both metrics.  Mismatched
    lengths, non-vector inputs, and non-finite scores raise ``ValueError``.
    """
    true = _as_array(y_true, "y_true")
    score = _as_array(y_score, "y_score")
    if len(true) != len(score):
        raise ValueError(
            f"y_true and y_score must have the same length; got {len(true)} and {len(score)}"
        )
    try:
        finite_scores = np.isfinite(score)
    except TypeError as exc:
        raise ValueError("y_score must contain numeric values") from exc
    if not bool(np.all(finite_scores)):
        raise ValueError("y_score must contain only finite values")

    positive_mask = _binary_positive_mask(true)
    if positive_mask is None:
        return {"roc_auc": None, "average_precision": None}
    n_positive = int(np.sum(positive_mask))
    n_negative = int(true.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return {"roc_auc": None, "average_precision": None}

    # Rank-sum AUC with average ranks for ties.  This is equivalent to giving
    # each positive-vs-negative tie half credit, without an O(P*N) matrix.
    order_ascending = np.argsort(score, kind="mergesort")
    sorted_scores = score[order_ascending]
    ranks = np.empty(score.size, dtype=float)
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order_ascending[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(np.sum(ranks[positive_mask]))
    roc_auc = (
        positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)

    # Threshold-based AP: sort high scores first, and add precision multiplied
    # by the recall gained at each distinct score threshold.  Grouping ties is
    # essential; sorting tied examples arbitrarily would make AP unstable.
    order_descending = np.argsort(-score, kind="mergesort")
    sorted_positive = positive_mask[order_descending]
    sorted_desc_scores = score[order_descending]
    true_positive_total = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < sorted_desc_scores.size:
        end = start + 1
        while end < sorted_desc_scores.size and sorted_desc_scores[end] == sorted_desc_scores[start]:
            end += 1
        true_positive_total += int(np.sum(sorted_positive[start:end]))
        precision = true_positive_total / end
        recall = true_positive_total / n_positive
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end

    return {
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
    }


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    labels: Iterable[Any] | None = None,
    y_score: Any | None = None,
) -> dict[str, Any]:
    """Compute JSON-safe metrics for one set of classification predictions.

    ``labels`` is optional.  If supplied, it defines the macro-F1 label set;
    otherwise labels occurring in either input are used.  Balanced accuracy
    always excludes labels with zero true support.
    """
    true, pred = _validate_pair(y_true, y_pred)
    label_values = _label_values(true, pred, labels)
    metrics = {
        "accuracy": _accuracy(true, pred),
        "macro_f1": _macro_f1(true, pred, label_values),
        "balanced_accuracy": _balanced_accuracy(true, pred, label_values),
        "n_samples": int(true.size),
        "n_classes": int(len(label_values)),
    }
    if y_score is not None:
        metrics.update(compute_binary_ranking_metrics(true, y_score))
    return metrics


def _client_items(client_predictions: Any) -> list[tuple[Any, Any, Any]]:
    """Normalize supported client input forms to ``(client_id, true, pred)``."""
    if isinstance(client_predictions, Mapping):
        items = list(client_predictions.items())
        return [(client_id, pair[0], pair[1]) for client_id, pair in items]
    if isinstance(client_predictions, (str, bytes)) or not isinstance(client_predictions, Sequence):
        raise TypeError("client_predictions must be a mapping or sequence of (y_true, y_pred) pairs")
    return [(index, pair[0], pair[1]) for index, pair in enumerate(client_predictions)]


def summarize_client_predictions(
    client_predictions: Mapping[Any, tuple[Any, Any]] | Sequence[tuple[Any, Any]],
    *,
    lower_tail_fraction: float = 0.2,
    labels: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Summarize global and client-level classification metrics.

    Each client value is a ``(y_true, y_pred)`` pair.  Empty clients remain in
    ``per_client_metrics`` with ``n_samples=0`` but are excluded from macro and
    lower-tail client aggregates.  ``lower_tail_fraction`` must be in ``(0, 1]``.
    """
    if not 0.0 < lower_tail_fraction <= 1.0:
        raise ValueError("lower_tail_fraction must be in the interval (0, 1]")

    normalized = _client_items(client_predictions)
    # Materialize one-shot label iterables because the same label set is used
    # once per client and once again for the pooled metrics.
    label_values = list(labels) if labels is not None else None
    client_metrics: list[dict[str, Any]] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    client_accuracies: list[float] = []

    for client_id, y_true, y_pred in normalized:
        true, pred = _validate_pair(y_true, y_pred)
        metrics = compute_classification_metrics(true, pred, labels=label_values)
        metrics["client_id"] = _json_scalar(client_id)
        client_metrics.append(metrics)
        if true.size:
            all_true.append(true)
            all_pred.append(pred)
            client_accuracies.append(float(metrics["accuracy"]))

    if all_true:
        pooled_true = np.concatenate(all_true)
        pooled_pred = np.concatenate(all_pred)
    else:
        pooled_true = np.asarray([], dtype=float)
        pooled_pred = np.asarray([], dtype=float)
    pooled = compute_classification_metrics(pooled_true, pooled_pred, labels=label_values)

    if client_accuracies:
        sorted_accuracies = sorted(client_accuracies)
        tail_count = max(1, int(math.ceil(lower_tail_fraction * len(sorted_accuracies))))
        client_macro = float(np.mean(client_accuracies))
        lower_tail = float(np.mean(sorted_accuracies[:tail_count]))
    else:
        client_macro = None
        lower_tail = None

    return {
        "global_micro_accuracy": pooled["accuracy"],
        "client_macro_accuracy": client_macro,
        "lower_tail_accuracy": lower_tail,
        "macro_f1": pooled["macro_f1"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "per_client_metrics": client_metrics,
        "n_clients": int(len(normalized)),
        "n_nonempty_clients": int(len(client_accuracies)),
        "n_samples": pooled["n_samples"],
        "n_classes": pooled["n_classes"],
    }


__all__ = [
    "compute_binary_ranking_metrics",
    "compute_classification_metrics",
    "summarize_client_predictions",
]
