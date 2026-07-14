"""Focused tests for the dependency-light federated evaluation contract."""

import pytest
import torch

from src.fedgnn.evaluation import (
    compute_binary_ranking_metrics,
    compute_classification_metrics,
    summarize_client_predictions,
)


def test_single_set_metrics_and_explicit_labels():
    metrics = compute_classification_metrics(
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([0, 1, 1, 1]),
        labels=[0, 1, 2],
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    # F1(0) = 2/3, F1(1) = 0.8, and absent class 2 contributes zero.
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 3)
    # Class 0 recall is 1/2 and class 1 recall is 1.
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["n_samples"] == 4
    assert metrics["n_classes"] == 3
    assert all(type(value) is not torch.Tensor for value in metrics.values())


def test_client_macro_micro_and_lower_tail():
    summary = summarize_client_predictions(
        {
            "good": ([0, 1], [0, 1]),
            "mixed": ([0, 1], [0, 0]),
            "bad": ([0, 1], [1, 0]),
        },
        lower_tail_fraction=1 / 3,
    )

    # Pooled: 3 correct out of 6. Client accuracies are 1, .5, and 0.
    assert summary["global_micro_accuracy"] == pytest.approx(3 / 6)
    assert summary["client_macro_accuracy"] == pytest.approx(0.5)
    assert summary["lower_tail_accuracy"] == pytest.approx(0.0)
    assert summary["n_clients"] == 3
    assert summary["n_nonempty_clients"] == 3
    assert [row["client_id"] for row in summary["per_client_metrics"]] == [
        "good",
        "mixed",
        "bad",
    ]


def test_empty_clients_are_excluded_from_client_aggregates():
    summary = summarize_client_predictions(
        [([], []), ([0, 1], [0, 1]), ([], [])]
    )

    assert summary["global_micro_accuracy"] == pytest.approx(1.0)
    assert summary["client_macro_accuracy"] == pytest.approx(1.0)
    assert summary["lower_tail_accuracy"] == pytest.approx(1.0)
    assert summary["n_clients"] == 3
    assert summary["n_nonempty_clients"] == 1
    assert summary["per_client_metrics"][0]["accuracy"] is None
    assert summary["per_client_metrics"][0]["macro_f1"] is None


def test_all_empty_inputs_return_none_not_nan():
    metrics = compute_classification_metrics([], [])
    assert metrics["accuracy"] is None
    assert metrics["macro_f1"] is None
    assert metrics["balanced_accuracy"] is None

    summary = summarize_client_predictions({"empty": ([], [])})
    assert summary["global_micro_accuracy"] is None
    assert summary["client_macro_accuracy"] is None
    assert summary["lower_tail_accuracy"] is None
    assert summary["macro_f1"] is None
    assert summary["balanced_accuracy"] is None


def test_balanced_accuracy_excludes_predicted_only_class():
    # Class 2 appears only in predictions. It is included in macro-F1 when
    # labels are inferred, but has no true support and is excluded from BA.
    metrics = compute_classification_metrics([0, 1], [0, 2])
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx((1 + 0 + 0) / 3)


def test_invalid_shapes_lengths_and_tail_fraction_fail_loudly():
    with pytest.raises(ValueError, match="same length"):
        compute_classification_metrics([0, 1], [0])
    with pytest.raises(ValueError, match="one-dimensional"):
        compute_classification_metrics([[0, 1]], [[0, 1]])
    with pytest.raises(ValueError, match="interval"):
        summarize_client_predictions([([0], [0])], lower_tail_fraction=0)


def test_binary_ranking_perfect_scores_and_classification_optional_path():
    y_true = [0, 1, 0, 1]
    y_score = [0.1, 0.9, 0.2, 0.8]
    ranking = compute_binary_ranking_metrics(torch.tensor(y_true), torch.tensor(y_score))
    assert ranking["roc_auc"] == pytest.approx(1.0)
    assert ranking["average_precision"] == pytest.approx(1.0)

    metrics = compute_classification_metrics(y_true, [0, 1, 0, 0], y_score=y_score)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)


def test_binary_ranking_ties_use_half_auc_and_grouped_average_precision():
    # One positive and one negative at the same threshold: both metrics are
    # defined by the tied threshold rather than arbitrary stable-sort order.
    tied = compute_binary_ranking_metrics([1, 0], [0.5, 0.5])
    assert tied["roc_auc"] == pytest.approx(0.5)
    assert tied["average_precision"] == pytest.approx(0.5)

    # AP = (1/2)*1 + (1/2)*(2/3) for positives at ranks 1 and 3.
    hand = compute_binary_ranking_metrics([1, 0, 1], [0.9, 0.8, 0.1])
    assert hand["roc_auc"] == pytest.approx(0.5)
    assert hand["average_precision"] == pytest.approx(5 / 6)


def test_binary_ranking_empty_and_one_class_are_undefined():
    assert compute_binary_ranking_metrics([], []) == {
        "roc_auc": None,
        "average_precision": None,
    }
    assert compute_binary_ranking_metrics([1, 1], [0.1, 0.2]) == {
        "roc_auc": None,
        "average_precision": None,
    }
    metrics = compute_classification_metrics([1, 1], [1, 1], y_score=[0.1, 0.2])
    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None


def test_binary_ranking_rejects_bad_scores():
    with pytest.raises(ValueError, match="same length"):
        compute_binary_ranking_metrics([0, 1], [0.5])
    with pytest.raises(ValueError, match="finite"):
        compute_binary_ranking_metrics([0, 1], [0.5, float("nan")])
