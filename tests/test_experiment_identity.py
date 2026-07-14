from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.fedgnn.experiments.identity import (
    CanonicalizationError,
    canonical_hash,
    canonical_json,
    make_condition_id,
    make_run_id,
)


def test_canonical_hash_is_order_independent_and_omegaconf_compatible():
    left = {"model": {"layers": 2, "dropout": 0.5}, "seeds": [1, 2]}
    right = OmegaConf.create(
        {"seeds": [1, 2], "model": {"dropout": 0.5, "layers": 2}}
    )
    assert canonical_hash(left) == canonical_hash(right)
    assert canonical_json({"items": (1, 2)}) == canonical_json({"items": [1, 2]})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_float_is_rejected_at_any_depth(bad):
    with pytest.raises(CanonicalizationError, match="non-finite float"):
        canonical_hash({"outer": [0.0, {"bad": bad}]})


@pytest.mark.parametrize("bad", [{1, 2}, Path("relative/path"), b"bytes"])
def test_unsupported_types_are_rejected_explicitly(bad):
    with pytest.raises(CanonicalizationError, match="unsupported value"):
        canonical_hash({"bad": bad})


def test_non_string_mapping_keys_are_rejected():
    with pytest.raises(CanonicalizationError, match="mapping key"):
        canonical_hash({1: "not-stable"})


def test_condition_id_ignores_output_and_orchestration_fields_recursively():
    base = {
        "dataset": "Cora",
        "method": "fedprop_adjacency_v1",
        "training": {"lr": 0.1, "epochs": 3, "device": "cpu"},
        "seeds": {"partition": 3, "model_init": 4},
        "results_dir": "/tmp/one",
        "max_concurrent_clients": 1,
    }
    moved = {
        **base,
        "results_dir": "/different/machine",
        "max_concurrent_clients": 8,
        "training": {**base["training"], "device": "cuda"},
    }
    assert make_condition_id("paper", base) == make_condition_id("paper", moved)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("dataset", "Citeseer"),
        ("method", "fedprop_diffusion_v1"),
        ("seeds", {"partition": 30, "model_init": 4}),
        ("training", {"lr": 0.2, "epochs": 3}),
    ],
)
def test_scientific_changes_change_condition_id(field, changed):
    base = {
        "dataset": "Cora",
        "method": "fedprop_adjacency_v1",
        "training": {"lr": 0.1, "epochs": 3},
        "seeds": {"partition": 3, "model_init": 4},
    }
    altered = {**base, field: changed}
    assert make_condition_id("paper", base) != make_condition_id("paper", altered)


def test_run_id_tracks_execution_identity_but_not_output_location():
    condition_id = make_condition_id("paper", {"dataset": "Cora", "seed": 0})
    base = {
        "git_commit": "a" * 40,
        "environment_hash": "env-a",
        "partition_hash": "partition-a",
        "output_dir": "/tmp/a",
    }
    moved = {**base, "output_dir": "/tmp/b", "device": "cuda"}
    changed_code = {**base, "git_commit": "b" * 40}
    assert make_run_id("paper", condition_id, base) == make_run_id(
        "paper", condition_id, moved
    )
    assert make_run_id("paper", condition_id, base) != make_run_id(
        "paper", condition_id, changed_code
    )


def test_ids_reject_unsafe_study_components_and_bad_digest_lengths():
    with pytest.raises(ValueError, match="study_id"):
        make_condition_id("../paper", {})
    with pytest.raises(ValueError, match="digest_length"):
        make_condition_id("paper", {}, digest_length=8)
