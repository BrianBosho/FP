from pathlib import Path

import pytest

from src.fedgnn.experiments.study import (
    PRIMARY_METHODS,
    StudyValidationError,
    expand_study,
    load_study,
)


def _write_study(path: Path, *, methods=None, role="confirmatory", protocol="") -> Path:
    methods = methods or ["fedprop_adjacency_v1"]
    rendered_methods = "\n".join(f"    - {method}" for method in methods)
    path.write_text(
        f"""
schema_version: 1
study_id: test_study
study_type: downstream
role: {role}
matrix:
  dataset: [Cora]
  method:
{rendered_methods}
  model: [GCN]
  num_clients: [2]
  beta: [1.0]
  hop: [1]
  seed: [0, 1]
overrides:
  num_rounds: 1
  epochs: 1
  use_wandb: false
{protocol}
""".lstrip(),
        encoding="utf-8",
    )
    return path


def test_confirmatory_ablation_does_not_require_unrelated_methods(tmp_path):
    document = load_study(_write_study(tmp_path / "ablation.yaml"))
    conditions = expand_study(document)
    assert len(conditions) == 2
    assert {condition.requested["seed"] for condition in conditions} == {0, 1}
    assert all(condition.resolved["repetitions"] == 1 for condition in conditions)
    assert all(condition.resolved["seed_bundle"]["partition"] in {0, 1} for condition in conditions)


def test_protocol_can_require_complete_six_method_coverage(tmp_path):
    required = "\n".join(f"      - {method}" for method in sorted(PRIMARY_METHODS))
    protocol = f"protocol:\n  required_methods:\n{required}\n"
    path = _write_study(
        tmp_path / "closure.yaml",
        methods=sorted(PRIMARY_METHODS - {"full_features_augmented"}),
        protocol=protocol,
    )
    with pytest.raises(StudyValidationError, match="full_features_augmented"):
        load_study(path)


@pytest.mark.parametrize("seed_yaml", ["[]", "[0, 0]", "[true]", "[0.5]"])
def test_seed_schedule_is_explicit_unique_integers(tmp_path, seed_yaml):
    path = _write_study(tmp_path / "bad_seed.yaml")
    text = path.read_text(encoding="utf-8").replace("seed: [0, 1]", f"seed: {seed_yaml}")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(StudyValidationError):
        load_study(path)


def test_matrix_expansion_is_deterministic(tmp_path):
    path = _write_study(
        tmp_path / "study.yaml",
        methods=["zero_hop_owned_only", "fedprop_adjacency_v1"],
        role="smoke",
    )
    first = [condition.requested for condition in expand_study(path)]
    second = [condition.requested for condition in expand_study(path)]
    assert first == second
    assert len(first) == 4
