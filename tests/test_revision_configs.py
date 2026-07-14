"""Static checks for the frozen strict-L1 revision matrix."""

from pathlib import Path

from scripts.validate_revision_configs import validate_config


REPO_ROOT = Path(__file__).resolve().parents[1]
REVISION = REPO_ROOT / "configs" / "revision"


def test_complete_revision_matrix_has_exact_declared_size():
    primary = [
        REVISION / "cora_l1_closure.yaml",
        REVISION / "ogbn_arxiv_l1_closure.yaml",
        REVISION / "pubmed_l1_closure.yaml",
        REVISION / "citeseer_l1_closure.yaml",
    ]
    diagnostic = REVISION / "pubmed_beta10_diagnostic.yaml"

    assert sum(validate_config(path)["conditions"] for path in primary) == 420
    assert validate_config(diagnostic)["conditions"] == 60


def test_smoke_config_remains_valid_but_is_not_part_of_closure_count():
    report = validate_config(REVISION / "cora_l1_smoke.yaml")
    assert report["tier"] == "smoke"
    assert report["conditions"] == 6
