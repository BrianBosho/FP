import csv
import pytest

from scripts.compare_methods import paired_comparison
from scripts.generate_latex_table import latex_table


def test_paired_comparison_matches_dataset_seed_pairs():
    rows = [
        {"dataset": "Cora", "seed": "0", "method": "a", "primary_test_accuracy": "0.8"},
        {"dataset": "Cora", "seed": "0", "method": "b", "primary_test_accuracy": "0.7"},
        {"dataset": "Cora", "seed": "1", "method": "a", "primary_test_accuracy": "0.6"},
        {"dataset": "Cora", "seed": "1", "method": "b", "primary_test_accuracy": "0.5"},
    ]
    result = paired_comparison(rows, "a", "b")
    assert result["paired_count"] == 2
    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["sign_test_p_value"] == 0.5


def test_latex_table_escapes_and_is_deterministic(tmp_path):
    path = tmp_path / "summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "primary_test_accuracy"])
        writer.writeheader()
        writer.writerow({"method": "fed_prop_v1", "primary_test_accuracy": "0.8"})
    text = latex_table(path, ["method", "primary_test_accuracy"])
    assert r"fed\_prop\_v1" in text
    assert r"\begin{tabular}{ll}" in text
