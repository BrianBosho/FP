"""Tests for the dependency-free B3 result summarizer."""

import csv
import io
import json

from scripts.summarize_results import FIELDNAMES, read_results, summarize_results, write_csv


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_reads_nested_simple_metrics_and_counts_failures(tmp_path):
    _write(
        tmp_path / "run_a" / "result.json",
        {
            "status": "success",
            "dataset": "Cora",
            "method": "adjacency",
            "seed_bundle": {"partition": 3},
            "metrics": {
                "test_accuracy": 0.8,
                "best_round": 2,
                "evaluation": {
                    "client_test": {
                        "global_micro_accuracy": 0.8,
                        "client_macro_accuracy": 0.75,
                        "lower_tail_accuracy": 0.6,
                        "macro_f1": 0.7,
                        "balanced_accuracy": 0.72,
                    }
                },
            },
        },
    )
    _write(tmp_path / "run_b" / "result.json", {"status": "failure", "error": "boom"})
    (tmp_path / "run_c").mkdir()
    (tmp_path / "run_c" / "result.json").write_text("{broken", encoding="utf-8")

    rows, counts = read_results(tmp_path)
    assert counts == {"scanned": 3, "successful": 1, "failed": 1, "malformed": 1}
    assert rows[0]["seed"] == 3
    assert rows[0]["primary_test_accuracy"] == 0.8
    assert rows[0]["client_macro_accuracy"] == 0.75
    assert rows[0]["macro_f1"] == 0.7
    assert rows[1]["status"] == "failure"


def test_output_csv_has_authoritative_header_and_summary(tmp_path, capsys):
    _write(tmp_path / "run" / "result.json", {"status": "success", "dataset": "Cora", "method": "zero_hop_owned_only"})
    output = tmp_path / "summary.csv"
    counts = summarize_results(tmp_path, output)

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == FIELDNAMES
    assert rows[0]["status"] == "success"
    assert counts["successful"] == 1
    assert "summary:" in capsys.readouterr().err


def test_empty_results_still_emit_header():
    handle = io.StringIO()
    write_csv([], handle)
    assert handle.getvalue().splitlines() == [",".join(FIELDNAMES)]
