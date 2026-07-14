"""Tests for the recursive, file-based pairing verifier."""

import json

from scripts.verify_pairing import format_report, main, verify_pairing


METHODS = ("method_a", "method_b")


def _write_run(root, name, *, method, status="success", partition_hash="p0", extra_result=None, config_extra=None):
    path = root / name
    path.mkdir(parents=True)
    config = {
        "dataset": "Cora",
        "method": method,
        "model": "GCN",
        "beta": 1.0,
        "num_clients": 2,
        "num_rounds": 1,
        "epochs": 1,
        "lr": 0.1,
        "optimizer": "SGD",
        "decay": 0.0,
        "hop": 1,
        "use_pe": False,
        "partition_label_policy": "all_nodes",
        "aggregation": "fedavg_weighted",
        "evaluation_checkpoint": "best_validation",
        "experiment_seed": 4,
        "data_split_seed": 4,
        "partition_seed": 5,
        "model_init_seed": 6,
    }
    if config_extra:
        config.update(config_extra)
    (path / "config.yaml").write_text(
        "\n".join(f"{key}: {json.dumps(value)}" for key, value in config.items()) + "\n"
    )
    result = {
        "status": status,
        "error": None if status == "success" else "training failed",
        "dataset": "Cora",
        "method": method,
        "split_hash": "s0",
        "partition_hash": partition_hash,
        "model_init_hash": "m0",
        "seed_bundle": {"data_split": 4, "partition": 5, "model_init": 6},
    }
    if extra_result:
        result.update(extra_result)
    (path / "result.json").write_text(json.dumps(result))
    return path


def test_recursive_successful_pairs_pass(tmp_path):
    _write_run(tmp_path / "nested", "a", method="method_a")
    _write_run(tmp_path / "nested", "b", method="method_b")

    report = verify_pairing(
        tmp_path,
        methods=METHODS,
        pairing_fields=("dataset", "beta", "num_clients", "model"),
    )

    assert report.ok
    assert len(report.successful_runs) == 2
    assert report.groups[0]["methods"] == ["method_a", "method_b"]
    assert report.missing == []
    assert report.mismatches == []


def test_missing_duplicate_mismatch_failed_and_malformed_are_reported(tmp_path):
    _write_run(tmp_path, "good-a", method="method_a")
    _write_run(tmp_path, "duplicate-a", method="method_a")
    _write_run(tmp_path, "mismatch-b", method="method_b", partition_hash="different")
    _write_run(tmp_path, "failed", method="method_b", status="failure")
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "config.yaml").write_text("dataset: Cora\nmethod: method_a\n")
    (malformed / "result.json").write_text("{not json")

    # The mismatch is within one key group because partition_hash is not a
    # pairing-key field here.
    report = verify_pairing(
        tmp_path,
        methods=METHODS,
        pairing_fields=("dataset", "beta", "num_clients", "model"),
    )

    assert not report.ok
    assert len(report.duplicates) == 1
    assert report.duplicates[0]["method"] == "method_a"
    assert len(report.mismatches) == 1
    assert report.mismatches[0]["field"] == "partition_hash"
    assert report.failures[0]["path"].endswith("failed")
    assert report.malformed[0]["path"].endswith("malformed")
    text = format_report(report)
    assert "missing cells: 0" in text
    assert "duplicate cells: 1" in text
    assert "failed runs: 1" in text


def test_missing_method_cell_is_reported(tmp_path):
    _write_run(tmp_path, "only-a", method="method_a")
    report = verify_pairing(
        tmp_path,
        methods=METHODS,
        pairing_fields=("dataset", "beta", "num_clients", "model"),
    )
    assert report.missing == [
        {
            "key": {"dataset": "Cora", "beta": 1.0, "num_clients": 2, "model": "GCN"},
            "methods": ["method_b"],
        }
    ]


def test_cli_json_output_and_nonzero_on_incomplete_panel(tmp_path, capsys):
    _write_run(tmp_path, "only-a", method="method_a")
    code = main(
        [
            str(tmp_path),
            "--methods",
            "method_a,method_b",
            "--pairing-key",
            "dataset,beta,num_clients,model",
            "--json",
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["missing"][0]["methods"] == ["method_b"]


def test_missing_shared_fields_are_not_treated_as_matching(tmp_path):
    first = _write_run(tmp_path, "a", method="method_a")
    second = _write_run(tmp_path, "b", method="method_b")
    for path in (first, second):
        payload = json.loads((path / "result.json").read_text())
        payload.pop("partition_hash", None)
        (path / "result.json").write_text(json.dumps(payload))

    report = verify_pairing(
        tmp_path,
        methods=METHODS,
        pairing_fields=("dataset", "beta", "num_clients", "model"),
    )
    assert not report.ok
    assert report.missing_shared == [
        {
            "key": {"dataset": "Cora", "beta": 1.0, "num_clients": 2, "model": "GCN"},
            "field": "partition_hash",
            "methods": ["method_a", "method_b"],
        }
    ]


def test_simple_result_metadata_hashes_are_checked(tmp_path):
    _write_run(tmp_path, "a", method="method_a")
    _write_run(tmp_path, "b", method="method_b")
    for name, value in (("a", "p0"), ("b", "different")):
        path = tmp_path / name / "result.json"
        payload = json.loads(path.read_text())
        payload.pop("partition_hash", None)
        payload["metadata"] = {"scientific_hashes": {"partition_hash": value}}
        path.write_text(json.dumps(payload))

    report = verify_pairing(
        tmp_path,
        methods=METHODS,
        pairing_fields=("dataset", "beta", "num_clients", "model"),
    )
    assert not report.ok
    assert report.mismatches[0]["field"] == "partition_hash"
