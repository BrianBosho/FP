"""Tests for the deliberately small sequential sweep wrapper."""

import json
import yaml

from scripts.run_sweep import expand_sweep, run_sweep, successful_match
from src.fedgnn.simple_cli import _resolve_config


def test_expand_sweep_is_cartesian_and_sorted_by_key():
    configs = expand_sweep(
        {
            "dataset": "Cora",
            "sweep": {"seed": [0, 1], "method": ["a", "b"]},
        }
    )
    assert [(config["method"], config["seed"]) for config in configs] == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
        ("b", 1),
    ]


def test_dry_run_does_not_invoke_fedprop_or_create_files(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "sweep.yaml"
    config_path.write_text("dataset: Cora\nsweep:\n  seed: [0, 1]\n")
    calls = []
    monkeypatch.setattr("scripts.run_sweep.subprocess.run", lambda *args, **kwargs: calls.append(args))

    assert run_sweep(config_path, tmp_path / "out", dry_run=True) == 0
    assert calls == []
    assert not (tmp_path / "out").exists()
    assert "run_0001_seed-0" in capsys.readouterr().out


def test_resume_skips_only_matching_success(tmp_path, monkeypatch):
    config_path = tmp_path / "sweep.yaml"
    config_path.write_text("dataset: Cora\nsweep:\n  seed: [0, 1]\n")
    out = tmp_path / "out"
    first = out / "run_0001_seed-0"
    first.mkdir(parents=True)
    (first / "config.yaml").write_text("dataset: Cora\nseed: 0\n")
    (first / "result.json").write_text(json.dumps({"status": "success"}))

    calls = []
    monkeypatch.setattr(
        "scripts.run_sweep.subprocess.run",
        lambda command, check: calls.append(command) or type("Done", (), {"returncode": 0})(),
    )
    assert run_sweep(config_path, out, fedprop_command="fedprop") == 0
    assert len(calls) == 1
    assert "run_0002_seed-1" in calls[0][-1]


def test_resume_uses_effective_zero_hop_and_ignores_execution_backend(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    saved = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "hop": 1,
            "num_clients": 10,
            "client_execution": "sequential",
        }
    )
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved))
    (run_dir / "result.json").write_text('{"status": "success"}\n')
    assert successful_match(
        run_dir,
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "hop": 1,
            "num_clients": 10,
            "client_execution": "ray",
            "max_concurrent_clients": 10,
        },
    )


def test_failure_is_rerun_and_keep_going_controls_remaining_conditions(tmp_path, monkeypatch):
    config_path = tmp_path / "sweep.yaml"
    config_path.write_text("dataset: Cora\nsweep:\n  seed: [0, 1]\n")
    calls = []
    monkeypatch.setattr(
        "scripts.run_sweep.subprocess.run",
        lambda command, check: calls.append(command) or type("Done", (), {"returncode": 1})(),
    )
    assert run_sweep(config_path, tmp_path / "out", keep_going=False) == 1
    assert len(calls) == 1
    assert run_sweep(config_path, tmp_path / "out2", keep_going=True) == 1
    assert len(calls) == 3
