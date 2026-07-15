"""Tests for the optional, script-level bounded sweep launcher."""

import json
from types import SimpleNamespace

from scripts.run_sweep_parallel import (
    GPUState,
    PendingCondition,
    choose_gpu,
    log_wandb,
    parse_gpu_query,
    run_parallel_sweep,
)


def test_parse_gpu_query_ignores_malformed_rows():
    states = parse_gpu_query("0, 4096, 8192, 4096\nbad\n1, nope, 1, 2\n")
    assert states == [GPUState(index="0", free_mb=4096, total_mb=8192, used_mb=4096)]


def test_choose_gpu_respects_reservations_and_threshold():
    config = {"device": "cuda"}
    states = [
        GPUState("0", free_mb=8000),
        GPUState("1", free_mb=12000),
    ]
    assert choose_gpu(config, states, {"1": 1}, 7000) == "0"
    assert choose_gpu(config, states, {"0": 1, "1": 1}, 7000) is None
    assert choose_gpu({"device": "cpu"}, states, {}, 7000) is None


def test_choose_gpu_allows_sharing_up_to_max_concurrent():
    config = {"device": "cuda"}
    states = [GPUState("0", free_mb=8000)]
    assert choose_gpu(config, states, {"0": 1}, 7000, max_concurrent=2) == "0"
    assert choose_gpu(config, states, {"0": 2}, 7000, max_concurrent=2) is None


def test_dry_run_does_not_create_output(tmp_path, capsys):
    config = tmp_path / "sweep.yaml"
    config.write_text("dataset: Cora\nsweep:\n  seed: [0, 1]\n", encoding="utf-8")
    output = tmp_path / "out"
    assert run_parallel_sweep(config, output, dry_run=True) == 0
    assert not output.exists()
    assert "run_0001_seed-0" in capsys.readouterr().out


def test_cpu_conditions_are_bounded_and_leave_process_logs(tmp_path):
    config = tmp_path / "sweep.yaml"
    config.write_text("dataset: Cora\nsweep:\n  seed: [0, 1]\n", encoding="utf-8")
    output = tmp_path / "out"
    # The fake command accepts the appended --config/--output arguments and
    # exits successfully without importing the ML stack.
    command = "python -c 'import sys; sys.exit(0)'"
    assert run_parallel_sweep(
        config,
        output,
        command=command,
        max_workers=2,
        poll_seconds=0.01,
    ) == 0
    runs = sorted(output.glob("run_*"))
    assert len(runs) == 2
    assert all((run / "process.stdout.log").exists() for run in runs)
    assert all((run / "process.stderr.log").exists() for run in runs)


def test_retry_archives_stale_append_only_artifacts(tmp_path):
    config = tmp_path / "sweep.yaml"
    config.write_text("dataset: Cora\nsweep:\n  seed: [0]\n", encoding="utf-8")
    run_dir = tmp_path / "out" / "run_0001_seed-0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.csv").write_text("round,loss\n1,9.9\n", encoding="utf-8")
    (run_dir / "client_metrics.csv").write_text("stale\n", encoding="utf-8")
    (run_dir / "result.json").write_text('{"status":"failure"}\n', encoding="utf-8")

    assert run_parallel_sweep(
        config,
        tmp_path / "out",
        command="python -c 'import sys; sys.exit(0)'",
        poll_seconds=0.01,
    ) == 0

    assert not (run_dir / "metrics.csv").exists()
    assert not (run_dir / "client_metrics.csv").exists()
    assert not (run_dir / "result.json").exists()
    histories = list((run_dir / "attempt_history").iterdir())
    assert len(histories) == 1
    assert (histories[0] / "metrics.csv.previous").read_text(encoding="utf-8") == "round,loss\n1,9.9\n"
    assert (histories[0] / "client_metrics.csv.previous").read_text(encoding="utf-8") == "stale\n"
    assert not list(run_dir.rglob("result.json"))


def test_multiple_configs_share_output_root_and_scheduler(tmp_path):
    cora = tmp_path / "cora.yaml"
    pubmed = tmp_path / "pubmed.yaml"
    cora.write_text("dataset: Cora\nsweep:\n  seed: [0]\n", encoding="utf-8")
    pubmed.write_text("dataset: Pubmed\nsweep:\n  seed: [0]\n", encoding="utf-8")
    output = tmp_path / "out"
    command = "python -c 'import sys; sys.exit(0)'"
    assert run_parallel_sweep(
        [cora, pubmed],
        output,
        command=command,
        max_workers=2,
        poll_seconds=0.01,
    ) == 0
    assert (output / "cora" / "run_0001_seed-0").is_dir()
    assert (output / "pubmed" / "run_0001_seed-0").is_dir()
    assert (output / "cora" / ".sweep_configs" / "0001.yaml").exists()
    assert (output / "pubmed" / ".sweep_configs" / "0001.yaml").exists()


def test_wandb_uses_resolved_config_and_subprocess_status(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("dataset: Cora\nuse_wandb: false\n", encoding="utf-8")
    (run_dir / "metrics.csv").write_text("round,loss\n1,0.5\n", encoding="utf-8")
    (run_dir / "client_metrics.csv").write_text(
        "client_id,round,model_surface,split,loss,accuracy,n_samples\n"
        "0,1,aggregated_global_post_fedavg,validation,0.4,0.8,5\n",
        encoding="utf-8",
    )
    (run_dir / "result.json").write_text(json.dumps({"status": "failure", "error": "boom"}), encoding="utf-8")
    pending = PendingCondition(0, "run_0001", {"dataset": "raw"}, run_dir, tmp_path / "config.yaml")
    captured = {}

    class FakeRun:
        def __init__(self):
            self.summary = {}

        def finish(self):
            captured["summary"] = dict(self.summary)

        def log_artifact(self, artifact):
            captured["artifact"] = artifact

    class FakeTable:
        def __init__(self, *, columns):
            self.columns = columns
            self.data = []

        def add_data(self, *values):
            self.data.append(values)

    class FakeArtifact:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.files = []

        def add_file(self, path, *, name):
            self.files.append((path, name))

    fake_run = FakeRun()

    def fake_init(**kwargs):
        captured["config"] = kwargs["config"]
        return fake_run

    fake_wandb = SimpleNamespace(
        init=fake_init,
        log=lambda payload, **kwargs: captured.setdefault("logs", []).append((payload, kwargs)),
        Table=FakeTable,
        Artifact=FakeArtifact,
    )
    monkeypatch.setitem(__import__("sys").modules, "wandb", fake_wandb)
    log_wandb(pending, return_code=3, project="TMLR", entity=None, mode="offline")

    assert captured["config"] == {"dataset": "Cora", "use_wandb": False}
    assert captured["logs"][0] == ({"loss": 0.5}, {"step": 1})
    table_payload, table_kwargs = captured["logs"][1]
    assert table_kwargs == {}
    assert table_payload["server_on_clients/records"].data == [
        (0.0, 1.0, "aggregated_global_post_fedavg", "validation", 0.4, 0.8, 5.0)
    ]
    assert {name for _, name in captured["artifact"].files} == {
        "config.yaml",
        "metrics.csv",
        "client_metrics.csv",
        "result.json",
    }
    assert captured["summary"]["scheduler/status"] == "failure"
    assert captured["summary"]["scheduler/return_code"] == 3
    assert captured["config"] == {"dataset": "Cora", "use_wandb": False}
    assert (run_dir / "wandb_upload.json").exists()


def test_resume_repairs_missing_wandb_upload_without_rerunning(tmp_path, monkeypatch):
    config = tmp_path / "sweep.yaml"
    config.write_text("dataset: Cora\nsweep:\n  seed: [0]\n", encoding="utf-8")
    run_dir = tmp_path / "out" / "run_0001_seed-0"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("dataset: Cora\nseed: 0\n", encoding="utf-8")
    (run_dir / "result.json").write_text('{"status": "success"}\n', encoding="utf-8")
    repaired = []
    monkeypatch.setattr(
        "scripts.run_sweep_parallel.log_wandb",
        lambda pending, **kwargs: repaired.append((pending.name, kwargs["project"])),
    )

    assert run_parallel_sweep(
        config,
        tmp_path / "out",
        command="python -c 'raise RuntimeError(\"must not run\")'",
        wandb_project="TMLR",
        poll_seconds=0.01,
    ) == 0
    assert repaired == [("run_0001_seed-0", "TMLR")]


def test_wandb_upload_failure_marks_scheduler_incomplete(tmp_path, monkeypatch):
    config = tmp_path / "sweep.yaml"
    config.write_text("dataset: Cora\nsweep:\n  seed: [0]\n", encoding="utf-8")
    monkeypatch.setattr(
        "scripts.run_sweep_parallel.log_wandb",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    command = "python -c 'import sys; sys.exit(0)'"
    assert run_parallel_sweep(
        config,
        tmp_path / "out",
        command=command,
        wandb_project="TMLR",
        poll_seconds=0.01,
    ) == 1
