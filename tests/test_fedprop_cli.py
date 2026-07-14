import json
import subprocess
import sys


def test_plan_cli_expands_without_training():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.fedgnn.experiments.cli",
            "plan",
            "configs/studies/cora_smoke.yaml",
            "--json",
        ],
        cwd=".",
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    rows = json.loads(completed.stdout)
    assert len(rows) == 1
    assert rows[0]["method"] == "zero_hop_owned_only"
    assert rows[0]["run_id"].startswith("cora_smoke-")


def test_runs_cli_creates_header_only_index(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.fedgnn.experiments.cli",
            "runs",
            "--home",
            str(tmp_path / "home"),
        ],
        cwd=".",
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "0 run(s)" in completed.stdout
    assert (tmp_path / "home" / "index" / "runs.csv").is_file()
