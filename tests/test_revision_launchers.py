"""Command/expansion tests for revision launchers; no dataset work."""

from scripts.run_operator_sweep import build_commands, expand_operator_sweep
from scripts.run_reconstruction import build_command
from scripts.run_tmlr_closure import load_frozen_matrix


def test_operator_grid_declares_h_and_T_without_running():
    conditions = expand_operator_sweep(
        {
            "base": {"dataset": "Cora", "device": "cpu"},
            "adjacency": {"h": [1, 2]},
            "diffusion": {"h": [1], "T": [10, 25]},
        }
    )
    assert [name for name, _ in conditions] == [
        "adjacency_h-1",
        "adjacency_h-2",
        "diffusion_h-1_T-10",
        "diffusion_h-1_T-25",
    ]
    assert conditions[0][1]["method"] == "fedprop_adjacency_v1"
    assert conditions[-1][1]["method"] == "fedprop_diffusion_v1"
    assert conditions[-1][1]["num_iterations"] == 25
    commands = build_commands(conditions, "runs", "fedprop")
    assert commands[0][2][:3] == ["fedprop", "--config", "runs/.operator_sweep_configs/0001.yaml"]


def test_reconstruction_command_is_explicit_and_resumable():
    command = build_command(
        "experiments/configs/reconstruction/smoke.yaml",
        python="python",
        dataset="Cora",
        method="diffusion",
        beta=10000,
        seed=0,
    )
    assert command[:5] == [
        "python",
        "-m",
        "src.fedgnn.experiments.run_reconstruction_eval",
        "--config",
        "experiments/configs/reconstruction/smoke.yaml",
    ]
    assert "--resume" in command
    assert command[5:-1] == ["--dataset", "Cora", "--method", "diffusion", "--beta", "10000", "--seed", "0"]


def test_closure_matrix_loader_requires_frozen_sweep(tmp_path):
    path = tmp_path / "closure.yaml"
    path.write_text("base:\n  dataset: Cora\nsweep:\n  method: [zero_fill_augmented]\n")
    assert load_frozen_matrix(path)["base"]["dataset"] == "Cora"
