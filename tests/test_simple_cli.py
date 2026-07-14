"""Contracts for the minimal one-config command."""

import json
import subprocess
import sys

from src.fedgnn.simple_cli import _resolve_config


def test_scalar_config_resolves_method_and_explicit_seed_bundle():
    config = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "model": "GCN",
            "experiment_seed": 7,
        }
    )
    assert config["dataset_name"] == "Cora"
    assert config["model_type"] == "GCN"
    assert config["hop"] == 0
    assert config["seed_bundle"] == {
        "data_split": 7,
        "partition": 7,
        "model_init": 7,
        "client_training": 7,
        "dataloader": 7,
        "positional_encoding": 7,
    }


def test_simple_cli_import_does_not_load_platform_modules():
    code = (
        "import sys; import src.fedgnn.simple_cli; "
        "print(json.dumps({'ray': 'ray' in sys.modules, 'wandb': 'wandb' in sys.modules}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", "import json; " + code],
        check=True,
        capture_output=True,
        text=True,
    )
    flags = json.loads(completed.stdout.strip().splitlines()[-1])
    assert flags == {"ray": False, "wandb": False}
