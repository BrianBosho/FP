"""Contracts for the minimal one-config command."""

import json
import subprocess
import sys

import pytest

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
    assert config["partition_label_policy"] == "train_only"
    assert config["seed_bundle"] == {
        "data_split": 7,
        "partition": 7,
        "model_init": 7,
        "client_training": 7,
        "dataloader": 7,
        "positional_encoding": 7,
    }


def test_resolved_config_is_idempotent_for_run_experiment_boundary():
    config = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "experiment_seed": 7,
        }
    )
    resolved_again = _resolve_config(config)
    assert resolved_again == config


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


def test_unknown_top_level_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown top-level key.*study_id"):
        _resolve_config(
            {
                "dataset": "Cora",
                "method": "zero_hop_owned_only",
                "study_id": "not-a-simple-run",
            }
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("dataset", ["Cora"]),
        ("method", ["zero_hop_owned_only", "full_features_augmented"]),
        ("num_clients", [1, 2]),
        ("beta", [1.0]),
        ("experiment_seed", [0, 1]),
        ("use_pe", [False, True]),
    ],
)
def test_scientific_fields_reject_sweep_values(field, value):
    with pytest.raises(ValueError, match=field):
        _resolve_config(
            {
                "dataset": "Cora",
                "method": "zero_hop_owned_only",
                field: value,
            }
        )


def test_aliases_are_explicit_and_conflicts_fail():
    resolved = _resolve_config(
        {
            "dataset_name": "Cora",
            "data_loading_option": "zero_hop_owned_only",
            "model_type": "GCN",
            "rounds": 2,
            "weight_decay": 0.01,
        }
    )
    assert resolved["dataset"] == "Cora"
    assert resolved["method"] == "zero_hop_owned_only"
    assert resolved["model"] == "GCN"
    assert resolved["num_rounds"] == 2
    assert resolved["decay"] == pytest.approx(0.01)

    with pytest.raises(ValueError, match="conflicting simple config aliases"):
        _resolve_config(
            {
                "dataset": "Cora",
                "dataset_name": "Citeseer",
                "method": "zero_hop_owned_only",
            }
        )


def test_model_architecture_allows_nested_scalar_parameters_only():
    resolved = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "model_architecture": {"default": {"hidden_dim": 16, "dropout": 0.5}},
        }
    )
    assert resolved["model_architecture"]["default"]["hidden_dim"] == 16

    with pytest.raises(ValueError, match="cartesian-product"):
        _resolve_config(
            {
                "dataset": "Cora",
                "method": "zero_hop_owned_only",
                "model_architecture": {"default": {"hidden_dim": [16, 32]}},
            }
        )


def test_early_stopping_patience_is_explicit_and_positive():
    resolved = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "early_stopping_patience": 30,
        }
    )
    assert resolved["early_stopping_patience"] == 30

    with pytest.raises(ValueError, match="positive integer"):
        _resolve_config(
            {
                "dataset": "Cora",
                "method": "zero_hop_owned_only",
                "early_stopping_patience": 0,
            }
        )


def test_checkpoint_surface_is_explicit_and_strict():
    base = {"dataset": "Cora", "method": "zero_hop_owned_only"}
    assert _resolve_config(base)["checkpoint_surface"] == "global_full_graph"
    assert _resolve_config({**base, "checkpoint_surface": "client_macro"})[
        "checkpoint_surface"
    ] == "client_macro"
    with pytest.raises(ValueError, match="checkpoint_surface"):
        _resolve_config({**base, "checkpoint_surface": "local_client"})


def test_multi_client_execution_defaults_to_concurrent_ray_and_is_explicit():
    resolved = _resolve_config(
        {
            "dataset": "Cora",
            "method": "zero_hop_owned_only",
            "num_clients": 10,
        }
    )
    assert resolved["client_execution"] == "ray"
    assert resolved["max_concurrent_clients"] == 10
    assert resolved["optimizer_state_policy"] == "per_round_reset"
    assert resolved["require_all_clients"] is True

    with pytest.raises(ValueError, match="between 1 and num_clients"):
        _resolve_config(
            {
                "dataset": "Cora",
                "method": "zero_hop_owned_only",
                "num_clients": 10,
                "max_concurrent_clients": 11,
            }
        )
