import os

import pytest

import src.fedgnn.experiments.runner as runner_module
from src.fedgnn.experiments.run_store import RunStore
from src.fedgnn.experiments.runner import run_atomic_condition
from src.fedgnn.experiments.study import AtomicCondition


def _condition(role="smoke"):
    seed_bundle = {
        "study": 0,
        "data_split": 0,
        "partition": 0,
        "model_init": 0,
        "client_training": 0,
        "dataloader": 0,
        "propagation": 0,
    }
    requested = {
        "dataset": "Cora",
        "method": "zero_hop_owned_only",
        "model": "GCN",
        "num_clients": 1,
        "beta": 1.0,
        "hop": 1,
        "seed": 0,
    }
    resolved = {
        "study_id": "test_smoke",
        "role": role,
        "dataset_name": "Cora",
        "data_loading_option": "zero_hop_owned_only",
        "model_type": "GCN",
        "clients_num": 1,
        "num_clients": 1,
        "beta": 1.0,
        "hop": 1,
        "experiment_seed": 0,
        "partition_seed": 0,
        "seed_bundle": seed_bundle,
        "repetitions": 1,
        "evaluation_checkpoint": "best_validation",
    }
    return AtomicCondition("test_smoke", "downstream", role, requested, resolved, seed_bundle)


def _successful_experiment(calls):
    def fake(*args, durability_bundle=None, **kwargs):
        calls.append((args, kwargs))
        durability_bundle.event({"kind": "started"})
        durability_bundle.round({"round": 1, "validation_accuracy": 0.5})
        durability_bundle.repetition({"rep": 1, "global_result": 0.6})
        result = {
                "summary": {
                    "status": "success",
                    "successful_reps": [1],
                    "failed_reps": [],
                    "average_global_result": 0.6,
                },
                "rounds": [{"best_round": 1}],
            }
        materialized = kwargs.get("materialized_inputs")
        if materialized is not None:
            result["scientific_hashes"] = dict(materialized.scientific_hashes)
        return result, "fake training complete"

    return fake


def test_atomic_runner_promotes_success_and_resumes(tmp_path):
    store = RunStore(tmp_path / "fedprop-home")
    calls = []
    previous = os.environ.get("FEDPROP_CANONICAL_RUN")
    status, path = run_atomic_condition(
        _condition(), store, experiment_fn=_successful_experiment(calls)
    )
    assert status == "succeeded"
    assert store.verify_run("test_smoke", path.name).valid
    assert (path / "metrics.jsonl").read_text(encoding="utf-8").count("\n") == 3
    assert not (tmp_path / "results.csv").exists()

    resumed, resumed_path = run_atomic_condition(
        _condition(), store, experiment_fn=_successful_experiment(calls)
    )
    assert resumed == "skipped"
    assert resumed_path == path
    assert len(calls) == 1
    assert os.environ.get("FEDPROP_CANONICAL_RUN") == previous


def test_paper_run_materializes_hashes_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner_module,
        "build_provenance",
        lambda **kwargs: {
            "git_commit": "a" * 40,
            "git_branch": "test",
            "git_dirty": False,
            "python": "test",
            "platform": "test",
            "torch_version": "test",
            "cuda_version": None,
            "cuda_device": None,
            **(kwargs.get("extra") or {}),
        },
    )
    monkeypatch.setattr(runner_module, "_dirty_patch_hash", lambda: None)
    store = RunStore(tmp_path / "fedprop-home")
    calls = []
    status, path = run_atomic_condition(
        _condition(role="confirmatory"),
        store,
        experiment_fn=_successful_experiment(calls),
    )
    assert status == "succeeded"
    assert store.verify_run("test_smoke", path.name).valid
    assert len(calls) == 1
    assert (path / "scientific_inputs.json").exists()


def test_dirty_patch_hash_changes_run_identity(monkeypatch):
    monkeypatch.setattr(
        runner_module,
        "build_provenance",
        lambda **kwargs: {
            "git_commit": "a" * 40,
            "git_branch": "test",
            "git_dirty": True,
            "python": "test",
            "platform": "test",
            "torch_version": "test",
            "cuda_version": None,
            "cuda_device": None,
            **(kwargs.get("extra") or {}),
        },
    )
    monkeypatch.setattr(runner_module, "_dirty_patch_hash", lambda: "first")
    first = runner_module.describe_condition(_condition()).run_id
    monkeypatch.setattr(runner_module, "_dirty_patch_hash", lambda: "second")
    second = runner_module.describe_condition(_condition()).run_id
    assert first != second
