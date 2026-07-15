"""Regression tests for the post-run recovery-bundle validators."""

from __future__ import annotations

import csv
import json

from scripts.check_experiment_store import METHODS, check_store
from scripts.check_smoke_results import check_smoke


def _write_valid_run(run_dir, method: str) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("dataset: Cora\n", encoding="utf-8")
    (run_dir / "metrics.csv").write_text(
        "round,client_macro_validation_loss\n1,0.5\n", encoding="utf-8"
    )
    fields = (
        "client_id",
        "round",
        "model_surface",
        "split",
        "loss",
        "accuracy",
        "n_samples",
    )
    with (run_dir / "client_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for surface in ("local_post_train", "aggregated_global_post_fedavg"):
            for client_id in range(10):
                writer.writerow(
                    {
                        "client_id": client_id,
                        "round": 1,
                        "model_surface": surface,
                        "split": "validation",
                        "loss": 0.5,
                        "accuracy": 0.7,
                        "n_samples": 5,
                    }
                )
        for client_id in range(10):
            writer.writerow(
                {
                    "client_id": client_id,
                    "round": 1,
                    "model_surface": "selected_global_checkpoint",
                    "split": "test",
                    "loss": 0.4,
                    "accuracy": 0.8,
                    "n_samples": 10,
                }
            )
    (run_dir / "checkpoint.pt").write_bytes(b"checkpoint")
    (run_dir / "checkpoint.json").write_text(
        json.dumps({"checkpoint_surface": "client_macro"}), encoding="utf-8"
    )
    actor_memory = [{"peak_gpu_mb": 1.0} for _ in range(10)]
    metrics = {
        "checkpoint_surface": "client_macro",
        "rounds_executed": 1,
        "num_clients": 10,
        "rounds": [{"round": 1}],
        "metadata": {
            "device": "cuda",
            "execution": {
                "backend": "ray",
                "num_clients": 10,
                "max_concurrent_clients": 10,
                "all_clients_simultaneous": True,
                "actor_memory_final": actor_memory,
            },
        },
    }
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "success",
                "dataset": "Cora",
                "method": method,
                # Recovery fields intentionally live under metrics, matching
                # the real simple_cli result contract.
                "metrics": metrics,
            }
        ),
        encoding="utf-8",
    )


def test_store_and_smoke_validators_accept_real_nested_result_shape(tmp_path):
    for index, method in enumerate(sorted(METHODS)):
        _write_valid_run(tmp_path / f"run_{index:04d}", method)

    assert check_store(tmp_path, expected_count=6)["status"] == "passed"
    assert check_smoke(tmp_path, expected_count=6)["status"] == "passed"
