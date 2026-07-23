"""Validate extended GCN/GAT sweep configs without loading datasets.

This validator intentionally lives beside, rather than changing, the frozen
strict-L1 revision validator. It checks the common scientific contract and
model-specific architecture. The default remains L=2; ``--allowed-hops`` and
``--seeds`` support deliberately paired multi-hop panels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from scripts.run_sweep import expand_sweep
from src.fedgnn.methods import PRIMARY_METHODS
from src.fedgnn.simple_cli import _resolve_config


REQUIRED_PROTOCOL = {
    "num_clients": 10,
    "use_pe": False,
    "partition_label_policy": "all_nodes",
    "fulltraining_flag": False,
    "aggregation": "fedavg_weighted",
    "evaluation_checkpoint": "best_validation",
    "checkpoint_metric": "validation_loss",
    "checkpoint_surface": "client_macro",
    "require_all_clients": True,
    "optimizer_state_policy": "per_round_reset",
}

COMMON_FROZEN_SETTINGS = {
    "num_rounds": 400,
    "epochs": 3,
    "decay": 0.0005,
    "momentum": 0.0,
    "grad_clip_norm": 1.0,
    "num_iterations": 50,
    "diffusion_t": 0.1,
    "alpha": 0.5,
    "feature_prop_tolerance": 1.0e-6,
    "feature_prop_relative_tolerance": False,
    "feature_prop_init_strategy": "zero",
    "device": "cuda",
    "feature_prop_device": "cuda",
    "client_num_gpus": 0.1,
    "ray_num_gpus": 1,
}

DATASET_SETTINGS = {
    "Cora": {"optimizer": "SGD", "lr": 0.5, "patience": 30, "backend": "taylor"},
    "Citeseer": {"optimizer": "SGD", "lr": 0.5, "patience": 30, "backend": "taylor"},
    "Pubmed": {"optimizer": "Adam", "lr": 0.01, "patience": 30, "backend": "taylor"},
    "ogbn-arxiv": {"optimizer": "Adam", "lr": 0.001, "patience": 15, "backend": "chebyshev"},
}

GCN_ARCH = {"hidden_dim": 16, "num_layers": 2, "dropout": 0.5, "normalization": "none"}
ARXIV_GCN_ARCH = {"hidden_dim": 256, "num_layers": 3, "dropout": 0.5, "normalization": "batch"}
GAT_ARCH = {
    "hidden_dim": 8,
    "num_layers": 2,
    "dropout": 0.6,
    "normalization": "none",
    "num_heads": 8,
}


def _same(actual: Any, expected: Any) -> bool:
    return actual == expected


def validate_config(
    path: str | Path,
    *,
    allowed_hops: Sequence[int] = (2,),
    expected_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    source = Path(path)
    is_smoke = "smoke" in source.stem
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: top level must be a mapping")
    if not isinstance(raw.get("sweep"), dict) or not raw["sweep"]:
        raise ValueError(f"{source}: missing non-empty sweep mapping")

    conditions = expand_sweep(raw)
    methods = {str(item.get("method")) for item in conditions}
    if methods != set(PRIMARY_METHODS):
        missing = sorted(set(PRIMARY_METHODS) - methods)
        extra = sorted(methods - set(PRIMARY_METHODS))
        raise ValueError(f"{source}: methods mismatch; missing={missing}, extra={extra}")

    models = {str(item.get("model", item.get("model_type", "GCN"))) for item in conditions}
    if len(models) != 1 or models - {"GCN", "GAT"}:
        raise ValueError(f"{source}: expected one model from GCN/GAT, got {sorted(models)}")
    model = next(iter(models))

    for index, item in enumerate(conditions, start=1):
        hop = int(item.get("hop", -1))
        if hop not in allowed_hops:
            raise ValueError(
                f"{source}: condition {index} has hop={hop}; "
                f"allowed hops are {list(allowed_hops)}"
            )
        for key, expected in REQUIRED_PROTOCOL.items():
            if not _same(item.get(key), expected):
                raise ValueError(
                    f"{source}: condition {index} violates {key}={expected!r}; "
                    f"got {item.get(key)!r}"
                )
        frozen_settings = COMMON_FROZEN_SETTINGS
        if is_smoke:
            frozen_settings = {
                key: value
                for key, value in COMMON_FROZEN_SETTINGS.items()
                if key
                not in {
                    "num_rounds",
                    "epochs",
                    "early_stopping_patience",
                    "num_iterations",
                }
            }
        for key, expected in frozen_settings.items():
            if not _same(item.get(key), expected):
                raise ValueError(
                    f"{source}: condition {index} violates {key}={expected!r}; "
                    f"got {item.get(key)!r}"
                )
        dataset = str(item.get("dataset"))
        if dataset not in DATASET_SETTINGS:
            raise ValueError(f"{source}: unsupported dataset {dataset!r}")
        settings = DATASET_SETTINGS[dataset]
        dataset_expected = {
            "optimizer": settings["optimizer"],
            "lr": settings["lr"],
            "diffusion_backend": settings["backend"],
        }
        # Smoke configs intentionally shorten the run and patience.  The
        # full panel remains locked to the revision protocol above.
        if not is_smoke:
            dataset_expected["early_stopping_patience"] = settings["patience"]
        for key, expected in dataset_expected.items():
            if not _same(item.get(key), expected):
                raise ValueError(
                    f"{source}: condition {index} violates {dataset} {key}={expected!r}; "
                    f"got {item.get(key)!r}"
                )
        expected_execution = "sequential" if dataset == "ogbn-arxiv" else "ray"
        if item.get("client_execution") != expected_execution:
            raise ValueError(
                f"{source}: {dataset} must use client_execution={expected_execution!r}; "
                f"got {item.get('client_execution')!r}"
            )
        expected_clients = 1 if expected_execution == "sequential" else 10
        if int(item.get("max_concurrent_clients", -1)) != expected_clients:
            raise ValueError(
                f"{source}: {dataset} must use max_concurrent_clients={expected_clients}; "
                f"got {item.get('max_concurrent_clients')!r}"
            )
        expected_gpu_residency = dataset != "ogbn-arxiv"
        if bool(item.get("keep_data_on_gpu")) != expected_gpu_residency:
            raise ValueError(
                f"{source}: {dataset} must use keep_data_on_gpu="
                f"{expected_gpu_residency}; got {item.get('keep_data_on_gpu')!r}"
            )
        arch = item.get("model_architecture") or {}
        expected_arch = (
            ARXIV_GCN_ARCH if dataset == "ogbn-arxiv" and model == "GCN" else
            GCN_ARCH if model == "GCN" else GAT_ARCH
        )
        actual_arch = arch.get(model)
        if actual_arch != expected_arch:
            raise ValueError(
                f"{source}: condition {index} has unexpected {model} architecture; "
                f"expected {expected_arch!r}, got {actual_arch!r}"
            )
        # The authoritative scalar schema catches accidental list-valued fields
        # and unknown simple-run keys after sweep expansion.
        _resolve_config(item)

    seeds = sorted({int(item["experiment_seed"]) for item in conditions})
    if expected_seeds is not None and seeds != sorted(expected_seeds):
        raise ValueError(
            f"{source}: expected seeds {sorted(expected_seeds)}, got {seeds}"
        )

    return {
        "config": str(source),
        "model": model,
        "datasets": sorted({str(item["dataset"]) for item in conditions}),
        "conditions": len(conditions),
        "methods": sorted(methods),
        "hops": sorted({int(item["hop"]) for item in conditions}),
        "seeds": seeds,
        "betas": sorted({float(item["beta"]) for item in conditions}, reverse=True),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument(
        "--allowed-hops",
        default="2",
        help="Comma-separated allowed hop values (default: 2)",
    )
    parser.add_argument(
        "--seeds",
        help="Require this exact comma-separated experiment-seed set",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    allowed_hops = tuple(
        int(value.strip()) for value in args.allowed_hops.split(",") if value.strip()
    )
    expected_seeds = (
        tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
        if args.seeds is not None
        else None
    )
    if not allowed_hops:
        parser.error("--allowed-hops must contain at least one integer")
    reports = [
        validate_config(
            path,
            allowed_hops=allowed_hops,
            expected_seeds=expected_seeds,
        )
        for path in args.configs
    ]
    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True))
    else:
        for report in reports:
            print(
                f"OK {report['config']} [{report['model']} hops={report['hops']}]: "
                f"{report['conditions']} condition(s), "
                f"datasets={','.join(report['datasets'])}, "
                f"seeds={len(report['seeds'])}, betas={report['betas']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
