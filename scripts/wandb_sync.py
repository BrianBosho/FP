#!/usr/bin/env python
"""Upload finished FedProp runs to Weights & Biases (post hoc).

Training never talks to W&B: each run's ``result.json``, ``metrics.csv`` and
``config.yaml`` in the results store are the source of truth, and this script
turns them into W&B runs. That keeps Slurm jobs independent of network access
and makes reruns and resumes safe. A run is uploaded at most once per W&B
project: its W&B id is derived from the run folder, and a ``.wandb_synced``
marker is written next to ``result.json``.

Usage:
    python scripts/wandb_sync.py <results_root> --group S0-anchor [--project fedprop-v2]
        [--entity bosho] [--tags v2 cora] [--force] [--dry-run]

Auth uses the normal wandb credentials (``~/.netrc``). wandb >= 0.31 targets
the CoreWeave-hosted API by default, which is where the lab's account lives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import yaml


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


def load_run(run_dir: Path) -> dict | None:
    res = run_dir / "result.json"
    if not res.is_file():
        return None
    result = json.loads(res.read_text())
    cfg_path = run_dir / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
    rounds = []
    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        with csv_path.open() as fh:
            rounds = [{k: float(v) for k, v in row.items() if v not in ("", None)} for row in csv.DictReader(fh)]
    return {"result": result, "config": config, "rounds": rounds}


def summary_metrics(result: dict) -> dict:
    m = result.get("metrics", {}) or {}
    ev = m.get("evaluation", {}) or {}
    s = {f"final/{k}": v for k, v in flatten(ev).items() if isinstance(v, (int, float))}
    for k in ("best_round", "rounds_executed", "best_validation_accuracy", "test_accuracy", "validation_accuracy", "stopped_early"):
        if k in m:
            s[f"final/{k}"] = m[k]
    meta = result.get("metadata", {}) or {}
    for section in ("communication", "timing_seconds", "resources"):
        for k, v in flatten(meta.get(section, {}) or {}).items():
            if isinstance(v, (int, float)):
                s[f"{section}/{k}"] = v
    for section in ("cost", "boundary"):  # FedProp v2 additions to result.json
        for k, v in flatten(result.get(section, {}) or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                s[f"{section}/{k}"] = v
    s["status"] = result.get("status")
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_root", type=Path, help="folder containing run_* subfolders (searched recursively)")
    ap.add_argument("--group", required=True, help="W&B group, e.g. the study id (S0-anchor)")
    ap.add_argument("--project", default="fedprop-v2")
    ap.add_argument("--entity", default=None, help="default: the logged-in user's entity")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--force", action="store_true", help="re-upload runs already marked as synced")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_dirs = sorted(p.parent for p in args.results_root.rglob("result.json"))
    if not run_dirs:
        print(f"no result.json under {args.results_root}", file=sys.stderr)
        return 1
    import wandb  # imported late so --help works without wandb

    done = skipped = 0
    for rd in run_dirs:
        marker = rd / ".wandb_synced"
        if marker.exists() and not args.force:
            skipped += 1
            continue
        run = load_run(rd)
        if run is None:
            continue
        res, cfg = run["result"], run["config"]
        name = f"{res.get('dataset')}-{res.get('method')}-b{cfg.get('beta')}-s{cfg.get('experiment_seed')}"
        if cfg.get("hop", 1) not in (0, 1) and res.get("method") != "zero_hop_owned_only":
            name += f"-L{cfg.get('hop')}"
        if cfg.get("remote_edges", "induced") != "induced":
            name += f"-{cfg['remote_edges']}"
        if cfg.get("feature_centering", "none") != "none":
            name += "-centred"
        run_id = hashlib.sha1(f"{args.project}:{rd.resolve()}".encode()).hexdigest()[:16]
        tags = list(dict.fromkeys(args.tags + [str(res.get("dataset")), str(res.get("method")), str(res.get("model"))]))
        if args.dry_run:
            print(f"[dry-run] {name} id={run_id} rounds={len(run['rounds'])} status={res.get('status')}")
            continue
        wb = wandb.init(project=args.project, entity=args.entity, group=args.group, name=name, id=run_id,
                        resume="allow", tags=tags, job_type=str(res.get("method")),
                        config={**cfg, "run_dir": str(rd.resolve()), "seed_bundle": res.get("seed_bundle"),
                                "propagation": res.get("propagation")},
                        reinit=True, settings=wandb.Settings(silent=True))
        for row in run["rounds"]:
            step = int(row.get("round", 0))
            wb.log({f"round/{k}": v for k, v in row.items() if k != "round"}, step=step)
        wb.summary.update(summary_metrics(res))
        wb.finish()
        marker.write_text(json.dumps({"project": args.project, "group": args.group, "id": run_id, "url": wb.url}) + "\n")
        done += 1
        print(f"synced {name} -> {wb.url}")
    print(f"done: {done} uploaded, {skipped} already synced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
