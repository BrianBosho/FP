#!/usr/bin/env python3
"""
Build a flat summary CSV from result JSONs under experiments/results/current/.

Grouping unit: the per-config run directory (e.g.
  Cora_adjacency_GCN_beta10000_clients10_hop1_iter50_t0.1_alpha0.5/)
Multiple timestamped JSONs inside the same config dir = reruns of the exact
same setup and are pooled. Different iter/t values produce separate rows.

Usage:
    python experiments/scripts/parse/summarise_results.py --dataset cora
    python experiments/scripts/parse/summarise_results.py --dataset cora citeseer pubmed
    python experiments/scripts/parse/summarise_results.py   # all planetoid
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPO_ROOT / "experiments" / "results" / "current"
PLANETOID = ["cora", "citeseer", "pubmed"]

# Map dataset name → subdirectory under RESULTS_ROOT
DATASET_PATHS = {
    "cora":            RESULTS_ROOT / "planetoid" / "cora",
    "citeseer":        RESULTS_ROOT / "planetoid" / "citeseer",
    "pubmed":          RESULTS_ROOT / "planetoid" / "pubmed",
    "ogbn-arxiv":      RESULTS_ROOT / "large" / "ogbn-arxiv",
    "amazon-computers": RESULTS_ROOT / "large" / "amazon-computers",
    "amazon-photos":   RESULTS_ROOT / "large" / "amazon-photos",
}

KEY_COLS = [
    "dataset", "data_loading", "model", "hop", "beta", "use_pe",
    "num_clients", "num_iter", "t", "alpha",
]
STAT_COLS = ["n_reps", "global_mean", "global_std", "client_mean", "client_std"]

# Timestamp embedded in filename: results_..._YYYYMMDD_HHMMSS.json
_TS_RE = re.compile(r"_(\d{8})_\d{6}\.json$")

# Hyperparams encoded in config dir name
_DIR_RE = re.compile(
    r"beta(?P<beta>[\d.]+)_clients(?P<clients>\d+)_hop(?P<hop>\d+)"
    r"_iter(?P<iter>[\d ]+)_t(?P<t>[\d. ]+)_alpha(?P<alpha>[\d.]+)"
)


def _nan_safe(v):
    return None if (isinstance(v, float) and math.isnan(v)) else v


def _parse_ts(path: Path) -> datetime | None:
    m = _TS_RE.search(path.name)
    return datetime.strptime(m.group(1), "%Y%m%d") if m else None


def _parse_dir_params(dir_name: str) -> dict:
    m = _DIR_RE.search(dir_name)
    if not m:
        return {}
    beta_raw = m.group("beta")
    try:
        beta = int(float(beta_raw)) if "." not in beta_raw or beta_raw.endswith(".0") else float(beta_raw)
    except ValueError:
        beta = beta_raw
    return {
        "beta":      beta,
        "num_clients": int(m.group("clients")),
        "hop":       int(m.group("hop")),
        "num_iter":  m.group("iter").strip(),
        "t":         m.group("t").strip(),
        "alpha":     m.group("alpha").strip(),
    }


def parse_json(path: Path) -> dict | None:
    try:
        raw = open(path).read().replace(": NaN", ": null").replace(":NaN", ":null")
        d = json.loads(raw)
    except Exception:
        return None

    cfg = d.get("experiment_config", {})
    summary = d.get("summary", {})

    global_results = [r for r in (summary.get("global_results") or []) if r is not None]
    client_results = [r for r in (summary.get("client_results") or []) if r is not None]

    if not global_results:
        for rnd in d.get("rounds", []):
            g = _nan_safe(rnd.get("global_result"))
            c = _nan_safe(rnd.get("client_result"))
            if g is not None:
                global_results.append(g)
            if c is not None:
                client_results.append(c)

    return {
        "dataset":      (cfg.get("dataset") or "").lower(),
        "data_loading": cfg.get("data_loading_option", ""),
        "model":        cfg.get("model_type", ""),
        "use_pe":       cfg.get("use_pe", False),
        "global_results": global_results,
        "client_results": client_results,
    }


def collect_jsons(dataset: str, max_age_days: int = 60) -> list[Path]:
    base = DATASET_PATHS.get(dataset.lower(), RESULTS_ROOT / "planetoid" / dataset.lower())
    cutoff = datetime.now() - timedelta(days=max_age_days)
    kept, dropped = [], []
    for p in sorted(base.rglob("results_*.json")):
        ts = _parse_ts(p)
        if ts is None or ts >= cutoff:
            kept.append(p)
        else:
            dropped.append(p)
    if dropped:
        print(f"  Dropped {len(dropped)} file(s) older than {max_age_days} days:")
        for p in dropped:
            print(f"    {p.relative_to(RESULTS_ROOT)}")
    return kept


def build_summary(dataset: str, max_age_days: int = 60) -> list[dict]:
    # Group by config directory (parent of the JSON file)
    pools: dict[Path, dict] = defaultdict(lambda: {
        "global": [], "client": [],
        "cfg_from_json": {}, "dir_params": {},
    })

    for path in collect_jsons(dataset, max_age_days):
        config_dir = path.parent
        rec = parse_json(path)
        if rec is None:
            continue
        p = pools[config_dir]
        p["global"].extend(rec["global_results"])
        p["client"].extend(rec["client_results"])
        if not p["cfg_from_json"]:
            p["cfg_from_json"] = rec
        if not p["dir_params"]:
            p["dir_params"] = _parse_dir_params(config_dir.name)

    rows = []
    for config_dir, pool in sorted(pools.items(), key=lambda x: str(x[0])):
        g = pool["global"]
        c = pool["client"]
        if not g:
            continue

        cfg = pool["cfg_from_json"]
        dp  = pool["dir_params"]

        row = {
            "dataset":      cfg.get("dataset") or dataset,
            "data_loading": cfg.get("data_loading", ""),
            "model":        cfg.get("model", ""),
            "hop":          dp.get("hop", cfg.get("hop", "")),
            "beta":         dp.get("beta", ""),
            "use_pe":       cfg.get("use_pe", ""),
            "num_clients":  dp.get("num_clients", ""),
            "num_iter":     dp.get("num_iter", ""),
            "t":            dp.get("t", ""),
            "alpha":        dp.get("alpha", ""),
            "n_reps":       len(g),
            "global_mean":  round(statistics.mean(g), 4),
            "global_std":   round(statistics.stdev(g), 4) if len(g) > 1 else 0.0,
            "client_mean":  round(statistics.mean(c), 4) if c else "",
            "client_std":   round(statistics.stdev(c), 4) if len(c) > 1 else (0.0 if c else ""),
        }
        for i, v in enumerate(g, 1):
            row[f"rep_{i}_global"] = round(v, 4)

        rows.append(row)

    return rows


def write_csv(rows: list[dict], out_path: Path):
    if not rows:
        print("  No data found.")
        return
    max_reps = max(r["n_reps"] for r in rows)
    rep_cols = [f"rep_{i}_global" for i in range(1, max_reps + 1)]
    fieldnames = KEY_COLS + STAT_COLS + rep_cols

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  Written: {out_path}  ({len(rows)} rows, up to {max_reps} reps)")


def build_by_model(datasets: list[str], max_age_days: int) -> dict[str, list[dict]]:
    """Collect all rows across datasets and split by model name."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for ds in datasets:
        for row in build_summary(ds, max_age_days):
            by_model[row["model"].upper()].append(row)
    return by_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=PLANETOID)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "planetoid")
    parser.add_argument("--max-age-days", type=int, default=60,
                        help="Drop result files whose filename timestamp is older than this many days (default: 60)")
    parser.add_argument("--by-model", action="store_true",
                        help="Also write one combined CSV per model across all requested datasets")
    parser.add_argument("--by-model-label", default=None,
                        help="Label prefix for --by-model output files (default: joined dataset names)")
    args = parser.parse_args()

    for ds in args.dataset:
        print(f"Summarising {ds} ...")
        rows = build_summary(ds, args.max_age_days)
        ds_safe = ds.lower().replace("-", "_")
        base = DATASET_PATHS.get(ds.lower(), args.out_dir / ds.lower())
        out = base / f"summary_{ds_safe}.csv"
        write_csv(rows, out)

    if args.by_model:
        print("\nBuilding per-model combined CSVs ...")
        by_model = build_by_model(args.dataset, args.max_age_days)
        for model, rows in sorted(by_model.items()):
            family = args.by_model_label or "_".join(args.dataset).lower()
            out = args.out_dir / f"summary_{family}_{model.lower()}.csv"
            print(f"  {model}: {len(rows)} rows")
            write_csv(rows, out)


if __name__ == "__main__":
    main()
