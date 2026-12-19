#!/usr/bin/env python3
"""Propagator analysis over FedProp v2 sweep results.

Reads every ``run_*/result.json`` (+ ``config.yaml``) under the given study
directories and writes, per cell (study, dataset, beta, hop, remote-edge
knowledge model, feature centring):

* each method's mean +/- sd of client-macro and global accuracy over seeds;
* the paired difference against zero-fill on matching seeds (mean, 95% CI,
  wins/losses);
* "gap closed": (method - zero_fill) / (full_features - zero_fill), from the
  cell means; 0 = no better than zero-fill, 1 = as good as true remote features;
* cost: feature-propagation seconds, training seconds, remote feature bytes;
* the cell's boundary statistics (cut-edge fraction, remote nodes, ...).

Outputs ``propagator_runs.csv`` (one row per run), ``propagator_cells.csv``
(one row per cell x method) and ``propagator_report.md``.

Usage:
  python scripts/analysis/propagator_report.py \\
      /sharedscratch/bkipkiru/fedprop/v2/s0_anchor \\
      /sharedscratch/bkipkiru/fedprop/v2/s1_mechanism \\
      --out /sharedscratch/bkipkiru/fedprop/v2/_reports/propagators
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

BASELINE = "zero_fill_augmented"
ORACLE = "full_features_augmented"

# Display order and short names; methods not listed sort after these.
METHOD_LABELS = {
    "zero_hop_owned_only": "0-hop (local only)",
    "self_loop_reweight_owned_only": "control: self-loop reweight",
    "degree_only_augmented": "control: degree only",
    "anonymous_stub_augmented": "control: anonymous stub",
    "zero_fill_augmented": "zero fill",
    "client_mean_fill_augmented": "client mean",
    "known_neighbor_mean_augmented": "known-neighbour mean",
    "one_step_adjacency_augmented": "one-step adjacency",
    "harmonic_exact_augmented": "harmonic (exact)",
    "fedprop_adjacency_v1": "FedProp adjacency",
    "fedprop_rw_augmented": "FedProp random walk",
    "fedprop_diffusion_v1": "FedProp diffusion",
    "full_features_augmented": "full features (oracle)",
}
CELL_KEYS = ("study", "dataset", "beta", "hop", "remote_edges", "feature_centering")
BOUNDARY_KEYS = ("cut_edge_fraction", "boundary_node_fraction", "remote_nodes_total",
                 "owned_nodes_total", "remote_remote_edges_total")


def _get(d, *path, default=None):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d


def load_runs(study_dirs: list[Path]) -> list[dict]:
    rows = []
    for study_dir in study_dirs:
        study = study_dir.name
        for result_path in sorted(study_dir.glob("*/run_*/result.json")):
            run_dir = result_path.parent
            try:
                result = json.loads(result_path.read_text())
                config = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
            except (OSError, json.JSONDecodeError, yaml.YAMLError):
                continue
            if result.get("status") != "success":
                continue
            ev = _get(result, "metrics", "evaluation", default={}) or {}
            row = {
                "study": study,
                "config": run_dir.parent.name,
                "run": run_dir.name,
                "dataset": config.get("dataset", result.get("dataset")),
                "method": config.get("method"),
                "beta": float(config.get("beta", float("nan"))),
                "hop": int(config.get("hop", 1)),
                "remote_edges": config.get("remote_edges", "induced"),
                "feature_centering": config.get("feature_centering", "none"),
                "seed": int(config.get("experiment_seed", -1)),
                "client_macro_acc": _get(ev, "client_test", "client_macro_accuracy"),
                "global_acc": _get(ev, "global_test", "accuracy"),
                "client_lower_tail_acc": _get(ev, "client_test", "lower_tail_accuracy"),
                "rounds": _get(result, "metadata", "protocol", "rounds_executed"),
                "train_s": _get(result, "metadata", "timing_seconds", "training"),
                "prop_s": _get(result, "cost", "feature_propagation_seconds"),
                "preproc_s": _get(result, "cost", "client_preprocessing_seconds"),
                "remote_bytes": _get(result, "cost", "remote_feature_bytes_exchanged"),
            }
            for key in BOUNDARY_KEYS:
                row[key] = _get(result, "boundary", key)
            rows.append(row)
    return rows


def _mean_sd(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return None, None, 0
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd, len(values)


def _t975(df: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:  # normal approximation
        return 1.96


def _is_owned_only(method: str | None) -> bool:
    return bool(method) and method.endswith("owned_only")


def summarise(rows: list[dict], metric: str) -> list[dict]:
    cells: dict[tuple, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if not _is_owned_only(row["method"]):
            cells[tuple(row[k] for k in CELL_KEYS)][row["method"]][row["seed"]] = row
    # Owned-only methods (0-hop floor, self-loop control) see no remote nodes, so
    # hop and the remote-edge model do not apply: show them in every cell of the
    # same study, dataset, beta and centring.
    for row in rows:
        if _is_owned_only(row["method"]):
            for key in list(cells):
                if (key[0], key[1], key[2], key[5]) == (row["study"], row["dataset"], row["beta"],
                                                        row["feature_centering"]):
                    cells[key][row["method"]][row["seed"]] = row
    out = []
    for cell_key, methods in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        base = methods.get(BASELINE, {})
        oracle = methods.get(ORACLE, {})
        base_mean = _mean_sd([r[metric] for r in base.values()])[0]
        oracle_mean = _mean_sd([r[metric] for r in oracle.values()])[0]
        any_row = next(iter(next(iter(methods.values())).values()))
        for method, by_seed in methods.items():
            mean, sd, n = _mean_sd([r[metric] for r in by_seed.values()])
            rec = dict(zip(CELL_KEYS, cell_key))
            rec.update({"method": method, "label": METHOD_LABELS.get(method, method),
                        "metric": metric, "n": n, "mean": mean, "sd": sd})
            diffs = [by_seed[s][metric] - base[s][metric] for s in by_seed
                     if s in base and by_seed[s][metric] is not None and base[s][metric] is not None]
            if diffs and method != BASELINE:
                d_mean, d_sd, d_n = _mean_sd(diffs)
                half = _t975(d_n - 1) * d_sd / math.sqrt(d_n) if d_n > 1 else float("nan")
                rec.update({"diff_vs_zero_fill": d_mean, "diff_ci95": half, "paired_n": d_n,
                            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs)})
            if (mean is not None and base_mean is not None and oracle_mean is not None
                    and abs(oracle_mean - base_mean) > 1e-9):
                rec["gap_closed"] = (mean - base_mean) / (oracle_mean - base_mean)
            rec["prop_s"] = _mean_sd([r["prop_s"] for r in by_seed.values()])[0]
            rec["train_s"] = _mean_sd([r["train_s"] for r in by_seed.values()])[0]
            rec["remote_bytes"] = _mean_sd([r["remote_bytes"] for r in by_seed.values()])[0]
            for key in BOUNDARY_KEYS:
                rec[key] = any_row.get(key)
            out.append(rec)
    order = {m: i for i, m in enumerate(METHOD_LABELS)}
    out.sort(key=lambda r: (tuple(str(r[k]) for k in CELL_KEYS), order.get(r["method"], 99), r["method"]))
    return out


def _pct(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}"


def _num(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _bytes(x):
    if not x:
        return "0"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024:
            return f"{x:.0f} {unit}"
        x /= 1024
    return f"{x:.0f} PB"


def render_markdown(rows: list[dict], summaries: dict[str, list[dict]]) -> str:
    lines = [
        "# FedProp v2: propagator analysis",
        "",
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from "
        f"{len(rows)} successful runs.  Accuracy in %, mean ± sd over seeds.  "
        "Δ = paired difference against zero fill on the same seeds (95% CI half-width; "
        "wins/losses over seeds).  Gap closed = (method − zero fill) / (oracle − zero fill) "
        "on cell means.  Prop s = feature-propagation seconds (whole federation); "
        "train s = training seconds.",
        "",
    ]
    primary = summaries["client_macro_acc"]
    glob = {(tuple(r[k] for k in CELL_KEYS), r["method"]): r for r in summaries["global_acc"]}
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for rec in primary:
        by_cell[tuple(rec[k] for k in CELL_KEYS)].append(rec)
    current_study = None
    for cell_key, recs in by_cell.items():
        study, dataset, beta, hop, remote_edges, centering = cell_key
        if study != current_study:
            lines += [f"## {study}", ""]
            current_study = study
        b = recs[0]
        lines += [
            f"### {dataset}, β={beta:g}, L={hop}, remote edges: {remote_edges}, centring: {centering}",
            "",
            f"Boundary: cut-edge fraction {_pct(b.get('cut_edge_fraction'))}%, boundary-node "
            f"fraction {_pct(b.get('boundary_node_fraction'))}%, remote nodes "
            f"{b.get('remote_nodes_total')} for {b.get('owned_nodes_total')} owned.",
            "",
            "| Method | n | Client-macro | Global | Δ vs zero fill | W/L | Gap closed | Prop s | Train s | Remote bytes |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for rec in recs:
            g = glob.get((cell_key, rec["method"]), {})
            delta = ("–" if rec.get("diff_vs_zero_fill") is None else
                     f"{100 * rec['diff_vs_zero_fill']:+.1f} ± {_pct(rec.get('diff_ci95'))}")
            wl = f"{rec['wins']}/{rec['losses']}" if "wins" in rec else "–"
            lines.append(
                f"| {rec['label']} | {rec['n']} | {_pct(rec['mean'])} ± {_pct(rec['sd'])} | "
                f"{_pct(g.get('mean'))} ± {_pct(g.get('sd'))} | {delta} | {wl} | "
                f"{_num(rec.get('gap_closed'), 2)} | {_num(rec.get('prop_s'))} | "
                f"{_num(rec.get('train_s'))} | {_bytes(rec.get('remote_bytes'))} |"
            )
        lines.append("")
    lines += _knowledge_contrast(primary)
    return "\n".join(lines) + "\n"


def _knowledge_contrast(primary: list[dict]) -> list[str]:
    """Induced vs leaf, side by side, for every method run under both."""
    index = {}
    for rec in primary:
        index[(rec["study"], rec["dataset"], rec["beta"], rec["hop"], rec["feature_centering"],
               rec["method"], rec["remote_edges"])] = rec
    keys = sorted({k[:6] for k in index if (*k[:6], "leaf") in index and (*k[:6], "induced") in index},
                  key=lambda k: tuple(str(x) for x in k))
    if not keys:
        return []
    lines = ["## Knowledge model: induced vs leaf", "",
             "Leaf drops remote–remote edges: the client knows only its own edges.  Gap closed "
             "is within each knowledge model.", "",
             "| Study | Dataset | β | Centring | Method | Induced | Leaf | Gap closed (induced → leaf) |",
             "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        ind, leaf = index[(*k, "induced")], index[(*k, "leaf")]
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]:g} | {k[4]} | {METHOD_LABELS.get(k[5], k[5])} | "
            f"{_pct(ind['mean'])} | {_pct(leaf['mean'])} | "
            f"{_num(ind.get('gap_closed'), 2)} → {_num(leaf.get('gap_closed'), 2)} |"
        )
    return lines + [""]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("studies", nargs="+", type=Path, help="study directories (…/v2/<study>)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()
    rows = load_runs(args.studies)
    if not rows:
        print("no successful runs found")
        return 1
    summaries = {m: summarise(rows, m) for m in ("client_macro_acc", "global_acc")}
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "propagator_runs.csv", rows)
    _write_csv(args.out / "propagator_cells.csv", summaries["client_macro_acc"] + summaries["global_acc"])
    (args.out / "propagator_report.md").write_text(render_markdown(rows, summaries))
    print(f"{len(rows)} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
