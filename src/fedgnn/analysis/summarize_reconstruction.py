"""The single path from reconstruction result JSON to CSV / Markdown / plots.

Every reported number is re-derived here from the per-client *sufficient
statistics* stored in each schema-v2 result file (plan §12: "No numerical result
should be manually embedded in a notebook or figure script").  Seed-level micro
scores are recomputed by summing sufficient statistics; uncertainty is reported
across partition seeds.

Outputs (into ``--out-dir``):

* ``reconstruction_long.csv`` — one row per (dataset, method, beta_part,
  checkpoint, seed) with every micro metric. The tidy source for plots.
* ``reconstruction_seed_summary.csv`` — seed mean/std per condition.
* ``main_table.md`` — the headline table (Feature Recovery, cosine, AggRecovery)
  with IID and non-IID panels, plus the structural-context table.

Usage::

    python -m src.fedgnn.analysis.summarize_reconstruction \
        --results-dir experiments/results/reconstruction_v2 \
        --out-dir experiments/results/reconstruction_v2/summary
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.fedgnn.analysis import reconstruction as R

# Method display names and the checkpoint each is read at for the main table.
_MAIN_ROWS = [
    ("zero", "final", "Zero"),
    ("known_neighbor_mean", "final", "KnownNeighborMean"),
    ("client_mean", "final", "ClientMean"),
    ("adjacency", "50", "FedProp-Adj"),
    ("diffusion", "50", "FedProp-Diffusion"),
]
_METRIC_KEYS = ["feature_recovery", "cosine", "agg_recovery", "nrmse",
                "agg_nrmse", "e_on", "e_off", "node_macro_ap", "rho_remote"]


R_SCHEMA = 2
# Result documents must declare which role they hold ("baselines" or
# "propagation"). Files written before that field existed embedded every
# baseline (Zero/ClientMean/KnownNeighborMean/Full) into *every* propagation
# method's file, which double- (or N-) counts baseline observations once more
# than one method is swept over the same partitions. Silently including such
# legacy files here would reintroduce exactly that bug, so they are skipped
# with a loud warning instead of being merged in.
_VALID_ROLES = {"baselines", "propagation"}


def _load_results(results_dir: Path) -> tuple[list[dict], int]:
    files = sorted(results_dir.rglob("*.json"))
    out = []
    n_legacy_skipped = 0
    for f in files:
        if "partitions" in f.parts or "summary" in f.parts or "ledger" in f.parts:
            continue
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if d.get("schema_version") != R_SCHEMA:
            continue
        if d.get("run", {}).get("role") not in _VALID_ROLES:
            n_legacy_skipped += 1
            continue
        d["_path"] = str(f)
        out.append(d)
    return out, n_legacy_skipped


def _reaggregate(d: dict) -> dict:
    """Return {(method, checkpoint): micro_metrics} recomputed from suff. stats."""
    ss = d["clients"]["sufficient_statistics"]
    out = {}
    for meth, cps in ss.items():
        for cp, lst in cps.items():
            stats = [R.ClientCheckpointStats.from_dict(x) for x in lst]
            out[(meth, cp)] = R.micro_metrics(stats)
    return out


class PartitionConsistencyError(RuntimeError):
    """Raised when results that must share a partition/edge hash do not."""


def _check_partition_consistency(results: list[dict]) -> list[str]:
    """Return hash-mismatch problems for results sharing (dataset,K,beta,seed).

    Every method (baseline or propagation) run against the same
    ``(dataset, num_clients, beta_part, seed)`` must have used the identical
    persisted partition and canonical client graphs (plan §15.3 gate 4).
    Returns a list of human-readable problems; callers that must not silently
    combine inconsistent data should treat a non-empty list as fatal (see
    ``main``), not just log it.
    """
    warnings = []
    by_key = defaultdict(list)
    for d in results:
        run = d["run"]
        key = (run["dataset"], run["num_clients"], run["beta_part"], run["seed"])
        by_key[key].append(d)
    for key, group in by_key.items():
        phashes = {g["partition"]["partition_hash"] for g in group}
        ehashes = {g["partition"]["run_edge_hash"] for g in group}
        if len(phashes) > 1:
            paths = [g["_path"] for g in group]
            warnings.append(f"partition_hash mismatch for {key}: {phashes} across {paths}")
        if len(ehashes) > 1:
            paths = [g["_path"] for g in group]
            warnings.append(f"run_edge_hash mismatch for {key}: {ehashes} across {paths}")
    return warnings


def build_long_rows(results: list[dict]) -> list[dict]:
    rows = []
    for d in results:
        run = d["run"]
        part = d["partition"]
        micro = _reaggregate(d)
        for (meth, cp), m in micro.items():
            row = {
                "dataset": run["dataset"],
                "method": meth,
                "beta_part": run["beta_part"],
                "checkpoint": cp,
                "seed": run["seed"],
                "num_clients": run["num_clients"],
                "hop": run["hop"],
                "cross_client_edge_rate": part.get("cross_client_edge_rate"),
                "boundary_node_rate": part.get("boundary_node_rate"),
                "remote_per_owned": part.get("remote_occurrences_per_owned_node"),
            }
            for k in _METRIC_KEYS:
                row[k] = m.get(k)
            row["support_applicable"] = m.get("support_applicable")
            rows.append(row)
    return rows


def seed_summary(long_rows: list[dict]) -> list[dict]:
    """Mean/std across seeds per (dataset, method, beta_part, checkpoint, K, hop).

    ``num_clients``/``hop`` are part of the grouping key (not just metadata) so
    that, e.g., a K=10 primary sweep and a K=5 client-count-sensitivity sweep
    sharing the same results directory are never silently averaged together.
    """
    groups = defaultdict(list)
    for r in long_rows:
        key = (r["dataset"], r["method"], r["beta_part"], r["checkpoint"],
              r["num_clients"], r["hop"])
        groups[key].append(r)
    out = []
    for (ds, meth, beta, cp, K, hop), rs in sorted(groups.items(), key=lambda kv: (
            kv[0][0], kv[0][1], -float(kv[0][2]), str(kv[0][3]), kv[0][4], kv[0][5])):
        row = {"dataset": ds, "method": meth, "beta_part": beta,
               "checkpoint": cp, "num_clients": K, "hop": hop, "n_seeds": len(rs)}
        for k in _METRIC_KEYS:
            vals = [r[k] for r in rs if r[k] is not None]
            stat = R.seed_mean_std(vals)
            row[f"{k}_mean"] = stat["mean"]
            row[f"{k}_std"] = stat["std"]
        # context columns (seed-averaged)
        for c in ["cross_client_edge_rate", "boundary_node_rate", "remote_per_owned"]:
            vals = [r[c] for r in rs if r[c] is not None]
            row[c] = sum(vals) / len(vals) if vals else None
        out.append(row)
    return out


def _fmt(mean, std):
    if mean is None:
        return "—"
    return f"{mean:.2f} ± {std:.2f}"


def _beta_label(beta) -> str:
    if beta is None:
        return "beta_part=?"
    if float(beta) >= 1000:
        return f"Approx. IID (beta_part={_beta_str(beta)})"
    if float(beta) == 1:
        return f"Non-IID (beta_part={_beta_str(beta)})"
    return f"beta_part={_beta_str(beta)}"


def _beta_str(beta) -> str:
    b = float(beta)
    return str(int(b)) if b.is_integer() else str(b)


def _filter_to_dominant_k_hop(summary: list[dict]) -> tuple[list[dict], list[tuple]]:
    """Restrict to the most common (num_clients, hop) pair; report the rest.

    The main table assumes one (K, hop) per (dataset, method, beta, checkpoint)
    cell. If the results directory holds more than one — e.g. a K=10 primary
    sweep alongside a K=5 sensitivity sweep — silently picking whichever row a
    dict comprehension happens to keep would mislabel the table. Instead we
    keep only the dominant (K, hop) and report which others were excluded.
    """
    from collections import Counter
    counts = Counter((r["num_clients"], r["hop"]) for r in summary)
    if len(counts) <= 1:
        return summary, []
    dominant, _ = counts.most_common(1)[0]
    kept = [r for r in summary if (r["num_clients"], r["hop"]) == dominant]
    excluded = sorted(k for k in counts if k != dominant)
    return kept, excluded


def render_main_table(summary: list[dict]) -> str:
    idx = {(r["dataset"], r["method"], float(r["beta_part"]), r["checkpoint"]): r for r in summary}
    datasets = sorted({r["dataset"] for r in summary})
    betas = sorted({float(r["beta_part"]) for r in summary}, reverse=True)
    lines = ["# Reconstruction — Main Table", ""]
    for beta in betas:
        present = [ds for ds in datasets if any(
            (ds, m, beta, cp) in idx for m, cp, _ in _MAIN_ROWS)]
        if not present:
            continue
        lines.append(f"## {_beta_label(beta)}")
        lines.append("")
        header = "| Method | " + " | ".join(
            f"{ds} FeatRec | {ds} Cos | {ds} AggRec" for ds in present) + " |"
        sep = "|---|" + "|".join(["---:"] * (len(present) * 3)) + "|"
        lines.append(header)
        lines.append(sep)
        for meth, cp, label in _MAIN_ROWS:
            cells = [label]
            any_present = False
            for ds in present:
                r = idx.get((ds, meth, beta, cp))
                if r is None:
                    cells += ["—", "—", "—"]
                    continue
                any_present = True
                cells.append(_fmt(r["feature_recovery_mean"], r["feature_recovery_std"]))
                cells.append(_fmt(r["cosine_mean"], r["cosine_std"]))
                cells.append(_fmt(r["agg_recovery_mean"], r["agg_recovery_std"]))
            if any_present:
                lines.append("| " + " | ".join(cells) + " |")
        # n_seeds note
        seeds_note = {(ds): idx.get((ds, "diffusion", beta, "50"),
                                    idx.get((ds, "zero", beta, "final"), {})).get("n_seeds")
                      for ds in present}
        lines.append("")
        lines.append(f"_Seeds per cell: {seeds_note}. Uncertainty is across partition seeds._")
        lines.append("")

    # Structural context table.
    lines.append("## Structural context (seed-averaged)")
    lines.append("")
    lines.append("| Dataset | beta_part | CrossClientEdgeRate | BoundaryNodeRate | rho_remote |")
    lines.append("|---|---:|---:|---:|---:|")
    seen = set()
    for r in sorted(summary, key=lambda x: (x["dataset"], -float(x["beta_part"]))):
        key = (r["dataset"], float(r["beta_part"]))
        if key in seen:
            continue
        seen.add(key)
        # rho_remote / structural rates are method-independent; use this row.
        rho = r.get("rho_remote_mean")
        rho_s = f"{rho:.3f}" if rho is not None else "—"
        cc = r.get("cross_client_edge_rate")
        bn = r.get("boundary_node_rate")
        cc_s = f"{cc:.3f}" if cc is not None else "—"
        bn_s = f"{bn:.3f}" if bn is not None else "—"
        lines.append(f"| {r['dataset']} | {_beta_str(r['beta_part'])} | "
                     f"{cc_s} | {bn_s} | {rho_s} |")
    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="experiments/results/reconstruction_v2")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    results, n_legacy = _load_results(results_dir)
    print(f"Loaded {len(results)} schema-v2 result files from {results_dir}")
    if n_legacy:
        print(f"  skipped {n_legacy} legacy result file(s) without a run.role "
              f"field (pre-fix baseline/method split — regenerate these)")
    if not results:
        return

    problems = _check_partition_consistency(results)
    if problems:
        for w in problems:
            print(f"  ERROR: {w}")
        raise PartitionConsistencyError(
            f"{len(problems)} partition/edge-hash mismatch(es); refusing to "
            f"combine results that did not share an identical partition. "
            f"See errors above."
        )

    long_rows = build_long_rows(results)
    summary = seed_summary(long_rows)

    _write_csv(out_dir / "reconstruction_long.csv", long_rows)
    _write_csv(out_dir / "reconstruction_seed_summary.csv", summary)

    table_summary, excluded_k_hop = _filter_to_dominant_k_hop(summary)
    if excluded_k_hop:
        print(f"  WARNING: multiple (num_clients, hop) combinations present; "
              f"main_table.md uses the dominant one only. Excluded: {excluded_k_hop} "
              f"(full data for all combinations remains in the CSVs)")
    (out_dir / "main_table.md").write_text(render_main_table(table_summary))

    print(f"  wrote {out_dir/'reconstruction_long.csv'} ({len(long_rows)} rows)")
    print(f"  wrote {out_dir/'reconstruction_seed_summary.csv'} ({len(summary)} rows)")
    print(f"  wrote {out_dir/'main_table.md'}")


if __name__ == "__main__":
    main()
