from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
CURRENT_RESULTS = REPO_ROOT / "experiments" / "results" / "current"
PLANETOID_ROOT = CURRENT_RESULTS / "planetoid"

METHOD_LABELS = {
    "zero_hop": "Zero-hop",
    "adjacency": "FedProp-Adj",
    "diffusion": "FedProp-Diff",
    "full": "Full-graph",
}

DIR_RE = re.compile(
    r"beta(?P<beta>[\d.]+)_clients(?P<clients>\d+)_hop(?P<hop>\d+)"
    r"_iter(?P<num_iter>[\d ]+)_t(?P<t>[\d. ]+)_alpha(?P<alpha>[\d.]+)"
)


def _as_int_float(value):
    if value in (None, ""):
        return None
    value = float(value)
    return int(value) if value.is_integer() else value


def _dir_params(path: Path) -> dict:
    match = DIR_RE.search(path.parent.name)
    if not match:
        return {}
    return {
        "beta": _as_int_float(match.group("beta")),
        "num_clients": int(match.group("clients")),
        "hop": int(match.group("hop")),
        "num_iter": match.group("num_iter").strip(),
        "t": match.group("t").strip(),
        "alpha": match.group("alpha").strip(),
    }


def _safe_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text().replace(": NaN", ": null").replace(":NaN", ":null"))
    except Exception:
        return None


def _global_values(data: dict) -> list[float]:
    values = data.get("summary", {}).get("global_results") or []
    clean = []
    for value in values:
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            clean.append(float(value))
    return clean


def _relative_source(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_current_results(root: Path = CURRENT_RESULTS) -> pd.DataFrame:
    """Pool result JSONs by logical experiment setting under a result root."""
    root = Path(root)
    pools: dict[tuple, dict] = defaultdict(lambda: {"values": [], "sources": []})

    for path in sorted(root.rglob("results_*.json")):
        data = _safe_json(path)
        if not data:
            continue
        cfg = data.get("experiment_config", {})
        params = _dir_params(path)
        values = _global_values(data)
        if not values:
            continue

        data_loading = cfg.get("data_loading_option", "")
        dataset = cfg.get("dataset") or path.parts[-6].title()
        model = cfg.get("model_type", "")
        hop = int(cfg.get("hop") or params.get("hop") or 0)
        beta = _as_int_float(cfg.get("beta") if cfg.get("beta") is not None else params.get("beta"))
        use_pe = bool(cfg.get("use_pe", False))

        key = (
            dataset,
            model,
            hop,
            METHOD_LABELS.get(data_loading, data_loading),
            use_pe,
            beta,
            int(cfg.get("effective_num_clients") or cfg.get("num_clients") or params.get("num_clients") or 0),
            str(params.get("num_iter", "")),
            str(params.get("t", "")),
            str(params.get("alpha", "")),
        )
        pools[key]["values"].extend(values)
        pools[key]["sources"].append(_relative_source(path))

    rows = []
    for key, pool in sorted(pools.items()):
        values = pool["values"]
        if not values:
            continue
        (
            dataset,
            model,
            hop,
            method,
            use_pe,
            beta,
            num_clients,
            num_iter,
            t,
            alpha,
        ) = key
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "hop": hop,
                "method": method,
                "PE": "yes" if use_pe else "no",
                "beta": beta,
                "num_clients": num_clients,
                "num_iter": num_iter,
                "t": t,
                "alpha": alpha,
                "n_reps": len(values),
                "mean_acc_pct": 100 * statistics.mean(values),
                "std_acc_pct": 100 * statistics.stdev(values) if len(values) > 1 else 0.0,
                "source_files": len(pool["sources"]),
            }
        )
    return pd.DataFrame(rows)


def load_current_planetoid(root: Path = PLANETOID_ROOT) -> pd.DataFrame:
    """Pool Planetoid result JSONs by logical experiment setting."""
    return load_current_results(root)


def preferred_planetoid(df: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset/model/hop/method/PE/beta, preferring current reruns."""
    if df.empty:
        return df.copy()

    rows = []
    key_cols = ["dataset", "model", "hop", "method", "PE", "beta"]
    for _, group in df.groupby(key_cols, dropna=False, sort=False):
        group = group.copy()
        group["is_current_rerun"] = (group["num_iter"].astype(str) == "50") & (group["t"].astype(str) == "0.1")
        group["is_complete"] = group["n_reps"] >= 10
        group = group.sort_values(
            ["is_complete", "is_current_rerun", "n_reps"],
            ascending=[False, False, False],
        )
        rows.append(group.iloc[0].drop(labels=["is_current_rerun", "is_complete"]))
    return pd.DataFrame(rows).reset_index(drop=True)


def preferred_current_results(df: pd.DataFrame) -> pd.DataFrame:
    """Alias with the current-results name; kept separate for notebook readability."""
    return preferred_planetoid(df)


def _summary_filename(directory: Path, root: Path) -> str:
    if directory.resolve() == root.resolve():
        return "summary_current_live_preferred.csv"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", directory.name).strip("_").lower()
    return f"summary_{slug}_live_preferred.csv"


def _summary_directories(root: Path) -> list[Path]:
    """Directories that should get a live summary CSV.

    Result JSONs live inside per-run leaf directories. For folder-level reporting we
    summarize the parent containers (hop, model, dataset, family, root) rather than
    writing a separate summary inside every individual run leaf.
    """
    root = Path(root).resolve()
    dirs = {root}
    for result_path in root.rglob("results_*.json"):
        result_path = result_path.resolve()
        directory = result_path.parent.parent
        while True:
            try:
                directory.relative_to(root)
            except ValueError:
                break
            dirs.add(directory)
            if directory == root:
                break
            directory = directory.parent
    return sorted(dirs, key=lambda p: (len(p.relative_to(root).parts), str(p)))


def write_current_result_summaries(root: Path = CURRENT_RESULTS) -> pd.DataFrame:
    """Write preferred live summaries for every populated current-results folder.

    Returns a manifest with one row per generated summary. The summary CSVs use the
    same compact schema consumed by this notebook: one preferred logical row per
    dataset/model/hop/method/PE/beta/client/config setting.
    """
    root = Path(root).resolve()
    rows = []
    for directory in _summary_directories(root):
        raw = load_current_results(directory)
        preferred = preferred_current_results(raw)
        if preferred.empty:
            continue

        summary_path = directory / _summary_filename(directory, root)
        preferred.to_csv(summary_path, index=False)

        try:
            rel_dir = directory.relative_to(REPO_ROOT)
            rel_summary = summary_path.relative_to(REPO_ROOT)
        except ValueError:
            rel_dir = directory
            rel_summary = summary_path

        rows.append(
            {
                "folder": str(rel_dir),
                "summary_csv": str(rel_summary),
                "logical_rows": len(preferred),
                "complete_rows": int((preferred["n_reps"] >= 10).sum()),
                "short_rows": int((preferred["n_reps"] < 10).sum()),
                "datasets": ", ".join(sorted(map(str, preferred["dataset"].dropna().unique()))),
                "models": ", ".join(sorted(map(str, preferred["model"].dropna().unique()))),
            }
        )

    return pd.DataFrame(rows)


def fmt_result(df: pd.DataFrame, dataset: str, model: str, hop: int, method: str, pe: str, beta: int) -> str:
    row = df[
        (df["dataset"] == dataset)
        & (df["model"] == model)
        & (df["hop"] == hop)
        & (df["method"] == method)
        & (df["PE"] == pe)
        & (df["beta"] == beta)
    ]
    if row.empty:
        return "-"
    r = row.iloc[0]
    flag = "" if int(r.n_reps) >= 10 else "*"
    return f"{r.mean_acc_pct:.1f} +/- {r.std_acc_pct:.1f} (n={int(r.n_reps)}){flag}"


def gap_closed_rows(df: pd.DataFrame, model: str = "GCN", pe: str = "no") -> pd.DataFrame:
    rows = []
    methods = ["FedProp-Adj", "FedProp-Diff"]
    base = df[(df["model"] == model) & (df["PE"] == pe)].copy()
    for (dataset, hop, beta), group in base.groupby(["dataset", "hop", "beta"], sort=False):
        zero = group[group["method"] == "Zero-hop"]
        full = group[group["method"] == "Full-graph"]
        for method in methods:
            fed = group[group["method"] == method]
            if zero.empty or full.empty or fed.empty:
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "hop": hop,
                        "beta": beta,
                        "method": method,
                        "gap_closed_pct": None,
                        "n_reps_min": None,
                        "status": "missing reference" if zero.empty or full.empty else "missing FedProp",
                    }
                )
                continue
            z = float(zero.iloc[0].mean_acc_pct)
            f = float(full.iloc[0].mean_acc_pct)
            a = float(fed.iloc[0].mean_acc_pct)
            denom = f - z
            gap = None if abs(denom) < 1e-9 else (a - z) / denom * 100
            n_min = int(min(zero.iloc[0].n_reps, full.iloc[0].n_reps, fed.iloc[0].n_reps))
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "hop": hop,
                    "beta": beta,
                    "method": method,
                    "zero_acc": z,
                    "full_acc": f,
                    "fedprop_acc": a,
                    "gap_closed_pct": gap,
                    "n_reps_min": n_min,
                    "status": "complete" if n_min >= 10 else "prelim",
                }
            )
    return pd.DataFrame(rows)


def coverage_table(df: pd.DataFrame, model: str, target_reps: int = 10) -> pd.DataFrame:
    expected = []
    datasets = ["Cora", "Citeseer", "Pubmed"]
    betas = [10000, 1]
    methods = ["Zero-hop", "Full-graph", "FedProp-Adj", "FedProp-Diff"]
    for dataset in datasets:
        for hop in [1, 2]:
            for beta in betas:
                for method in methods:
                    expected.append((dataset, model, hop, method, "no", beta))
                for method in ["FedProp-Adj", "FedProp-Diff"]:
                    expected.append((dataset, model, hop, method, "yes", beta))

    rows = []
    for dataset, model, hop, method, pe, beta in expected:
        row = df[
            (df["dataset"] == dataset)
            & (df["model"] == model)
            & (df["hop"] == hop)
            & (df["method"] == method)
            & (df["PE"] == pe)
            & (df["beta"] == beta)
        ]
        n_reps = 0 if row.empty else int(row.iloc[0].n_reps)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "hop": hop,
                "PE": pe,
                "beta": beta,
                "method": method,
                "n_reps": n_reps,
                "status": "complete" if n_reps >= target_reps else ("missing" if n_reps == 0 else "short"),
            }
        )
    return pd.DataFrame(rows)
