"""Build consolidated result files for the current experiment outputs.

Outputs are written to experiments/results/current/consolidated/:
  - fedprop_results_master.xlsx
  - fedprop_results_master.csv
  - fedprop_results_matrix.csv
  - raw_runs_index.csv
  - csv_inventory.csv
  - RESULTS_GUIDE.md

The intent is to keep the clean analysis table separate from the raw run
inventory: summaries answer "what result should I cite?", while the run index
answers "where did it come from?".
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import pandas as pd


REPO = Path(__file__).resolve().parents[3]
CURRENT_DIR = REPO / "experiments/results/current"
OUT_DIR = CURRENT_DIR / "consolidated"

SUMMARY_COLUMNS = [
    "dataset",
    "model",
    "hop",
    "method",
    "PE",
    "beta",
    "num_clients",
    "num_iter",
    "t",
    "alpha",
    "n_reps",
    "mean_acc_pct",
    "std_acc_pct",
    "source_files",
]

RUN_NAME_RE = re.compile(
    r"(?P<dataset>.+?)_(?P<option>zero_hop|adjacency|diffusion|full)_"
    r"(?P<model>GCN|GAT)_beta(?P<beta>[0-9.]+)_clients(?P<num_clients>[0-9]+)_"
    r"hop(?P<hop>[0-9]+)_iter(?P<num_iter>[0-9]+)_t(?P<t>[0-9.]+)_"
    r"alpha(?P<alpha>[0-9.]+)_(?P<stamp>[0-9]{8}_[0-9]{6})"
)

METHOD_FROM_OPTION = {
    "zero_hop": "Zero-hop",
    "adjacency": "FedProp-Adj",
    "diffusion": "FedProp-Diff",
    "full": "Full-graph",
}


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def fmt_acc(mean_pct: Any, std_pct: Any, n_reps: Any | None = None) -> str:
    if pd.isna(mean_pct):
        return ""
    text = f"{float(mean_pct):.2f}"
    if not pd.isna(std_pct):
        text += f" +/- {float(std_pct):.2f}"
    if n_reps is not None and not pd.isna(n_reps):
        text += f" (n={int(n_reps)})"
    return text


def read_summary(path: Path, result_family: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in SUMMARY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    df = df[SUMMARY_COLUMNS].copy()
    df.insert(0, "result_family", result_family)
    df["source_summary_path"] = rel(path)
    df["accuracy"] = [
        fmt_acc(m, s, n) for m, s, n in zip(df["mean_acc_pct"], df["std_acc_pct"], df["n_reps"])
    ]
    return df


def build_master() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary = read_summary(CURRENT_DIR / "summary_current_live_preferred.csv", "primary_10_client")

    ablation_path = CURRENT_DIR / "ablations/client_count/summary_client_count_live_preferred.csv"
    ablations = read_summary(ablation_path, "client_count_ablation")

    master = pd.concat([primary, ablations], ignore_index=True)
    master = master.sort_values(
        [
            "result_family",
            "dataset",
            "model",
            "hop",
            "method",
            "PE",
            "beta",
            "num_clients",
        ],
        kind="stable",
    )
    return master, primary, ablations


def build_matrix(master: pd.DataFrame) -> pd.DataFrame:
    index_cols = [
        "result_family",
        "dataset",
        "model",
        "hop",
        "PE",
        "beta",
        "num_clients",
        "num_iter",
        "t",
        "alpha",
    ]
    matrix = (
        master.pivot_table(
            index=index_cols,
            columns="method",
            values="accuracy",
            aggfunc="first",
            fill_value="",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    matrix = matrix.fillna("")
    method_cols = [c for c in ["FedProp-Adj", "FedProp-Diff", "Full-graph", "Zero-hop"] if c in matrix]
    return matrix[index_cols + method_cols]


def build_all_summary_sources() -> pd.DataFrame:
    rows = []
    for path in sorted(CURRENT_DIR.rglob("*summary*live_preferred.csv")):
        df = pd.read_csv(path)
        if not set(SUMMARY_COLUMNS).issubset(df.columns):
            continue
        df = df[SUMMARY_COLUMNS].copy()
        df.insert(0, "source_summary_path", rel(path))
        rows.append(df)
    if not rows:
        return pd.DataFrame(columns=["source_summary_path", *SUMMARY_COLUMNS])
    out = pd.concat(rows, ignore_index=True)
    out["accuracy"] = [
        fmt_acc(m, s, n) for m, s, n in zip(out["mean_acc_pct"], out["std_acc_pct"], out["n_reps"])
    ]
    return out


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pct_values(values: list[Any]) -> list[float]:
    out = []
    for value in values:
        num = maybe_float(value)
        if num is not None:
            out.append(num * 100.0)
    return out


def parse_name_metadata(path: Path) -> dict[str, Any]:
    match = RUN_NAME_RE.search(path.stem)
    if not match:
        return {}
    data = match.groupdict()
    data["method"] = METHOD_FROM_OPTION.get(data.get("option", ""), data.get("option"))
    for key in ["beta", "t", "alpha"]:
        data[key] = maybe_float(data.get(key))
    for key in ["num_clients", "hop", "num_iter"]:
        data[key] = int(data[key])
    return data


def build_raw_runs_index() -> pd.DataFrame:
    rows = []
    for path in sorted(CURRENT_DIR.rglob("results_*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001 - index should record bad files.
            rows.append({"results_json_path": rel(path), "parse_error": str(exc)})
            continue

        config = data.get("experiment_config") or {}
        name_meta = parse_name_metadata(path)
        summary = data.get("summary") or {}
        rounds = data.get("rounds") or []

        global_values = pct_values(summary.get("global_results") or [r.get("global_result") for r in rounds])
        client_values = pct_values(summary.get("client_results") or [r.get("client_result") for r in rounds])
        seeds = [r.get("experiment_seed") for r in rounds if r.get("experiment_seed") is not None]
        rounds_executed = [r.get("rounds_executed") for r in rounds if r.get("rounds_executed") is not None]
        train_seconds = [r.get("training_time_s") for r in rounds if r.get("training_time_s") is not None]

        option = config.get("data_loading_option") or name_meta.get("option")
        duration = data.get("duration")
        duration_s = duration.get("seconds") if isinstance(duration, dict) else duration
        row = {
            "results_json_path": rel(path),
            "run_dir": rel(path.parent),
            "dataset": config.get("dataset") or name_meta.get("dataset"),
            "model": config.get("model_type") or name_meta.get("model"),
            "hop": config.get("hop") or name_meta.get("hop"),
            "method": METHOD_FROM_OPTION.get(str(option), option),
            "PE": "yes" if config.get("use_pe") else "no",
            "beta": config.get("beta", name_meta.get("beta")),
            "num_clients": config.get("num_clients", name_meta.get("num_clients")),
            "num_iter": name_meta.get("num_iter"),
            "t": name_meta.get("t"),
            "alpha": name_meta.get("alpha"),
            "device": config.get("device"),
            "data_loading_option": option,
            "fulltraining_flag": config.get("fulltraining_flag"),
            "timestamp": name_meta.get("stamp"),
            "n_reps": len(global_values),
            "mean_global_acc_pct": mean(global_values) if global_values else None,
            "std_global_acc_pct": stdev(global_values) if len(global_values) > 1 else None,
            "best_global_acc_pct": max(global_values) if global_values else None,
            "mean_client_acc_pct": mean(client_values) if client_values else None,
            "std_client_acc_pct": stdev(client_values) if len(client_values) > 1 else None,
            "best_client_acc_pct": max(client_values) if client_values else None,
            "experiment_seeds": ",".join(map(str, seeds)),
            "mean_rounds_executed": mean(rounds_executed) if rounds_executed else None,
            "mean_training_time_s": mean(train_seconds) if train_seconds else None,
            "duration_s": duration_s,
            "config_hash": data.get("config_hash"),
            "training_config_hash": data.get("training_config_hash"),
            "best_eval_acc_across_reps_pct": (
                maybe_float(data.get("best_eval_acc_across_reps")) * 100.0
                if maybe_float(data.get("best_eval_acc_across_reps")) is not None
                else None
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_csv_inventory() -> pd.DataFrame:
    rows = []
    for path in sorted(CURRENT_DIR.rglob("*.csv")):
        if OUT_DIR in path.parents:
            continue
        try:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            n_rows = sum(1 for _ in path.open()) - 1
            parse_error = None
        except Exception as exc:  # noqa: BLE001 - inventory should record bad files.
            header = []
            n_rows = None
            parse_error = str(exc)
        rows.append(
            {
                "csv_path": rel(path),
                "parent_dir": rel(path.parent),
                "file_name": path.name,
                "kind": classify_csv(path),
                "n_rows": n_rows,
                "n_columns": len(header),
                "columns": ", ".join(header),
                "parse_error": parse_error,
            }
        )
    return pd.DataFrame(rows)


def classify_csv(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("summary_"):
        return "summary"
    if name.startswith("training_"):
        return "training_trace"
    if name.startswith("table_"):
        return "paper_table"
    if "gap_closed" in name:
        return "gap_closed"
    return "other"


def build_paper_tables() -> pd.DataFrame:
    table_roots = [
        CURRENT_DIR / "main_gcn_tables",
        CURRENT_DIR / "main_gat_tables",
        CURRENT_DIR / "ablations/hop_depth",
        CURRENT_DIR / "performance_gap_closed",
    ]
    rows = []
    for root in table_roots:
        for path in sorted(root.glob("*.csv")):
            df = pd.read_csv(path)
            df.insert(0, "table_path", rel(path))
            rows.append(df)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def build_coverage(primary: pd.DataFrame) -> pd.DataFrame:
    # Every run that exists is the deliberate experimental design; combos that
    # were never run were skipped on purpose, so this sheet only describes what
    # was run -- it never flags anything as "missing".
    rows = []
    for (dataset, model), group in primary.groupby(["dataset", "model"]):
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n_conditions": len(group),
                "hops": ", ".join(map(str, sorted(group["hop"].unique()))),
                "betas": ", ".join(map(str, sorted(group["beta"].unique()))),
                "methods": ", ".join(sorted(group["method"].unique())),
                "PE_variants": ", ".join(sorted(group["PE"].unique())),
                "num_clients": ", ".join(map(str, sorted(group["num_clients"].unique()))),
                "total_reps": int(group["n_reps"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "model"])


def build_data_dictionary() -> pd.DataFrame:
    rows = [
        ("result_family", "primary_10_client is the main experimental grid; client_count_ablation is the scalability/client-count ablation."),
        ("dataset", "Dataset name as reported by the experiment."),
        ("model", "Backbone model, usually GCN or GAT."),
        ("hop", "Neighborhood depth used for client-side propagated features."),
        ("method", "FedProp variant or baseline row."),
        ("PE", "yes means propagation encoding/features were enabled; no means not enabled."),
        ("beta", "Dirichlet partition parameter. Larger beta is closer to IID; beta=1 or 10 is more non-IID depending on the experiment family."),
        ("num_clients", "Number of federated clients."),
        ("num_iter", "Number of federated iterations/rounds requested by the run naming convention."),
        ("t", "Temperature or propagation hyperparameter from run naming/config."),
        ("alpha", "Alpha hyperparameter from run naming/config."),
        ("n_reps", "Number of repetitions contributing to the summarized mean/std."),
        ("mean_acc_pct", "Mean test accuracy in percentage points."),
        ("std_acc_pct", "Standard deviation of test accuracy in percentage points."),
        ("source_files", "Number of summary source files aggregated by the existing summary pipeline."),
        ("accuracy", "Formatted mean +/- std plus n for quick reading."),
        ("source_summary_path", "Summary CSV from which a row was read."),
        ("results_json_path", "Raw JSON result file for a run bundle."),
    ]
    return pd.DataFrame(rows, columns=["column", "meaning"])


def write_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.book[sheet_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for column_cells in ws.columns:
                header = str(column_cells[0].value or "")
                max_len = max([len(header), *[len(str(c.value)) for c in column_cells[1:50] if c.value is not None]], default=8)
                ws.column_dimensions[column_cells[0].column_letter].width = min(max(max_len + 2, 10), 60)


def write_guide(
    path: Path,
    master: pd.DataFrame,
    matrix: pd.DataFrame,
    raw_runs: pd.DataFrame,
    inventory: pd.DataFrame,
) -> None:
    datasets = ", ".join(sorted(master["dataset"].dropna().unique()))
    models = ", ".join(sorted(master["model"].dropna().unique()))
    methods = ", ".join(sorted(master["method"].dropna().unique()))
    text = f"""# Consolidated FedProp Results

Generated: {datetime.now().isoformat(timespec="seconds")}

This folder is the compact entrypoint for `experiments/results/current`.

## Files

- `fedprop_results_master.xlsx`: browsable Excel workbook with summary, matrix, coverage, raw-run index, paper-table rows, file inventory, and data dictionary sheets.
- `fedprop_results_master.csv`: canonical long table. Use this for filtering by dataset/model/hop/method/PE/beta/hyperparameters.
- `fedprop_results_matrix.csv`: Google-Sheets-friendly wide table. Each row is a condition and method results are columns.
- `raw_runs_index.csv`: one row per raw `results_*.json` run bundle with parsed config and aggregate accuracies.
- `csv_inventory.csv`: inventory of every CSV under `experiments/results/current`.
- `paper_ready_results.csv`: only the conditions cleared for the TMLR paper, tagged by table and main/appendix placement (regenerate with `generate_paper_ready.py`).
- `PAPER_READY_GUIDE.md`: table map and inclusion/exclusion rules for the paper-ready file.
- `TMLR_EXPERIMENTS_RESULTS_DRAFT.md`: draft Experiments and Results section.
- `RESULTS_GUIDE.md`: this guide.

## Recommended Workflow

1. Start with `fedprop_results_master.xlsx` if you want to inspect results manually.
2. Use the `master_results` sheet or `fedprop_results_master.csv` for analysis scripts.
3. Use `matrix_by_condition` or `fedprop_results_matrix.csv` when you want one Google Sheet view with datasets, hops, PE/no-PE, beta, and method columns.
4. Use `raw_runs_index` only when you need provenance for individual run bundles.
5. Use `coverage_observed` for a per-dataset/model overview of which hops, betas, methods, and PE variants were run.

## Scope

- Master rows: {len(master)}
- Matrix rows: {len(matrix)}
- Raw run bundles indexed: {len(raw_runs)}
- CSV files inventoried: {len(inventory)}
- Datasets: {datasets}
- Models: {models}
- Methods: {methods}

## Method Glossary

- `FedProp-Adj`: FedProp using adjacency-based propagation/operator information.
- `FedProp-Diff`: FedProp using diffusion-based propagation/operator information.
- `FedProp-Full` / `Full-graph`: full-graph upper/reference setting in the local summaries.
- `FedProp-Zero` / `Zero-hop`: no-neighborhood/zero-hop client feature setting.
- `PE=yes`: propagation encoding/features enabled for FedProp-Adj/FedProp-Diff runs.
- `PE=no`: propagation encoding/features disabled.

## Hyperparameter Notes

- `beta` is the Dirichlet partition heterogeneity parameter. Concretely in these results: `beta=10000` is the IID setting, `beta=10` is mildly non-IID, and `beta=1` is strongly non-IID.
- The non-IID beta deliberately differs across datasets: Cora and Citeseer use `beta=1`, while Pubmed uses `beta=10` for its non-IID 2-hop/PE conditions. This is an intentional design choice, not a gap -- do not compare non-IID rows across these datasets as if they share the same heterogeneity level.
- `hop` is the neighborhood depth, e.g. 1-hop or 2-hop.
- `num_clients`, `num_iter`, `t`, and `alpha` are carried directly from the existing summaries or parsed run names.
- Accuracy columns are percentages, not fractions.

## Coverage Philosophy

Every condition present in these files is the deliberate experimental design. Combinations that do not appear were intentionally not run; nothing should be read as "missing". The `coverage_observed` sheet summarizes what was run per dataset/model.

## Provenance Notes

`fedprop_results_master.csv` intentionally uses the already-curated summary CSVs as the source of truth. The raw JSON and training CSV files remain indexed separately because they live at a different granularity: run bundles and per-client traces rather than final condition summaries.
"""
    path.write_text(text)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    master, primary, ablations = build_master()
    matrix = build_matrix(master)
    all_summary_sources = build_all_summary_sources()
    raw_runs = build_raw_runs_index()
    inventory = build_csv_inventory()
    paper_tables = build_paper_tables()
    coverage = build_coverage(primary)
    dictionary = build_data_dictionary()

    master.to_csv(OUT_DIR / "fedprop_results_master.csv", index=False)
    matrix.to_csv(OUT_DIR / "fedprop_results_matrix.csv", index=False)
    raw_runs.to_csv(OUT_DIR / "raw_runs_index.csv", index=False)
    inventory.to_csv(OUT_DIR / "csv_inventory.csv", index=False)

    sheets = {
        "master_results": master,
        "matrix_by_condition": matrix,
        "primary_10_client": primary,
        "client_ablation": ablations,
        "coverage_observed": coverage,
        "raw_runs_index": raw_runs,
        "paper_table_rows": paper_tables,
        "all_summary_sources": all_summary_sources,
        "csv_inventory": inventory,
        "data_dictionary": dictionary,
    }
    write_workbook(sheets, OUT_DIR / "fedprop_results_master.xlsx")
    write_guide(OUT_DIR / "RESULTS_GUIDE.md", master, matrix, raw_runs, inventory)

    print(f"Wrote consolidated results to {rel(OUT_DIR)}")
    print(f"master rows: {len(master)}")
    print(f"matrix rows: {len(matrix)}")
    print(f"raw run bundles: {len(raw_runs)}")
    print(f"csv files inventoried: {len(inventory)}")


if __name__ == "__main__":
    main()
