"""Generate compact CSVs for the main GAT accuracy tables.

Primary outputs (hop=2, best PE per row):
  - table_2a_iid_gat_accuracy.csv
  - table_2b_noniid_gat_accuracy.csv
  - table_2a_iid_gat_accuracy_long.csv   (provenance)
  - table_2b_noniid_gat_accuracy_long.csv

GAT data is available only at hop=2, so no hop ablation is generated here.
For each FedProp/Full-graph/Zero-hop row the best PE (yes or no) is selected
and recorded in the long CSV.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[3]
CURRENT_SUMMARY = REPO / "experiments/results/current/summary_current_live_preferred.csv"
FEDGAT_TABLE = REPO / "experiments/baselines/results/fedgat_planetoid.csv"
OUT_DIR = REPO / "experiments/results/current/main_gat_tables"

DATASETS = ["Cora", "Citeseer", "Pubmed", "OGBN-ArXiv"]
DATASET_ALIASES = {
    "Cora": "Cora",
    "Citeseer": "Citeseer",
    "Pubmed": "Pubmed",
    "OGBN-ArXiv": "ogbn-arxiv",
}

ROWS = [
    "Centralized GAT",
    "FedProp-Full",
    "FedProp-Zero",
    "FedProp-Adj",
    "FedProp-Diff",
    "DistGAT",
    "FedGAT",
]


def fmt_acc(mean_pct: float | None, std_pct: float | None) -> str:
    if mean_pct is None or pd.isna(mean_pct):
        return ""
    if std_pct is None or pd.isna(std_pct):
        return f"{mean_pct:.2f}"
    return f"{mean_pct:.2f} ± {std_pct:.2f}"


def display_method(method: str) -> str:
    return {
        "Centralized-GAT": "Centralized GAT",
        "Full-graph": "FedProp-Full",
        "Zero-hop": "FedProp-Zero",
        "FedProp-Adj": "FedProp-Adj",
        "FedProp-Diff": "FedProp-Diff",
        "DistGAT": "DistGAT",
        "FedGAT": "FedGAT",
    }.get(method, method)


def empty_record(dataset: str, method: str, beta: int, source: str, notes: str = "missing") -> dict:
    return {
        "dataset": dataset,
        "method": method,
        "display_method": display_method(method),
        "table_beta": beta,
        "source_beta": np.nan,
        "source_hop": np.nan,
        "source_pe": np.nan,
        "mean_acc_pct": np.nan,
        "std_acc_pct": np.nan,
        "n_reps": np.nan,
        "source": source,
        "notes": notes,
    }


def load_owned_results() -> pd.DataFrame:
    df = pd.read_csv(CURRENT_SUMMARY)
    return df[df["model"].eq("GAT")].copy()


def pick_owned(df: pd.DataFrame, dataset: str, beta: int, method: str) -> dict:
    source_dataset = DATASET_ALIASES[dataset]
    rows = df[
        df["dataset"].eq(source_dataset)
        & df["hop"].eq(2)
        & df["beta"].eq(beta)
        & df["method"].eq(method)
    ].copy()
    if rows.empty:
        return empty_record(
            dataset,
            method,
            beta,
            "FedProp current summary",
            f"No hop=2 GAT result for this dataset/beta/method",
        )

    # Pick best PE (yes or no) at hop=2
    row = rows.sort_values(["mean_acc_pct", "n_reps"], ascending=[False, False]).iloc[0]
    return {
        "dataset": dataset,
        "method": method,
        "display_method": display_method(method),
        "table_beta": beta,
        "source_beta": int(row["beta"]),
        "source_hop": 2,
        "source_pe": str(row["PE"]),
        "mean_acc_pct": float(row["mean_acc_pct"]),
        "std_acc_pct": float(row["std_acc_pct"]) if pd.notna(row["std_acc_pct"]) else np.nan,
        "n_reps": int(row["n_reps"]),
        "source": "FedProp current summary",
        "notes": f"hop=2; best PE={row['PE']} selected",
    }


def fedgat_baseline_record(
    fedgat: pd.DataFrame,
    dataset: str,
    table_beta: int,
    method: str,
    source_beta: int | None = None,
) -> dict:
    if dataset == "OGBN-ArXiv":
        return empty_record(
            dataset,
            method,
            table_beta,
            "Ambekar et al. 2024 (FedGAT)",
            "FedGAT paper does not report OGBN-ArXiv",
        )

    if method == "Centralized-GAT":
        rows = fedgat[
            fedgat["dataset"].eq(dataset)
            & fedgat["method"].eq(method)
            & fedgat["partition_regime"].eq("peak")
        ]
    else:
        rows = fedgat[
            fedgat["dataset"].eq(dataset)
            & fedgat["method"].eq(method)
            & fedgat["beta"].eq(source_beta if source_beta is not None else table_beta)
        ]

    if rows.empty:
        return empty_record(dataset, method, table_beta, "Ambekar et al. 2024 (FedGAT)")

    row = rows.iloc[0]
    notes = "" if pd.isna(row.get("notes", np.nan)) else str(row["notes"])
    actual_beta = np.nan if pd.isna(row["beta"]) else int(row["beta"])
    if method != "Centralized-GAT" and actual_beta != table_beta:
        notes = (notes + "; " if notes else "") + (
            f"source beta={actual_beta}; table beta={table_beta}"
        )

    n_reps = np.nan if method == "Centralized-GAT" else 10
    if method != "Centralized-GAT":
        notes = (notes + "; " if notes else "") + "FedGAT reports 10 runs"

    return {
        "dataset": dataset,
        "method": method,
        "display_method": display_method(method),
        "table_beta": table_beta,
        "source_beta": actual_beta,
        "source_hop": np.nan,
        "source_pe": np.nan,
        "mean_acc_pct": float(row["mean_accuracy"]) * 100,
        "std_acc_pct": float(row["std"]) * 100 if pd.notna(row["std"]) else np.nan,
        "n_reps": n_reps,
        "source": "Ambekar et al. 2024 (FedGAT)",
        "notes": notes,
    }


def build_table(table_name: str, beta_by_dataset: dict[str, int], fedgat_beta_by_dataset: dict[str, int]) -> pd.DataFrame:
    owned = load_owned_results()
    fedgat = pd.read_csv(FEDGAT_TABLE)
    records = []

    for dataset in DATASETS:
        table_beta = beta_by_dataset[dataset]
        baseline_beta = fedgat_beta_by_dataset[dataset]
        records.append(fedgat_baseline_record(fedgat, dataset, table_beta, "Centralized-GAT"))
        records.append(pick_owned(owned, dataset, table_beta, "Full-graph"))
        records.append(pick_owned(owned, dataset, table_beta, "Zero-hop"))
        records.append(pick_owned(owned, dataset, table_beta, "FedProp-Adj"))
        records.append(pick_owned(owned, dataset, table_beta, "FedProp-Diff"))
        records.append(fedgat_baseline_record(fedgat, dataset, table_beta, "DistGAT", baseline_beta))
        records.append(fedgat_baseline_record(fedgat, dataset, table_beta, "FedGAT", baseline_beta))

    long = pd.DataFrame(records)
    long["table"] = table_name
    long["cell"] = [fmt_acc(m, s) for m, s in zip(long["mean_acc_pct"], long["std_acc_pct"])]
    return long


def wide_from_long(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ROWS:
        row = {"Method": method}
        for dataset in DATASETS:
            match = long[
                long["display_method"].eq(method)
                & long["dataset"].eq(dataset)
            ]
            row[dataset] = "" if match.empty else match.iloc[0]["cell"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    iid_beta = {dataset: 10000 for dataset in DATASETS}
    iid_fedgat_beta = {dataset: 10000 for dataset in DATASETS}

    # FedGAT reports beta=1 as its non-IID setting, and our GAT FedProp
    # summaries also include beta=1 for the Planetoid datasets.
    noniid_beta = {dataset: 1 for dataset in DATASETS}
    noniid_fedgat_beta = {dataset: 1 for dataset in DATASETS}

    iid_long = build_table("Table 2a IID GAT accuracy", iid_beta, iid_fedgat_beta)
    noniid_long = build_table("Table 2b non-IID GAT accuracy", noniid_beta, noniid_fedgat_beta)

    wide_from_long(iid_long).to_csv(OUT_DIR / "table_2a_iid_gat_accuracy.csv", index=False)
    wide_from_long(noniid_long).to_csv(OUT_DIR / "table_2b_noniid_gat_accuracy.csv", index=False)
    iid_long.to_csv(OUT_DIR / "table_2a_iid_gat_accuracy_long.csv", index=False)
    noniid_long.to_csv(OUT_DIR / "table_2b_noniid_gat_accuracy_long.csv", index=False)

    print(f"Wrote primary hop=2 tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
