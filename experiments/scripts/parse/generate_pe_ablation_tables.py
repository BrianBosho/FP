"""Generate PE ablation tables for GCN and GAT across hop depths.

GCN outputs (experiments/results/current/main_gcn_tables/):
  table_pe_ablation_hop1_gcn.csv  — hop=1, 4 datasets
  table_pe_ablation_hop2_gcn.csv  — hop=2, 4 datasets

GAT outputs (experiments/results/current/main_gat_tables/):
  table_pe_ablation_hop2_gat.csv  — hop=2, Planetoid only (no hop=1 / no OGBN-ArXiv data)

Rows for every table:
  FedProp-Zero, FedProp-Full,
  FedProp-Adj,  FedProp-Adj-PE,
  FedProp-Diff, FedProp-Diff-PE

Columns: one (β=1) / (β=10K) pair per dataset.

Footnotes:
  * = n_reps < 10 (preliminary)
  † = β=1 unavailable; fell back to β=10
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[3]
CURRENT_SUMMARY = REPO / "experiments/results/current/summary_current_live_preferred.csv"
GCN_OUT_DIR = REPO / "experiments/results/current/main_gcn_tables"
GAT_OUT_DIR = REPO / "experiments/results/current/main_gat_tables"

ALL_DATASETS = ["Cora", "Citeseer", "Pubmed", "OGBN-ArXiv"]
PLANETOID_DATASETS = ["Cora", "Citeseer", "Pubmed"]

DATASET_ALIASES = {
    "Cora": "Cora",
    "Citeseer": "Citeseer",
    "Pubmed": "Pubmed",
    "OGBN-ArXiv": "ogbn-arxiv",
}

# For non-IID column: try β=1 first, fall back to β=10.
NONIID_BETA_PRIORITY = [1, 10]
IID_BETA = 10000

# (display_name, internal_method, PE)
ROW_SPECS: list[tuple[str, str, str]] = [
    ("FedProp-Zero",    "Zero-hop",     "no"),
    ("FedProp-Full",    "Full-graph",   "no"),
    ("FedProp-Adj",     "FedProp-Adj",  "no"),
    ("FedProp-Adj-PE",  "FedProp-Adj",  "yes"),
    ("FedProp-Diff",    "FedProp-Diff", "no"),
    ("FedProp-Diff-PE", "FedProp-Diff", "yes"),
]


def fmt_acc(
    mean: float | None,
    std: float | None,
    n_reps: int | None,
    used_beta: int | None,
    requested_beta: int,
) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "—"
    s = f"{mean:.2f} ± {std:.2f}" if (std is not None and not np.isnan(std)) else f"{mean:.2f}"
    if n_reps is not None and n_reps < 10:
        s += "*"
    if used_beta is not None and used_beta != requested_beta:
        s += "†"
    return s


def lookup(
    df: pd.DataFrame,
    dataset: str,
    method: str,
    pe: str,
    beta_priority: list[int],
) -> tuple[float | None, float | None, int | None, int | None]:
    """Return (mean_acc_pct, std_acc_pct, n_reps, used_beta) for first matching beta."""
    src = DATASET_ALIASES[dataset]
    pool = df[df["dataset"].eq(src) & df["method"].eq(method) & df["PE"].eq(pe)]
    if pool.empty:
        return None, None, None, None
    for beta in beta_priority:
        match = pool[pool["beta"].eq(beta)]
        if not match.empty:
            r = match.sort_values("n_reps", ascending=False).iloc[0]
            std = float(r["std_acc_pct"]) if pd.notna(r["std_acc_pct"]) else None
            return float(r["mean_acc_pct"]), std, int(r["n_reps"]), beta
    return None, None, None, None


def build_table(df: pd.DataFrame, model: str, hop: int, datasets: list[str]) -> pd.DataFrame:
    subset = df[(df["model"] == model) & (df["hop"] == hop)].copy()

    records = []
    for display_name, method, pe in ROW_SPECS:
        row: dict[str, str] = {"Method": display_name}
        for dataset in datasets:
            mean, std, n, used = lookup(subset, dataset, method, pe, NONIID_BETA_PRIORITY)
            row[f"{dataset} (β=1)"] = fmt_acc(mean, std, n, used, 1)

            mean, std, n, used = lookup(subset, dataset, method, pe, [IID_BETA])
            row[f"{dataset} (β=10K)"] = fmt_acc(mean, std, n, used, IID_BETA)
        records.append(row)

    return pd.DataFrame(records)


def print_and_save(table: pd.DataFrame, out_path: Path, label: str) -> None:
    table.to_csv(out_path, index=False)
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")
    print(table.to_string(index=False))
    print(f"\nSaved → {out_path.relative_to(REPO)}")


def main() -> None:
    GCN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    GAT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CURRENT_SUMMARY)

    # --- GCN: hop=1 and hop=2, all 4 datasets ---
    for hop in [1, 2]:
        table = build_table(df, "GCN", hop, ALL_DATASETS)
        out_path = GCN_OUT_DIR / f"table_pe_ablation_hop{hop}_gcn.csv"
        print_and_save(table, out_path, f"GCN  hop={hop}  (all datasets)")

    # --- GAT: hop=2 only, Planetoid datasets ---
    table = build_table(df, "GAT", 2, PLANETOID_DATASETS)
    out_path = GAT_OUT_DIR / "table_pe_ablation_hop2_gat.csv"
    print_and_save(table, out_path, "GAT  hop=2  (Planetoid)")

    print("\nFootnotes:")
    print("  * n_reps < 10 (preliminary result)")
    print("  † β=1 unavailable; fell back to β=10")


if __name__ == "__main__":
    main()
