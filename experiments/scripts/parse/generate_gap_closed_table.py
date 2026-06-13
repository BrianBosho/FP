"""Generate FedProp performance-gap-closed summary tables.

Gap closed is computed as:

    (best_fedprop - zero_hop) / (full_graph - zero_hop) * 100

for GCN, no-PE rows in experiments/results/current/summary_current_live_preferred.csv.
Rows where Full-graph does not improve over Zero-hop are reported, but the
gap-closed percentage is left blank because the recovery denominator is not
meaningful.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[3]
INPUT = REPO / "experiments/results/current/summary_current_live_preferred.csv"
OUT_DIR = REPO / "experiments/results/current/performance_gap_closed"
FIG_DIR = REPO / "experiments/figures/performance_gap_closed"

TARGET_DATASETS = {
    "Cora": "Cora",
    "Citeseer": "Citeseer",
    "Pubmed": "Pubmed",
    "ogbn-arxiv": "OGBN-ArXiv",
    "Computers": "Amazon-Computers",
    "Photo": "Amazon-Photos",
}

BETA_LABELS = {
    1: "non-IID (beta=1)",
    10: "non-IID (beta=10)",
    10000: "IID (beta=10000)",
}

FEDPROP_METHODS = ["FedProp-Adj", "FedProp-Diff"]
MIN_STABLE_GAP_PP = 2.0


def _pick_single(group: pd.DataFrame, method: str) -> pd.Series | None:
    rows = group[group["method"].eq(method)]
    if rows.empty:
        return None
    return rows.sort_values(["n_reps", "mean_acc_pct"], ascending=[False, False]).iloc[0]


def _best_fedprop(group: pd.DataFrame) -> pd.Series | None:
    rows = group[group["method"].isin(FEDPROP_METHODS)]
    if rows.empty:
        return None
    return rows.sort_values(["mean_acc_pct", "n_reps"], ascending=[False, False]).iloc[0]


def build_gap_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[
        df["dataset"].isin(TARGET_DATASETS)
        & df["model"].eq("GCN")
        & df["PE"].eq("no")
    ].copy()
    df["dataset_display"] = df["dataset"].map(TARGET_DATASETS)

    records = []
    group_cols = ["dataset_display", "dataset", "beta", "hop", "num_clients"]
    for (dataset_display, dataset_raw, beta, hop, num_clients), group in df.groupby(group_cols):
        zero = _pick_single(group, "Zero-hop")
        full = _pick_single(group, "Full-graph")
        best = _best_fedprop(group)

        record = {
            "dataset": dataset_display,
            "source_dataset": dataset_raw,
            "beta": int(beta),
            "beta_label": BETA_LABELS.get(int(beta), f"beta={int(beta)}"),
            "hop": int(hop),
            "num_clients": int(num_clients),
            "zero_acc_pct": np.nan,
            "full_acc_pct": np.nan,
            "best_fedprop_method": None,
            "best_fedprop_acc_pct": np.nan,
            "gain_vs_zero_pp": np.nan,
            "full_gap_pp": np.nan,
            "gap_closed_pct": np.nan,
            "gap_closed_clipped_pct": np.nan,
            "status": "ok",
            "zero_n_reps": np.nan,
            "full_n_reps": np.nan,
            "fedprop_n_reps": np.nan,
        }

        if zero is not None:
            record["zero_acc_pct"] = float(zero["mean_acc_pct"])
            record["zero_n_reps"] = int(zero["n_reps"])
        if full is not None:
            record["full_acc_pct"] = float(full["mean_acc_pct"])
            record["full_n_reps"] = int(full["n_reps"])
        if best is not None:
            record["best_fedprop_method"] = str(best["method"])
            record["best_fedprop_acc_pct"] = float(best["mean_acc_pct"])
            record["fedprop_n_reps"] = int(best["n_reps"])

        if zero is None or full is None:
            record["status"] = "missing_zero_or_full"
        elif best is None:
            record["status"] = "missing_fedprop"
        else:
            zero_acc = record["zero_acc_pct"]
            full_acc = record["full_acc_pct"]
            best_acc = record["best_fedprop_acc_pct"]
            gain = best_acc - zero_acc
            full_gap = full_acc - zero_acc
            record["gain_vs_zero_pp"] = gain
            record["full_gap_pp"] = full_gap
            if full_gap <= 0:
                record["status"] = "no_positive_gap"
            elif full_gap < MIN_STABLE_GAP_PP:
                record["status"] = "unstable_tiny_gap"
            else:
                gap_closed = 100.0 * gain / full_gap
                record["gap_closed_pct"] = gap_closed
                record["gap_closed_clipped_pct"] = min(100.0, max(0.0, gap_closed))
                if gain < 0:
                    record["status"] = "fedprop_below_zero"

        records.append(record)

    out = pd.DataFrame(records)
    dataset_order = {name: i for i, name in enumerate(TARGET_DATASETS.values())}
    out["_dataset_order"] = out["dataset"].map(dataset_order)
    out = out.sort_values(["_dataset_order", "beta", "hop"]).drop(columns="_dataset_order")
    return out


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    display_cols = [
        "dataset",
        "beta_label",
        "hop",
        "zero_acc_pct",
        "full_acc_pct",
        "best_fedprop_method",
        "best_fedprop_acc_pct",
        "gain_vs_zero_pp",
        "full_gap_pp",
        "gap_closed_pct",
        "status",
    ]
    md = df[display_cols].copy()
    for col in [
        "zero_acc_pct",
        "full_acc_pct",
        "best_fedprop_acc_pct",
        "gain_vs_zero_pp",
        "full_gap_pp",
        "gap_closed_pct",
    ]:
        md[col] = md[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")

    text = [
        "# FedProp Performance Gap Closed",
        "",
        "Formula: `(best FedProp - Zero-hop) / (Full-graph - Zero-hop) * 100`.",
        "",
        "Scope: GCN, no positional encoding, Planetoid + OGBN-ArXiv + homophilic Amazon datasets.",
        "Amazon-ratings is excluded because it is tracked under the heterophilic suite.",
        "",
        "Rows marked `no_positive_gap` have Full-graph <= Zero-hop, so gap-closed is not meaningful.",
        "",
        md.to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(text))


def write_valid_gap_figure(df: pd.DataFrame, path: Path) -> None:
    valid = df[df["status"].eq("ok")].copy()
    if valid.empty:
        return

    valid["label"] = (
        valid["dataset"]
        + "\n"
        + valid["beta"].astype(str)
        + ", L"
        + valid["hop"].astype(str)
    )
    fig, ax = plt.subplots(figsize=(max(8, len(valid) * 0.7), 4.8))
    colors = np.where(valid["gap_closed_pct"] >= 100, "#2ca02c", "#1f77b4")
    ax.bar(valid["label"], valid["gap_closed_pct"], color=colors)
    ax.axhline(100, color="#555555", linestyle=":", linewidth=1.2)
    ax.set_ylabel("Gap closed (%)")
    ax.set_title("FedProp Best Variant: Performance Gap Closed")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)
    table = build_gap_table(df)
    table.to_csv(OUT_DIR / "gap_closed_detailed.csv", index=False)

    primary = table[table["beta"].isin([1, 10000])].copy()
    primary.to_csv(OUT_DIR / "gap_closed_primary_beta1_beta10000.csv", index=False)
    write_markdown(primary, OUT_DIR / "gap_closed_primary_beta1_beta10000.md")
    write_valid_gap_figure(primary, FIG_DIR / "gap_closed_primary_beta1_beta10000")

    print(f"Wrote {OUT_DIR / 'gap_closed_detailed.csv'}")
    print(f"Wrote {OUT_DIR / 'gap_closed_primary_beta1_beta10000.csv'}")
    print(f"Wrote {OUT_DIR / 'gap_closed_primary_beta1_beta10000.md'}")
    print(f"Wrote figures under {FIG_DIR}")


if __name__ == "__main__":
    main()
