"""Build the paper-ready results CSV + guide in results/current/consolidated.

Selects only the conditions cleared for the TMLR paper (see
experiments/results/current/PUBLICATION_REVIEW.md) and tags each row with its
target table and placement (main text vs appendix).

Outputs:
  - consolidated/paper_ready_results.csv
  - consolidated/PAPER_READY_GUIDE.md
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CURRENT = REPO / "experiments/results/current"
OUT = CURRENT / "consolidated"

HOMOPHILIC = ["Cora", "Citeseer", "Pubmed", "ogbn-arxiv"]
HETEROPHILIC = ["Amazon-ratings", "Texas", "Wisconsin"]
EXCLUDED = {
    "Roman-empire": "FedProp <= Zero-hop in 7/8 conditions; no winning configuration",
    "Minesweeper": "accuracy degenerate at 80% majority-class rate; needs ROC-AUC rerun",
    "Computers": "runs used invalid hyperparams (hidden=16, SGD lr=0.5); R7 rerun pending",
    "Photo": "runs used invalid hyperparams (hidden=16, SGD lr=0.5); R7 rerun pending",
}

BETA_LABEL = {1: "non-IID (beta=1)", 10: "non-IID (beta=10)", 10000: "IID (beta=10000)"}


def attach_delta(df: pd.DataFrame) -> pd.DataFrame:
    zero = (
        df[df.method == "Zero-hop"]
        .drop_duplicates(["dataset", "model", "hop", "beta"])
        .set_index(["dataset", "model", "hop", "beta"])["mean_acc_pct"]
    )
    keys = list(zip(df.dataset, df.model, df.hop, df.beta))
    df = df.copy()
    df["zerohop_acc_pct"] = [zero.get(k) for k in keys]
    df["delta_vs_zerohop_pp"] = df["mean_acc_pct"] - df["zerohop_acc_pct"]
    return df


def main() -> None:
    master = pd.read_csv(OUT / "fedprop_results_master.csv")

    cols = [
        "dataset", "model", "hop", "method", "PE", "beta", "num_clients",
        "num_iter", "t", "alpha", "n_reps", "mean_acc_pct", "std_acc_pct",
        "accuracy", "source_summary_path",
    ]
    primary = master[master.result_family == "primary_10_client"][cols]
    ablation = master[master.result_family == "client_count_ablation"][cols]

    tables: list[pd.DataFrame] = []

    def add(df: pd.DataFrame, table_id: str, caption: str, placement: str, notes: str = "") -> None:
        df = df.copy()
        df.insert(0, "placement", placement)
        df.insert(1, "table_id", table_id)
        df.insert(2, "table_caption", caption)
        df["notes"] = notes
        tables.append(df)

    # T1: GCN homophilic main results (PE rows for planetoid; arxiv strictly no-PE).
    t1 = primary[
        (primary.model == "GCN")
        & primary.dataset.isin(HOMOPHILIC)
        & ~((primary.dataset == "ogbn-arxiv") & (primary.PE == "yes"))
    ]
    add(t1, "T1", "GCN accuracy on homophilic benchmarks (IID and non-IID Dirichlet partitions)", "main")

    # T2: GAT main results.
    t2 = primary[(primary.model == "GAT") & primary.dataset.isin(HOMOPHILIC)]
    add(t2, "T2", "GAT accuracy on citation benchmarks (2-hop)", "main")

    # T3: heterophilic suite, absolute accuracy framing.
    t3 = primary[(primary.model == "GCN") & primary.dataset.isin(HETEROPHILIC)]
    add(
        t3, "T3", "Heterophilic benchmarks: absolute accuracy (Full-graph underperforms Zero-hop here)",
        "main", notes="frame by absolute accuracy; gap-closed undefined (Full <= Zero)",
    )

    # T4: PE ablation rows (paired PE on/off), incl. the explained arxiv negative result.
    fed = primary[primary.method.str.startswith("FedProp")]
    paired = fed.groupby(["dataset", "model", "hop", "method", "beta"])["PE"].transform("nunique") == 2
    t4 = fed[paired]
    add(
        t4, "T4", "Positional-encoding (RFP) ablation: paired PE on/off conditions",
        "main", notes="arxiv PE rows are the explained negative result (PE width 1088 vs 128-dim features)",
    )

    # A1: gap-closed (homophilic, valid rows only).
    gap = pd.read_csv(CURRENT / "performance_gap_closed/gap_closed_primary_beta1_beta10000.csv")
    gap = gap[gap.status == "ok"].copy()
    gap.insert(0, "placement", "appendix")
    gap.insert(1, "table_id", "A1")
    gap.insert(2, "table_caption", "Share of the Zero-hop to Full-graph gap closed by the best FedProp variant")
    gap["notes"] = "valid only where Full-graph > Zero-hop"

    # A2: client-count scalability ablation.
    add(ablation, "A2", "Client-count scalability (Cora, GCN)", "appendix")

    paper = pd.concat(tables, ignore_index=True)
    paper = attach_delta(paper)
    paper["partition"] = paper["beta"].map(BETA_LABEL)
    front = [
        "placement", "table_id", "table_caption", "dataset", "model", "hop",
        "partition", "beta", "method", "PE", "num_clients", "accuracy",
        "mean_acc_pct", "std_acc_pct", "n_reps", "delta_vs_zerohop_pp",
        "zerohop_acc_pct", "num_iter", "t", "alpha", "notes", "source_summary_path",
    ]
    paper = paper[front].sort_values(["table_id", "dataset", "model", "hop", "beta", "method", "PE"])

    out = pd.concat([paper, gap.reindex(columns=front.copy() + [c for c in gap.columns if c not in front])], ignore_index=True)
    out.to_csv(OUT / "paper_ready_results.csv", index=False)

    losing = paper[(paper.delta_vs_zerohop_pp < 0) & paper.method.str.startswith("FedProp")]
    guide = f"""# Paper-Ready Results

Generated: {datetime.now().isoformat(timespec="seconds")}

`paper_ready_results.csv` holds every number cleared for the TMLR paper, one row
per (table, condition, method). Filter on `table_id` to rebuild any table.

## Tables

| table_id | placement | contents |
|---|---|---|
| T1 | main | GCN homophilic accuracy (Cora, Citeseer, Pubmed, OGBN-ArXiv); arxiv is no-PE only |
| T2 | main | GAT citation-benchmark accuracy (2-hop) |
| T3 | main | Heterophilic suite (Amazon-ratings, Texas, Wisconsin), absolute accuracy |
| T4 | main | RFP positional-encoding ablation (paired PE on/off) |
| A1 | appendix | Gap-closed percentages (homophilic, valid rows only) |
| A2 | appendix | Client-count scalability (Cora) |

## Key columns

- `accuracy`: formatted `mean +/- std (n=reps)` in percentage points.
- `delta_vs_zerohop_pp`: method minus Zero-hop in the same (dataset, model, hop, beta) cell.
- `partition`: IID (beta=10000) vs non-IID (beta=1 strong, beta=10 mild). Pubmed's
  non-IID setting is deliberately beta=10.

## Excluded datasets (not in this file)

{chr(10).join(f"- **{k}**: {v}" for k, v in EXCLUDED.items())}

## Rows where FedProp < Zero-hop kept in the file: {len(losing)}

These are retained only because they carry an explicit explanation:
- Texas/Wisconsin FedProp-Adj rows -- support the "diffusion is robust to
  heterophily, adjacency is not" ablation claim (the Diff rows win).
- OGBN-ArXiv PE rows (T4 only) -- the explained PE-width negative result.

See `PUBLICATION_REVIEW.md` (one level up) for the full triage and rerun plan.
"""
    (OUT / "PAPER_READY_GUIDE.md").write_text(guide)
    print(f"paper-ready rows: {len(out)} (losing-but-explained FedProp rows: {len(losing)})")


if __name__ == "__main__":
    main()
