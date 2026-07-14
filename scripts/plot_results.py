"""Create a simple method/seed accuracy plot from a summary CSV.

Matplotlib is imported only when this script is run; the experiment core does
not acquire a plotting dependency.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def plot_results(csv_path: str | Path, output: str | Path, metric: str = "primary_test_accuracy") -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("plotting requires optional matplotlib") from exc
    values: dict[str, list[float]] = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get(metric) not in {None, "", "None"}:
                values[row.get("method", "unknown")].append(float(row[metric]))
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.boxplot([values[key] for key in sorted(values)], labels=sorted(values), showmeans=True)
    axis.set_ylabel(metric)
    axis.set_xlabel("method")
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="primary_test_accuracy")
    args = parser.parse_args(argv)
    plot_results(args.summary_csv, args.output, args.metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
