"""Render a summary CSV as a small deterministic LaTeX table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def latex_table(csv_path: str | Path, columns: list[str]) -> str:
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = [column for column in columns if column not in (rows[0].keys() if rows else columns)]
    if missing:
        raise ValueError(f"columns not present in summary CSV: {missing}")
    escaped = lambda value: str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    lines = [r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule", " & ".join(escaped(c) for c in columns) + r" \\", r"\midrule"]
    lines.extend(" & ".join(escaped(row.get(column, "")) for column in columns) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv")
    parser.add_argument("--columns", nargs="+", default=["dataset", "method", "seed", "primary_test_accuracy"])
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    text = latex_table(args.summary_csv, args.columns) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
