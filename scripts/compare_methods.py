"""Compute paired, seed-matched comparisons from ``summarize_results`` CSV.

This is intentionally dependency-free: it reports the paired mean difference,
sample standard deviation, a two-sided normal-approximation p-value for the
paired t statistic, and the exact sign-test p-value.  It never reads datasets
or launches training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping


def _key(row: Mapping[str, str]) -> tuple[str, str]:
    return (row.get("dataset", ""), row.get("seed", ""))


def paired_comparison(
    rows: Iterable[Mapping[str, str]], method_a: str, method_b: str,
    metric: str = "primary_test_accuracy",
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        method = row.get("method")
        if method not in {method_a, method_b}:
            continue
        raw = row.get(metric, "")
        if raw in {"", "None", "null"}:
            continue
        try:
            grouped.setdefault(_key(row), {})[method] = float(raw)
        except ValueError:
            continue
    differences = [values[method_a] - values[method_b] for values in grouped.values()
                   if method_a in values and method_b in values]
    result: dict[str, Any] = {
        "method_a": method_a, "method_b": method_b, "metric": metric,
        "paired_count": len(differences), "mean_difference": None,
        "std_difference": None, "t_statistic": None, "p_value_normal": None,
        "sign_test_p_value": None,
    }
    if not differences:
        return result
    result["mean_difference"] = mean(differences)
    if len(differences) < 2:
        result["std_difference"] = 0.0
        return result
    sd = stdev(differences)
    result["std_difference"] = sd
    if sd == 0.0:
        result["t_statistic"] = math.inf if result["mean_difference"] else 0.0
        result["p_value_normal"] = 0.0 if result["mean_difference"] else 1.0
    else:
        t = result["mean_difference"] / (sd / math.sqrt(len(differences)))
        result["t_statistic"] = t
        result["p_value_normal"] = math.erfc(abs(t) / math.sqrt(2.0))
    nonzero = [value for value in differences if value != 0]
    k = sum(value > 0 for value in nonzero)
    n = len(nonzero)
    if n == 0:
        result["sign_test_p_value"] = 1.0
    else:
        result["sign_test_p_value"] = min(
            1.0, 2.0 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2 ** n)
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv")
    parser.add_argument("--method-a", required=True)
    parser.add_argument("--method-b", required=True)
    parser.add_argument("--metric", default="primary_test_accuracy")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    with Path(args.summary_csv).open(newline="", encoding="utf-8") as handle:
        result = paired_comparison(csv.DictReader(handle), args.method_a, args.method_b, args.metric)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
