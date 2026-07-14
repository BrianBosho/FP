"""Regression tests for summarize_reconstruction.py (code-review findings 2, 7).

Uses small synthetic result documents written directly to a tmp results dir
(no real datasets, no runner invocation needed for most cases) to check:

* legacy (pre-role-field) result files are skipped, not silently merged in;
* a partition/edge-hash mismatch between documents sharing
  (dataset, K, beta, seed) is a hard failure, not a warning;
* seed_summary groups by (K, hop) as well as (dataset, method, beta, checkpoint)
  so sweeps with different client counts are never silently averaged together;
* the main-table renderer falls back to the dominant (K, hop) and reports what
  it excluded, rather than picking one arbitrarily via dict overwrite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.fedgnn.analysis import summarize_reconstruction as S


def _stub_stats(sse=1.0, energy=4.0):
    return {
        "feature_sse": sse, "feature_target_energy": energy,
        "cosine_sum": 0.0, "cosine_count": 0, "pred_zero_count": 0, "true_zero_count": 0,
        "aggregate_sse": sse, "aggregate_target_energy": energy,
        "owned_message_fro": 1.0, "remote_message_fro": 1.0,
        "on_support_sse": 0.0, "off_support_sse": 0.0,
        "support_pos_count": 0, "support_zero_count": 0,
        "ap_sum": 0.0, "ap_count": 0,
        "n_owned": 5, "n_remote": 5, "n_boundary_owned": 3, "n_edges": 10,
        "n_uncovered_remote": 0,
    }


def _doc(role, dataset, K, hop, beta, seed, methods_and_checkpoints, phash="ph1", ehash="eh1", path_tag=""):
    ss = {m: {cp: [_stub_stats()] for cp in cps} for m, cps in methods_and_checkpoints.items()}
    return {
        "schema_version": 2,
        "run": {"role": role, "dataset": dataset, "num_clients": K, "hop": hop,
               "beta_part": beta, "seed": seed},
        "dataset": {"dataset": dataset},
        "partition": {"partition_hash": phash, "run_edge_hash": ehash,
                     "cross_client_edge_rate": 0.5, "boundary_node_rate": 0.5,
                     "remote_occurrences_per_owned_node": 1.0},
        "clients": {"counts": [], "sufficient_statistics": ss},
        "_path": path_tag,
    }


def _write(root: Path, subpath: str, doc: dict):
    p = root / subpath
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p


# ---------------------------------------------------------------------------
# Legacy-file skip (pre-fix documents without run.role)
# ---------------------------------------------------------------------------


def test_legacy_file_without_role_is_skipped(tmp_path):
    legacy = {
        "schema_version": 2,
        "run": {"dataset": "cora", "num_clients": 10, "hop": 1, "beta_part": 1, "seed": 0},
        "dataset": {}, "partition": {"partition_hash": "x", "run_edge_hash": "y"},
        "clients": {"counts": [], "sufficient_statistics": {
            "diffusion": {"zero": {"final": [_stub_stats()]}},
        }},
    }
    _write(tmp_path, "diffusion/cora/beta1_seed0.json", legacy)
    new_doc = _doc("baselines", "cora", 10, 1, 1, 0, {"zero": ["final"]})
    _write(tmp_path, "baselines/cora/beta1_seed0_h1.json", new_doc)

    results, n_legacy = S._load_results(tmp_path)
    assert n_legacy == 1
    assert len(results) == 1
    assert results[0]["run"]["role"] == "baselines"


# ---------------------------------------------------------------------------
# Finding 7: hash mismatch must hard-fail
# ---------------------------------------------------------------------------


def test_partition_hash_mismatch_is_detected():
    a = _doc("baselines", "cora", 10, 1, 1, 0, {"zero": ["final"]}, phash="A", path_tag="a.json")
    b = _doc("propagation", "cora", 10, 1, 1, 0, {"diffusion": ["50"]}, phash="B", path_tag="b.json")
    problems = S._check_partition_consistency([a, b])
    assert len(problems) >= 1
    assert "partition_hash mismatch" in problems[0]


def test_main_raises_on_hash_mismatch(tmp_path, monkeypatch):
    a = _doc("baselines", "cora", 10, 1, 1, 0, {"zero": ["final"]}, phash="A")
    b = _doc("propagation", "cora", 10, 1, 1, 0, {"diffusion": ["50"]}, phash="B")
    _write(tmp_path, "baselines/cora/beta1_seed0_h1.json", a)
    _write(tmp_path, "diffusion/cora/beta1_seed0_h2.json", b)

    monkeypatch.setattr(sys, "argv", ["prog", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path / "summary")])
    with pytest.raises(S.PartitionConsistencyError):
        S.main()
    # No summary tables should be produced when consistency fails.
    assert not (tmp_path / "summary" / "main_table.md").exists()


def test_main_succeeds_and_writes_tables_on_consistent_data(tmp_path, monkeypatch):
    a = _doc("baselines", "cora", 10, 1, 1, 0, {"zero": ["final"]}, phash="A", ehash="E")
    b = _doc("propagation", "cora", 10, 1, 1, 0, {"diffusion": ["50"]}, phash="A", ehash="E")
    _write(tmp_path, "baselines/cora/beta1_seed0_h1.json", a)
    _write(tmp_path, "diffusion/cora/beta1_seed0_h2.json", b)

    monkeypatch.setattr(sys, "argv", ["prog", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path / "summary")])
    S.main()
    assert (tmp_path / "summary" / "main_table.md").exists()
    assert (tmp_path / "summary" / "reconstruction_long.csv").exists()


# ---------------------------------------------------------------------------
# K/hop grouping: different client counts must not be silently averaged
# ---------------------------------------------------------------------------


def test_seed_summary_does_not_mix_different_num_clients():
    d_k10 = _doc("propagation", "cora", 10, 1, 1, 0, {"diffusion": ["50"]}, phash="A", ehash="E")
    d_k5 = _doc("propagation", "cora", 5, 1, 1, 0, {"diffusion": ["50"]}, phash="B", ehash="F")
    rows = S.build_long_rows([d_k10, d_k5])
    summary = S.seed_summary(rows)
    k_values = {(r["num_clients"]) for r in summary if r["method"] == "diffusion"}
    assert k_values == {10, 5}
    # each K gets its own row with n_seeds == 1, not merged into one row with n_seeds == 2
    for r in summary:
        if r["method"] == "diffusion":
            assert r["n_seeds"] == 1


def test_filter_to_dominant_k_hop_reports_excluded():
    summary = (
        [{"num_clients": 10, "hop": 1} for _ in range(3)]
        + [{"num_clients": 5, "hop": 1}]
    )
    kept, excluded = S._filter_to_dominant_k_hop(summary)
    assert len(kept) == 3
    assert all(r["num_clients"] == 10 for r in kept)
    assert excluded == [(5, 1)]


def test_filter_to_dominant_k_hop_noop_when_uniform():
    summary = [{"num_clients": 10, "hop": 1} for _ in range(4)]
    kept, excluded = S._filter_to_dominant_k_hop(summary)
    assert kept == summary
    assert excluded == []
