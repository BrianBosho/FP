"""Regression tests for the reconstruction runner (code-review findings 1-4).

Covers, without touching any real dataset or the network:

1. ``resolve_effective_mode`` — the diffusion->chebyshev_diffusion large-graph
   substitution is a pure, testable function, and the runner must record the
   *effective* operator rather than the requested one.
2. Baselines (Zero/ClientMean/KnownNeighborMean/Full) are written to a
   document separate from any propagation method's trajectory, so summarising
   a sweep over N propagation methods never counts a baseline observation N
   times.
3. Result identity is keyed by a hash of the hyperparameters that affect the
   numbers (not just dataset/beta/seed), so a changed alpha/T/K produces a
   different filename instead of being silently treated as "already done".
4. Writes are atomic (no partially-written file can be mistaken for done) and
   per-condition failures are tracked so a sweep with any failure exits
   nonzero instead of silently reporting success.

Uses a small synthetic graph (monkeypatched in place of ``load_dataset``) so
these run as fast unit tests, not dataset-touching experiments.
"""

from __future__ import annotations

import json

import torch
import pytest
from torch_geometric.data import Data

from src.fedgnn.data.propagation import resolve_effective_mode
from src.fedgnn.experiments import run_reconstruction_eval as RE
from src.fedgnn.experiments.ledger import RunLedger


# ---------------------------------------------------------------------------
# resolve_effective_mode (pure)
# ---------------------------------------------------------------------------


def test_effective_mode_small_graph_stays_diffusion():
    assert resolve_effective_mode("diffusion", n_nodes=1000, num_edges=2000, config={}) == "diffusion"


def test_effective_mode_many_nodes_switches_to_chebyshev():
    assert resolve_effective_mode("diffusion", n_nodes=60000, num_edges=100000, config={}) == "chebyshev_diffusion"


def test_effective_mode_dense_small_graph_switches_to_chebyshev():
    # avg_degree = 25000/1000 = 25 > 20
    assert resolve_effective_mode("diffusion", n_nodes=1000, num_edges=25000, config={}) == "chebyshev_diffusion"


def test_effective_mode_non_diffusion_never_substituted():
    assert resolve_effective_mode("adjacency", n_nodes=60000, num_edges=100000, config={}) == "adjacency"


def test_effective_mode_substitution_can_be_disabled():
    cfg = {"force_chebyshev_for_large_graphs": False}
    assert resolve_effective_mode("diffusion", n_nodes=60000, num_edges=100000, config=cfg) == "diffusion"


def test_explicit_diffusion_backend_is_dataset_level_not_threshold_level():
    cfg = {"diffusion_backend": "chebyshev", "force_chebyshev_for_large_graphs": False}
    assert resolve_effective_mode("diffusion", n_nodes=1000, num_edges=2000, config=cfg) == "chebyshev_diffusion"
    cfg["diffusion_backend"] = "taylor"
    assert resolve_effective_mode("diffusion", n_nodes=60000, num_edges=100000, config=cfg) == "diffusion"


# ---------------------------------------------------------------------------
# Synthetic dataset fixture (no real datasets touched)
# ---------------------------------------------------------------------------


def _make_synthetic_graph(n=40, d=6, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    # Ring + a few chords, so every node has neighbours and clients formed
    # from a Dirichlet label partition have remote placeholders.
    edges = [(i, (i + 1) % n) for i in range(n)]
    extra = torch.randint(0, n, (n // 2, 2), generator=g)
    edges += [(int(a), int(b)) for a, b in extra.tolist() if a != b]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    x = torch.randn(n, d, generator=g)
    y = torch.tensor([i % n_classes for i in range(n)], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


@pytest.fixture
def synth_cfg(tmp_path):
    return {
        "num_clients": 4,
        "hop": 1,
        "num_iterations": 5,      # -> checkpoints [0, 1, 5]
        "alpha": 0.5,
        "feature_prop_tolerance": 1e-4,
        "feature_prop_device": "cpu",
        "diffusion_t": 0.1,
    }


@pytest.fixture
def patched_loader(monkeypatch):
    """Monkeypatch load_dataset with a small synthetic graph; return it."""
    data = _make_synthetic_graph()

    def _fake_load_dataset(name, device, config=None):
        return data, None

    monkeypatch.setattr(RE, "load_dataset", _fake_load_dataset)
    return data


# ---------------------------------------------------------------------------
# Finding 2: baseline / propagation document split (no double-counting)
# ---------------------------------------------------------------------------


def test_baseline_document_has_no_propagation_method(patched_loader, synth_cfg, tmp_path):
    result = RE.run_baselines_condition(
        synth_cfg, "synthdata", 10000, 0, tmp_path / "partitions", torch.device("cpu"))
    assert result["run"]["role"] == "baselines"
    ss = result["clients"]["sufficient_statistics"]
    assert set(ss.keys()) == set(RE.BASELINES)
    # Full must be a near-perfect reconstruction of itself.
    full = result["aggregate"]["full"]["final"]
    assert full["feature_recovery"] == pytest.approx(100.0, abs=1e-4)
    assert full["agg_recovery"] == pytest.approx(100.0, abs=1e-4)
    zero = result["aggregate"]["zero"]["final"]
    assert zero["feature_recovery"] == pytest.approx(0.0, abs=1e-4)


def test_propagation_document_has_no_baseline_keys(patched_loader, synth_cfg, tmp_path):
    result = RE.run_propagation_condition(
        synth_cfg, "synthdata", "adjacency", 10000, 0, tmp_path / "partitions", torch.device("cpu"))
    assert result["run"]["role"] == "propagation"
    ss = result["clients"]["sufficient_statistics"]
    assert set(ss.keys()) == {"adjacency"}
    for baseline in RE.BASELINES:
        assert baseline not in ss, (
            f"baseline '{baseline}' leaked into a propagation-method document; "
            f"this is exactly the double-counting bug the file split fixes"
        )
    # checkpoints requested (T=5) collapse against the fixed grid to [0,1,5].
    assert set(result["aggregate"]["adjacency"].keys()) == {"0", "1", "5"}


def test_propagation_document_records_effective_method(patched_loader, synth_cfg, tmp_path):
    result = RE.run_propagation_condition(
        synth_cfg, "synthdata", "diffusion", 10000, 0, tmp_path / "partitions", torch.device("cpu"))
    # Small synthetic graph -> no chebyshev substitution should occur.
    assert result["run"]["effective_methods"] == ["diffusion"]
    for c in result["clients"]["counts"]:
        assert c["effective_method"] == "diffusion"


def test_end_to_end_summary_does_not_double_count_baselines(patched_loader, synth_cfg, tmp_path):
    """Two propagation methods over the same partition must not double the
    baseline's apparent seed count once fed through the real summariser."""
    from src.fedgnn.analysis import summarize_reconstruction as S

    results_root = tmp_path / "results"
    part_root = results_root / "partitions"
    baseline = RE.run_baselines_condition(synth_cfg, "synthdata", 10000, 0, part_root, torch.device("cpu"))
    prop_a = RE.run_propagation_condition(synth_cfg, "synthdata", "adjacency", 10000, 0, part_root, torch.device("cpu"))
    prop_b = RE.run_propagation_condition(synth_cfg, "synthdata", "diffusion", 10000, 0, part_root, torch.device("cpu"))

    RE._atomic_write_json(results_root / "baselines" / "synthdata" / "beta10000_seed0_h1.json", baseline)
    RE._atomic_write_json(results_root / "adjacency" / "synthdata" / "beta10000_seed0_h2.json", prop_a)
    RE._atomic_write_json(results_root / "diffusion" / "synthdata" / "beta10000_seed0_h3.json", prop_b)

    results, n_legacy = S._load_results(results_root)
    assert n_legacy == 0
    assert len(results) == 3

    problems = S._check_partition_consistency(results)
    assert problems == [], f"unexpected hash mismatch: {problems}"

    long_rows = S.build_long_rows(results)
    summary = S.seed_summary(long_rows)
    zero_final = [r for r in summary if r["method"] == "zero" and r["checkpoint"] == "final"]
    assert len(zero_final) == 1
    assert zero_final[0]["n_seeds"] == 1, (
        "the 'zero' baseline appeared once in the baseline document but was "
        "counted more than once after summarising two propagation methods"
    )
    methods_present = {r["method"] for r in summary}
    assert {"adjacency", "diffusion", "zero", "client_mean", "known_neighbor_mean", "full"} <= methods_present


# ---------------------------------------------------------------------------
# Finding 1 (record, don't relabel) is exercised indirectly above; add a
# focused check that a *requested* diffusion run on a graph large enough to
# trigger substitution is labelled with the effective operator.
# ---------------------------------------------------------------------------


def _make_complete_synthetic_graph(n=30, d=4, n_classes=3, seed=1):
    """A complete graph K_n: avg_degree = n-1, deterministically > 20 for n=30.

    One-hop expansion from any nonempty owned set pulls in every node, so
    every client's induced subgraph is itself complete with avg_degree=29 --
    this trips the diffusion->chebyshev_diffusion large-graph substitution
    (avg_degree > 20) deterministically, without needing a 50k-node graph.
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.arange(n)
    src = idx.repeat_interleave(n)
    dst = idx.repeat(n)
    keep = src != dst
    edge_index = torch.stack([src[keep], dst[keep]], dim=0)
    x = torch.randn(n, d, generator=g)
    y = torch.tensor([i % n_classes for i in range(n)], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def test_effective_method_recorded_when_substitution_triggers(monkeypatch, tmp_path):
    data = _make_complete_synthetic_graph()
    monkeypatch.setattr(RE, "load_dataset", lambda name, device, config=None: (data, None))
    cfg = {
        "num_clients": 2, "hop": 1, "num_iterations": 3, "alpha": 0.5,
        "feature_prop_tolerance": 1e-4, "feature_prop_device": "cpu", "diffusion_t": 0.1,
    }
    result = RE.run_propagation_condition(cfg, "synthdata", "diffusion", 10000, 0,
                                          tmp_path / "partitions", torch.device("cpu"))
    # The requested method is "diffusion", but on this dense graph every
    # client's *effective* operator is the substituted "chebyshev_diffusion".
    # Finding 1: the old code recorded only the requested name, mislabeling
    # results run under the substitution.
    assert result["run"]["requested_method"] == "diffusion"
    assert result["run"]["effective_methods"] == ["chebyshev_diffusion"]
    for c in result["clients"]["counts"]:
        assert c["effective_method"] == "chebyshev_diffusion"


# ---------------------------------------------------------------------------
# Finding 3: hyperparameter-hash identity
# ---------------------------------------------------------------------------


def test_cfg_hash_changes_with_relevant_hparams(synth_cfg):
    h1 = RE._short_hash(RE.propagation_hparams(synth_cfg, "adjacency", 5))
    same_cfg = dict(synth_cfg)
    h_same = RE._short_hash(RE.propagation_hparams(same_cfg, "adjacency", 5))
    assert h1 == h_same, "identical hyperparameters must hash identically (idempotent resume)"

    changed_cfg = dict(synth_cfg); changed_cfg["alpha"] = 0.9
    h2 = RE._short_hash(RE.propagation_hparams(changed_cfg, "adjacency", 5))
    assert h1 != h2, "a changed alpha must not resolve to the same result filename"

    changed_T = RE._short_hash(RE.propagation_hparams(synth_cfg, "adjacency", 50))
    assert changed_T != h1, "a changed iteration budget must not resolve to the same result filename"

    changed_method = RE._short_hash(RE.propagation_hparams(synth_cfg, "diffusion", 5))
    assert changed_method != h1


def test_baseline_hash_ignores_propagation_only_hparams(synth_cfg):
    # Baselines don't depend on alpha/diffusion_t/etc; changing them must not
    # invalidate an already-computed baseline document.
    h1 = RE._short_hash(RE.baseline_hparams(synth_cfg))
    changed_cfg = dict(synth_cfg); changed_cfg["alpha"] = 0.9; changed_cfg["diffusion_t"] = 99.0
    h2 = RE._short_hash(RE.baseline_hparams(changed_cfg))
    assert h1 == h2

    changed_K = dict(synth_cfg); changed_K["num_clients"] = 5
    h3 = RE._short_hash(RE.baseline_hparams(changed_K))
    assert h3 != h1


# ---------------------------------------------------------------------------
# Finding 3/4: atomic writes, resume-skip, and failure tracking via _run_and_save
# ---------------------------------------------------------------------------


def test_atomic_write_leaves_no_tmp_file(tmp_path):
    out_path = tmp_path / "sub" / "result.json"
    RE._atomic_write_json(out_path, {"a": 1, "b": [1, 2, 3]})
    assert out_path.exists()
    assert not out_path.with_suffix(".json.tmp").exists()
    assert json.loads(out_path.read_text()) == {"a": 1, "b": [1, 2, 3]}


def test_run_and_save_skips_when_file_exists(tmp_path):
    ledger = RunLedger(tmp_path / "ledger")
    out_path = tmp_path / "r.json"
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"ok": True}

    ok1 = RE._run_and_save(ledger, "k1", out_path, force=False, compute_fn=compute)
    ok2 = RE._run_and_save(ledger, "k1", out_path, force=False, compute_fn=compute)
    assert ok1 is True and ok2 is True
    assert calls["n"] == 1, "resume must not recompute a condition whose result already exists"


def test_run_and_save_tracks_failure_without_writing_partial_file(tmp_path):
    ledger = RunLedger(tmp_path / "ledger")
    out_path = tmp_path / "r.json"

    def failing_compute():
        raise RuntimeError("boom")

    ok = RE._run_and_save(ledger, "k2", out_path, force=False, compute_fn=failing_compute)
    assert ok is False
    assert not out_path.exists(), "a failed condition must not leave a result file behind"
    summary = ledger.summary()
    assert summary.get("failed", 0) == 1


def test_run_and_save_force_recomputes(tmp_path):
    ledger = RunLedger(tmp_path / "ledger")
    out_path = tmp_path / "r.json"
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"n": calls["n"]}

    RE._run_and_save(ledger, "k3", out_path, force=False, compute_fn=compute)
    RE._run_and_save(ledger, "k3", out_path, force=True, compute_fn=compute)
    assert calls["n"] == 2
    assert json.loads(out_path.read_text()) == {"n": 2}
