"""Reconstruction evaluation runner (schema v2).

Implements the intrinsic reconstruction study of
``docs/reports/RECONSTRUCTION_EXPERIMENT_PLAN.md``.  Every condition draws (or
loads) the shared partition for ``(dataset, K, beta_part, seed)``, builds each
client's canonical accessible graph and GCN evaluation operator, and evaluates
inside one evaluator, accumulating additive sufficient statistics only.

Two kinds of result document are written, deliberately kept separate:

* **Baseline** documents (Zero, ClientMean, KnownNeighborMean, Full) depend
  only on ``(dataset, K, hop, beta_part, seed)`` — they do not depend on a
  propagation method or its hyperparameters. One is written per partition and
  reused by every propagation method in the sweep.
* **Propagation** documents hold exactly one method's trajectory
  (checkpoints 0,1,5,10,25,...,T) for one ``(dataset, method, beta_part,
  seed)``.

Splitting these two prevents the same baseline observation from being written
into every propagation-method file and then double-counted as an extra "seed"
by the summariser when a sweep runs more than one method (e.g. Diffusion and
Adjacency) over the same partitions.

Both document kinds embed a short hash of the hyperparameters that affect
their numbers into the filename, so a changed ``K``/``hop``/``T``/``alpha``/
``diffusion_t``/... produces a new filename rather than silently being treated
as "already done" by ``--resume``, and so an interrupted write (via
tmp-file + atomic rename) can never be mistaken for a completed one.

No numerical reported metric is stored pre-averaged: everything is
re-derivable from the per-client sufficient statistics by
``summarize_reconstruction.py``.

Usage::

    python -m src.fedgnn.experiments.run_reconstruction_eval \\
        --config experiments/configs/reconstruction/pilot.yaml \\
        [--dataset Cora] [--method diffusion] [--beta 1] [--seed 0] [--resume]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

from src.fedgnn.analysis import reconstruction as R
from src.fedgnn.data.loaders import load_dataset
from src.fedgnn.data.partitioning import label_dirichlet_partition
from src.fedgnn.data.propagation import propagate_features, resolve_effective_mode
from src.fedgnn.experiments import reconstruction_graph as G
from src.fedgnn.experiments.ledger import (
    RunLedger, RunPacket, STATUS_RUNNING, STATUS_SUCCESS, STATUS_FAILED,
)
from src.fedgnn.utils.project_paths import find_repo_root
from src.fedgnn.utils.provenance import build_provenance
from src.fedgnn.utils.run import resolve_torch_device

SCHEMA_VERSION = 2
CHECKPOINTS = [0, 1, 5, 10, 25, 50]
BASELINES = ["zero", "client_mean", "known_neighbor_mean", "full"]
# Datasets whose binary bag-of-words features get support-AP diagnostics.
_BOW_DATASETS = {"cora", "citeseer"}
# Datasets that get on/off support-error decomposition (sparse features).
_SPARSE_SUPPORT_DATASETS = {"cora", "citeseer", "pubmed"}

# Hyperparameters that affect a *baseline* document's numbers.
_BASELINE_HPARAM_KEYS = ["num_clients", "hop"]
# Hyperparameters that additionally affect a *propagation* document's numbers.
_PROPAGATION_HPARAM_KEYS = [
    "num_clients", "hop", "alpha", "feature_prop_tolerance",
    "diffusion_t", "appnp_alpha", "chebyshev_k", "chebyshev_t",
    "diffusion_backend", "force_chebyshev_for_large_graphs",
]


# ---------------------------------------------------------------------------
# Config loading & identity hashing
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _short_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def baseline_hparams(cfg: dict) -> dict:
    return {k: cfg.get(k, {"num_clients": 10, "hop": 1}.get(k)) for k in _BASELINE_HPARAM_KEYS}


def propagation_hparams(cfg: dict, method: str, T: int) -> dict:
    d = {k: cfg.get(k) for k in _PROPAGATION_HPARAM_KEYS}
    d["num_iterations"] = T
    d["method"] = method
    return d


def _atomic_write_json(path: Path, obj: dict) -> None:
    """Write JSON via a temp file + atomic rename.

    Guarantees a reader (including a future ``--resume`` check) never observes
    a partially written file: either the old file (absent on first write) or
    the complete new one, never a truncated one from an interrupted run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Per-client statistics
# ---------------------------------------------------------------------------


def _aggregate_blocks(cg: G.ClientGraph, P: torch.Tensor, boundary: torch.Tensor):
    """Precompute the true remote message M_k and owned message L_k on B_k.

    Uses full sparse ``P @ X`` with rows masked to the relevant block; no dense
    adjacency or dense operator block is ever materialised (plan §3.2).
    """
    x_owned_only = cg.x_true.clone()
    x_owned_only[cg.remote_mask] = 0.0
    x_remote_only = cg.x_true.clone()
    x_remote_only[cg.owned_mask] = 0.0
    l_k = torch.sparse.mm(P, x_owned_only)[boundary]
    m_true = torch.sparse.mm(P, x_remote_only)[boundary]
    return m_true, l_k


def _client_stats(cg: G.ClientGraph, P: torch.Tensor, boundary: torch.Tensor,
                  m_true: torch.Tensor, l_k: torch.Tensor, x_hat: torch.Tensor,
                  dataset: str, n_uncovered: int) -> R.ClientCheckpointStats:
    """Compute one client's sufficient statistics for a single prediction."""
    rm = cg.remote_mask
    x_hat_u = x_hat[rm]
    x_u = cg.x_true[rm]

    s = R.ClientCheckpointStats()
    s.feature_sse, s.feature_target_energy = R.feature_stats(x_hat_u, x_u)
    s.cosine_sum, s.cosine_count, s.pred_zero_count, s.true_zero_count = R.cosine_stats(x_hat_u, x_u)

    ds = dataset.lower()
    if ds in _SPARSE_SUPPORT_DATASETS:
        (s.on_support_sse, s.off_support_sse,
         s.support_pos_count, s.support_zero_count) = R.support_decomposition(x_hat_u, x_u)
    if ds in _BOW_DATASETS:
        s.ap_sum, s.ap_count = R.node_macro_ap_stats(x_hat_u, x_u)

    # Cross-boundary aggregate.
    x_hat_remote = x_hat.clone()
    x_hat_remote[cg.owned_mask] = 0.0
    m_hat = torch.sparse.mm(P, x_hat_remote)[boundary]
    s.aggregate_sse, s.aggregate_target_energy = R.aggregate_stats(m_hat, m_true)

    s.owned_message_fro = R.frobenius(l_k)
    s.remote_message_fro = R.frobenius(m_true)

    s.n_owned = int(cg.owned_mask.sum().item())
    s.n_remote = int(cg.remote_mask.sum().item())
    s.n_boundary_owned = int(boundary.numel())
    s.n_edges = int(cg.edge_index.size(1) // 2)   # canonical undirected count
    s.n_uncovered_remote = int(n_uncovered)
    return s


def _micro_and_macro(stats_list: list[R.ClientCheckpointStats]) -> dict:
    micro = R.micro_metrics(stats_list)
    per_client_recovery, per_client_agg = [], []
    for s in stats_list:
        mm = R.micro_metrics([s])
        per_client_recovery.append(mm["feature_recovery"])
        per_client_agg.append(mm["agg_recovery"])
    micro["macro_feature_recovery"] = R.macro_summary(per_client_recovery)
    micro["macro_agg_recovery"] = R.macro_summary(per_client_agg)
    return micro


# ---------------------------------------------------------------------------
# Structural exposure & label heterogeneity (partition-level, method-free)
# ---------------------------------------------------------------------------


def _structural_and_label_stats(data, split, num_nodes: int) -> dict:
    """Cross-client edge rate and realized label heterogeneity (plan §6.5)."""
    ownership = torch.full((num_nodes,), -1, dtype=torch.long)
    for cid, idx in enumerate(split):
        ownership[torch.tensor(list(idx), dtype=torch.long)] = cid

    # Cross-client edge rate over canonical undirected edges (count once).
    from torch_geometric.utils import to_undirected, coalesce, remove_self_loops
    ei = to_undirected(data.edge_index.cpu(), num_nodes=num_nodes)
    ei = coalesce(ei, num_nodes=num_nodes)
    ei, _ = remove_self_loops(ei)
    # Keep each undirected edge once (i < j).
    keep = ei[0] < ei[1]
    e0, e1 = ei[0][keep], ei[1][keep]
    o0, o1 = ownership[e0], ownership[e1]
    valid = (o0 >= 0) & (o1 >= 0)
    cross = int(((o0 != o1) & valid).sum().item())
    total = int(valid.sum().item())
    cross_client_edge_rate = (cross / total) if total > 0 else None

    # Label heterogeneity: per-client label distribution vs global (JS div).
    labels = data.y.cpu().numpy()
    n_classes = int(labels.max()) + 1
    global_hist = np.bincount(labels, minlength=n_classes).astype(float)
    global_p = global_hist / global_hist.sum()
    client_sizes, entropies, js_divs = [], [], []
    for idx in split:
        idx = np.asarray(list(idx))
        client_sizes.append(int(idx.size))
        h = np.bincount(labels[idx], minlength=n_classes).astype(float)
        if h.sum() == 0:
            entropies.append(0.0); js_divs.append(0.0); continue
        p = h / h.sum()
        nz = p > 0
        entropies.append(float(-(p[nz] * np.log(p[nz])).sum()))
        m = 0.5 * (p + global_p)
        def _kl(a, b):
            mask = a > 0
            return float((a[mask] * np.log(a[mask] / b[mask])).sum())
        js_divs.append(0.5 * _kl(p, m) + 0.5 * _kl(global_p, m))

    return {
        "cross_client_edge_rate": cross_client_edge_rate,
        "n_cross_client_edges": cross,
        "n_undirected_edges": total,
        "client_sizes": client_sizes,
        "label_entropy_mean": float(np.mean(entropies)) if entropies else None,
        "label_js_divergence_mean": float(np.mean(js_divs)) if js_divs else None,
        "n_classes": n_classes,
    }


def _dataset_fingerprint(data, dataset: str) -> dict:
    """Feature statistics recorded in every manifest (plan §5)."""
    x = data.x.cpu()
    row_norms = torch.linalg.norm(x, dim=1)
    nonzero_frac = float((x != 0).float().mean().item())
    return {
        "dataset": dataset.lower(),
        "num_nodes": int(data.num_nodes),
        "num_edges_stored": int(data.edge_index.size(1)),
        "feature_dim": int(x.size(1)),
        "feature_min": float(x.min().item()),
        "feature_max": float(x.max().item()),
        "nonzero_fraction": nonzero_frac,
        "row_norm_mean": float(row_norms.mean().item()),
        "row_norm_std": float(row_norms.std().item()),
        "zero_baseline_energy": float(torch.sum(x * x).item()),
    }


# ---------------------------------------------------------------------------
# Shared dataset + partition context
# ---------------------------------------------------------------------------


def _prepare_dataset_and_partition(cfg: dict, dataset: str, beta_part, seed: int,
                                   partition_root: Path, device):
    K = int(cfg.get("num_clients", 10))
    hop = int(cfg.get("hop", 1))

    t0 = time.perf_counter()
    data, _ = load_dataset(dataset, str(device), config=cfg)
    num_nodes = int(data.num_nodes)
    labels = data.y.cpu().numpy()
    n_classes = int(labels.max()) + 1

    split = label_dirichlet_partition(labels, num_nodes, n_classes, K, beta_part, seed=seed)
    part_meta = G.persist_partition(partition_root, dataset, K, beta_part, seed, split)
    struct = _structural_and_label_stats(data, split, num_nodes)
    fingerprint = _dataset_fingerprint(data, dataset)
    full_x = data.x.cpu()
    t_setup = time.perf_counter() - t0

    return {
        "K": K, "hop": hop, "data": data, "num_nodes": num_nodes, "split": split,
        "part_meta": part_meta, "struct": struct, "fingerprint": fingerprint,
        "full_x": full_x, "t_setup": t_setup,
    }


def _base_run_block(ctx: dict, dataset: str, beta_part, seed: int) -> dict:
    return {
        "dataset": dataset.lower(),
        "beta_part": beta_part,
        "num_clients": ctx["K"],
        "hop": ctx["hop"],
        "seed": seed,
        "provenance": build_provenance(),
        "timings_sec": {"setup": ctx["t_setup"]},
    }


def _base_partition_block(ctx: dict, run_edge_hash: str, edge_hashes: list[str],
                          sum_boundary: int, sum_owned: int, sum_remote: int) -> dict:
    return {
        "partition_hash": ctx["part_meta"]["partition_hash"],
        "run_edge_hash": run_edge_hash,
        "per_client_edge_hashes": edge_hashes,
        "boundary_node_rate": (sum_boundary / sum_owned) if sum_owned else None,
        "remote_occurrences_per_owned_node": (sum_remote / sum_owned) if sum_owned else None,
        **ctx["struct"],
    }


# ---------------------------------------------------------------------------
# Baseline condition: Zero / ClientMean / KnownNeighborMean / Full
# ---------------------------------------------------------------------------


def run_baselines_condition(cfg: dict, dataset: str, beta_part, seed: int,
                            partition_root: Path, device) -> dict:
    ctx = _prepare_dataset_and_partition(cfg, dataset, beta_part, seed, partition_root, device)
    split, full_x, num_nodes = ctx["split"], ctx["full_x"], ctx["num_nodes"]

    accum: dict = {b: [] for b in BASELINES}
    per_client_counts, edge_hashes = [], []
    sum_boundary = sum_owned = sum_remote = 0
    t_graph_build = t_eval = 0.0

    for cid, owned_idx in enumerate(split):
        tg = time.perf_counter()
        owned = torch.tensor(list(owned_idx), dtype=torch.long)
        cg = G.build_client_graph(ctx["data"].edge_index, owned, full_x,
                                  num_nodes_full=num_nodes, hop=ctx["hop"], device=device)
        cg.client_id = cid
        P = G.gcn_normalized_operator(cg.edge_index, cg.n_local, device=device)
        boundary = cg.boundary_owned_local()
        m_true, l_k = _aggregate_blocks(cg, P, boundary)
        knn_hat, n_uncovered = G.known_neighbor_mean_imputation(cg)
        t_graph_build += time.perf_counter() - tg

        edge_hashes.append(G.canonical_edge_hash(cg.edge_index, cg.subset_global))
        sum_boundary += int(boundary.numel())
        sum_owned += int(cg.owned_mask.sum().item())
        sum_remote += int(cg.remote_mask.sum().item())
        per_client_counts.append({
            "client_id": cid,
            "n_owned": int(cg.owned_mask.sum().item()),
            "n_remote": int(cg.remote_mask.sum().item()),
            "n_boundary_owned": int(boundary.numel()),
            "n_edges": int(cg.edge_index.size(1) // 2),
            "n_uncovered_remote": int(n_uncovered),
        })

        te = time.perf_counter()
        baseline_hats = {
            "zero": G.zero_imputation(cg),
            "client_mean": G.client_mean_imputation(cg),
            "known_neighbor_mean": knn_hat,
            "full": cg.x_true.clone(),
        }
        for b, x_hat in baseline_hats.items():
            unc = n_uncovered if b == "known_neighbor_mean" else 0
            accum[b].append(_client_stats(cg, P, boundary, m_true, l_k, x_hat, dataset, unc))
        t_eval += time.perf_counter() - te

    run_edge_hash = G.run_edge_hash(edge_hashes)
    aggregate = {meth: {"final": _micro_and_macro(stats_list)} for meth, stats_list in accum.items()}

    run_block = _base_run_block(ctx, dataset, beta_part, seed)
    run_block.update({
        "role": "baselines",
        "baselines": BASELINES,
        "hparams": baseline_hparams(cfg),
        "timings_sec": {**run_block["timings_sec"], "graph_build": t_graph_build, "evaluation": t_eval},
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None,
        "device": str(device),
    })

    return {
        "schema_version": SCHEMA_VERSION,
        "run": run_block,
        "dataset": ctx["fingerprint"],
        "partition": _base_partition_block(ctx, run_edge_hash, edge_hashes,
                                           sum_boundary, sum_owned, sum_remote),
        "clients": {
            "counts": per_client_counts,
            "sufficient_statistics": {
                meth: {"final": [s.to_dict() for s in stats_list]}
                for meth, stats_list in accum.items()
            },
        },
        "aggregate": aggregate,
    }


# ---------------------------------------------------------------------------
# Propagation condition: exactly one method's trajectory
# ---------------------------------------------------------------------------


def run_propagation_condition(cfg: dict, dataset: str, method: str, beta_part,
                              seed: int, partition_root: Path, device) -> dict:
    ctx = _prepare_dataset_and_partition(cfg, dataset, beta_part, seed, partition_root, device)
    split, full_x, num_nodes = ctx["split"], ctx["full_x"], ctx["num_nodes"]

    T = int(cfg.get("num_iterations", 50))
    alpha = float(cfg.get("alpha", 0.5))
    checkpoints = [c for c in CHECKPOINTS if c <= T]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    accum: dict = {c: [] for c in checkpoints}
    per_client_counts, edge_hashes = [], []
    sum_boundary = sum_owned = sum_remote = 0
    t_graph_build = t_eval = t_prop = 0.0
    effective_methods_seen: set[str] = set()

    for cid, owned_idx in enumerate(split):
        tg = time.perf_counter()
        owned = torch.tensor(list(owned_idx), dtype=torch.long)
        cg = G.build_client_graph(ctx["data"].edge_index, owned, full_x,
                                  num_nodes_full=num_nodes, hop=ctx["hop"], device=device)
        cg.client_id = cid
        P = G.gcn_normalized_operator(cg.edge_index, cg.n_local, device=device)
        boundary = cg.boundary_owned_local()
        m_true, l_k = _aggregate_blocks(cg, P, boundary)
        t_graph_build += time.perf_counter() - tg

        edge_hashes.append(G.canonical_edge_hash(cg.edge_index, cg.subset_global))
        sum_boundary += int(boundary.numel())
        sum_owned += int(cg.owned_mask.sum().item())
        sum_remote += int(cg.remote_mask.sum().item())

        eff_mode = resolve_effective_mode(method, cg.n_local, int(cg.edge_index.size(1)), cfg)
        effective_methods_seen.add(eff_mode)
        per_client_counts.append({
            "client_id": cid,
            "n_owned": int(cg.owned_mask.sum().item()),
            "n_remote": int(cg.remote_mask.sum().item()),
            "n_boundary_owned": int(boundary.numel()),
            "n_edges": int(cg.edge_index.size(1) // 2),
            "n_uncovered_remote": 0,
            "effective_method": eff_mode,
        })

        te = time.perf_counter()
        x_init = G.zero_imputation(cg)
        if 0 in accum:
            accum[0].append(_client_stats(cg, P, boundary, m_true, l_k, x_init, dataset, 0))
        t_eval += time.perf_counter() - te

        def _cb(it, out, _cg=cg, _P=P, _b=boundary, _mt=m_true, _lk=l_k):
            nonlocal t_eval
            te2 = time.perf_counter()
            accum[it].append(_client_stats(_cg, _P, _b, _mt, _lk, out.detach(), dataset, 0))
            t_eval += time.perf_counter() - te2

        if device.type == "cuda":
            torch.cuda.synchronize()
        tp = time.perf_counter()
        propagate_features(
            x_init, cg.edge_index, cg.owned_mask, device,
            num_iterations=T, mode=method, alpha=alpha,
            tol=float(cfg.get("feature_prop_tolerance", 1e-4)), config=cfg,
            checkpoint_iters={c for c in checkpoints if c > 0},
            checkpoint_callback=_cb, early_stop=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_prop += time.perf_counter() - tp

    run_edge_hash = G.run_edge_hash(edge_hashes)
    aggregate = {str(cp): _micro_and_macro(stats_list) for cp, stats_list in accum.items()}

    run_block = _base_run_block(ctx, dataset, beta_part, seed)
    run_block.update({
        "role": "propagation",
        "requested_method": method,
        "effective_methods": sorted(effective_methods_seen),
        "num_iterations": T,
        "alpha": alpha,
        "checkpoints": checkpoints,
        "hparams": propagation_hparams(cfg, method, T),
        "timings_sec": {**run_block["timings_sec"], "graph_build": t_graph_build,
                        "propagation": t_prop, "evaluation": t_eval},
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None,
        "device": str(device),
    })

    return {
        "schema_version": SCHEMA_VERSION,
        "run": run_block,
        "dataset": ctx["fingerprint"],
        "partition": _base_partition_block(ctx, run_edge_hash, edge_hashes,
                                           sum_boundary, sum_owned, sum_remote),
        "clients": {
            "counts": per_client_counts,
            "sufficient_statistics": {
                method: {str(cp): [s.to_dict() for s in stats_list]
                         for cp, stats_list in accum.items()}
            },
        },
        "aggregate": {method: aggregate},
    }


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------


def baseline_result_path(results_root: Path, dataset: str, beta_part, seed: int, hp_hash: str) -> Path:
    return results_root / "baselines" / dataset.lower() / f"beta{beta_part}_seed{seed}_{hp_hash}.json"


def propagation_result_path(results_root: Path, dataset: str, method: str,
                            beta_part, seed: int, hp_hash: str) -> Path:
    return results_root / method / dataset.lower() / f"beta{beta_part}_seed{seed}_{hp_hash}.json"


# ---------------------------------------------------------------------------
# Grid & CLI
# ---------------------------------------------------------------------------


def norm_beta(b):
    """Normalise integral betas to int so filenames/keys are consistent whether
    the value came from YAML (``1``) or the CLI (``1.0``)."""
    bf = float(b)
    return int(bf) if bf.is_integer() else bf


def build_grid(cfg: dict, args) -> list[tuple]:
    datasets = [args.dataset] if args.dataset else cfg.get("datasets", [])
    methods = [args.method] if args.method else cfg.get("methods", ["diffusion"])
    betas = [args.beta] if args.beta is not None else cfg.get("beta_part", [10000, 1])
    betas = [norm_beta(b) for b in betas]
    seeds = [args.seed] if args.seed is not None else cfg.get("seeds", [0])
    return list(product(datasets, methods, betas, seeds))


def _run_and_save(ledger: RunLedger, condition_key: str, out_path: Path,
                  force: bool, compute_fn) -> bool:
    """Run one condition through the standard resume/atomic-write/ledger path.

    Returns True on success or clean skip, False on failure. Never raises.
    """
    if out_path.exists() and not force:
        print(f"  skipped (exists) → {out_path}")
        return True

    packet = RunPacket(condition_key=condition_key, status=STATUS_RUNNING)
    ledger.append(packet)
    t0 = time.perf_counter()
    try:
        result = compute_fn()
        _atomic_write_json(out_path, result)
        ledger.update_status(packet.run_id, STATUS_SUCCESS, result_path=str(out_path))
        print(f"  done in {time.perf_counter()-t0:.1f}s → {out_path}")
        return True
    except Exception as e:
        traceback.print_exc()
        ledger.update_status(packet.run_id, STATUS_FAILED, failure_kind=str(e)[:200])
        print(f"  FAILED: {e}")
        return False


def main():
    from src.fedgnn.experiments.legacy_guard import check_legacy_run_allowed
    check_legacy_run_allowed()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Skip conditions whose result file already exists "
                             "(this is also the default; the flag is accepted "
                             "for readability in scripts).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    repo = find_repo_root()
    results_root = repo / cfg.get("results_dir", "experiments/results/reconstruction_v2")
    partition_root = repo / cfg.get("partition_dir",
                                    "experiments/results/reconstruction_v2/partitions")
    results_root.mkdir(parents=True, exist_ok=True)
    partition_root.mkdir(parents=True, exist_ok=True)

    device = resolve_torch_device(cfg.get("feature_prop_device", "cpu"))
    ledger = RunLedger(str(results_root / "ledger"))

    grid = build_grid(cfg, args)
    baseline_keys = sorted({(ds, beta, seed) for ds, _method, beta, seed in grid})
    n_total = len(baseline_keys) + len(grid)
    n_fail = 0
    print(f"Reconstruction eval — {len(baseline_keys)} baseline condition(s) + "
          f"{len(grid)} propagation condition(s)  (device={device})")

    for i, (ds, beta, seed) in enumerate(baseline_keys, 1):
        hp_hash = _short_hash(baseline_hparams(cfg))
        out_path = baseline_result_path(results_root, ds, beta, seed, hp_hash)
        ckey = f"{ds.lower()}_baselines_b{beta}_s{seed}_{hp_hash}"
        print(f"[baseline {i}/{len(baseline_keys)}] {ds} / beta={beta} / seed={seed}")
        ok = _run_and_save(
            ledger, ckey, out_path, args.force,
            lambda ds=ds, beta=beta, seed=seed: run_baselines_condition(
                cfg, ds, beta, seed, partition_root, device),
        )
        if not ok:
            n_fail += 1

    for i, (ds, method, beta, seed) in enumerate(grid, 1):
        T = int(cfg.get("num_iterations", 50))
        hp_hash = _short_hash(propagation_hparams(cfg, method, T))
        out_path = propagation_result_path(results_root, ds, method, beta, seed, hp_hash)
        ckey = f"{ds.lower()}_{method}_b{beta}_s{seed}_{hp_hash}"
        print(f"[propagation {i}/{len(grid)}] {ds} / {method} / beta={beta} / seed={seed}")
        ok = _run_and_save(
            ledger, ckey, out_path, args.force,
            lambda ds=ds, method=method, beta=beta, seed=seed: run_propagation_condition(
                cfg, ds, method, beta, seed, partition_root, device),
        )
        if not ok:
            n_fail += 1

    n_ok = n_total - n_fail
    print(f"\nFinished: {n_ok}/{n_total} conditions succeeded, {n_fail} failed.")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
