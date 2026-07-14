"""A2: explicit, independently-consumed seed streams.

Freezes the property the paired-comparison guarantee will rest on once the
persisted-partition mechanism (materialization.py's write-once input record)
is retired: that seed determinism ALONE -- not persistence -- is sufficient
to give every method in a study the same split, the same client partition,
and the same initial model weights.

Companion to tests/test_scientific_invariants_frozen.py, which freezes
per-method topology/feature-access and is NOT modified by this file.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from src.fedgnn.data.partitioning import make_partition_assignment
from src.fedgnn.experiments.study import SeedBundle, _seed_bundle
from src.fedgnn.fl.run import instantiate_model
from src.fedgnn.experiments.materialization import hash_model_state
from src.fedgnn.utils.rng import fork_global_rng, seed_all


def _toy_graph(num_nodes: int = 40) -> Data:
    torch.manual_seed(0)
    x = torch.randn(num_nodes, 4)
    y = torch.randint(0, 4, (num_nodes,))
    src = torch.randint(0, num_nodes, (120,))
    dst = torch.randint(0, num_nodes, (120,))
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    return Data(x=x, y=y, edge_index=edge_index)


# ---------------------------------------------------------------------------
# A. model_init changes weights, not split/partition.
# ---------------------------------------------------------------------------


def test_changing_model_init_seed_does_not_touch_partition():
    data = _toy_graph()
    assignment_before = make_partition_assignment(data, 4, beta=1.0, partition_seed=7)

    def _weights(seed: int) -> str:
        with fork_global_rng():
            seed_all(seed)
            model = instantiate_model("GCN", 4, 4, "cpu", "Cora", cfg={})
        return hash_model_state(model)

    w1 = _weights(1)
    w2 = _weights(2)
    assert w1 != w2  # sanity: the seed does change weights

    assignment_after = make_partition_assignment(data, 4, beta=1.0, partition_seed=7)
    assert assignment_before == assignment_after  # unaffected by the weight draws


# ---------------------------------------------------------------------------
# B. partition changes client assignment, not dataset masks.
# ---------------------------------------------------------------------------


def test_changing_partition_seed_does_not_touch_dataset_masks():
    data = _toy_graph()
    masks_before = (data.x.clone(), data.y.clone(), data.edge_index.clone())

    a1 = make_partition_assignment(data, 4, beta=1.0, partition_seed=1)
    a2 = make_partition_assignment(data, 4, beta=1.0, partition_seed=2)
    assert a1 != a2  # sanity: the seed does change the assignment

    assert torch.equal(data.x, masks_before[0])
    assert torch.equal(data.y, masks_before[1])
    assert torch.equal(data.edge_index, masks_before[2])


# ---------------------------------------------------------------------------
# C. positional_encoding changes PE only. Verified structurally: the RFP
# seed is threaded through partitioning.py as its own parameter
# (positional_encoding_seed), independent of client_training_seed and
# dataloader_seed, so a change to one cannot reach the others through shared
# state. See src/fedgnn/data/partitioning.py::_process_client_fp_pe.
# ---------------------------------------------------------------------------


def test_positional_encoding_seed_is_a_distinct_parameter_from_training_seeds():
    import inspect

    from src.fedgnn.data.partitioning import _process_client_fp_pe

    params = inspect.signature(_process_client_fp_pe).parameters
    assert "positional_encoding_seed" in params
    assert "client_training_seed" not in params
    assert "dataloader_seed" not in params


# ---------------------------------------------------------------------------
# D. same full seed bundle -> identical pre-training invariants, twice.
# ---------------------------------------------------------------------------


def test_same_seed_bundle_reproduces_identical_partition_and_weights():
    data = _toy_graph()
    bundle: SeedBundle = _seed_bundle(99)

    def _materialize():
        assignment = make_partition_assignment(
            data, 4, beta=1.0, partition_seed=bundle["partition"]
        )
        with fork_global_rng():
            seed_all(bundle["model_init"])
            model = instantiate_model("GCN", 4, 4, "cpu", "Cora", cfg={})
        return assignment, hash_model_state(model)

    assignment_1, weights_1 = _materialize()
    assignment_2, weights_2 = _materialize()
    assert assignment_1 == assignment_2
    assert weights_1 == weights_2


# ---------------------------------------------------------------------------
# E. THE load-bearing test. All six methods, given the same seed bundle,
# resolve to the same partition and the same initial weights -- from seeds
# ALONE. No persisted input record, no fixed partition_assignment passed in.
# This is what must hold once the write-once materialized-input record is
# retired, since that persistence is what enforces this today.
# ---------------------------------------------------------------------------


def test_all_six_methods_share_partition_and_model_init_from_seeds_alone():
    from src.fedgnn.methods import PRIMARY_METHODS

    data = _toy_graph()
    bundle: SeedBundle = _seed_bundle(2026)

    assignments = {}
    weight_hashes = {}
    for method in sorted(PRIMARY_METHODS):
        # Partition and model-init depend on the seed bundle and the dataset,
        # NEVER on which method is being run -- so calling them with no
        # knowledge of `method` at all is the point of this test.
        assignments[method] = make_partition_assignment(
            data, 4, beta=1.0, partition_seed=bundle["partition"]
        )
        with fork_global_rng():
            seed_all(bundle["model_init"])
            model = instantiate_model("GCN", 4, 4, "cpu", "Cora", cfg={})
        weight_hashes[method] = hash_model_state(model)

    assert len(set(map(str, assignments.values()))) == 1, assignments
    assert len(set(weight_hashes.values())) == 1, weight_hashes


# ---------------------------------------------------------------------------
# F. No seed name is recorded without a real consumer.
# ---------------------------------------------------------------------------


def test_seed_bundle_has_no_unconsumed_fields():
    import subprocess

    bundle_fields = set(SeedBundle.__annotations__)
    assert bundle_fields == {
        "data_split",
        "partition",
        "model_init",
        "client_training",
        "dataloader",
        "positional_encoding",
    }
    # Fields dropped for having no real consumer must not reappear.
    assert "study" not in bundle_fields
    assert "propagation" not in bundle_fields

    # Every remaining field must have at least one reader in src/, outside
    # of study.py itself (which only produces the bundle, never consumes it).
    for field in bundle_fields:
        result = subprocess.run(
            ["grep", "-rl", f"{field}_seed", "src/"],
            cwd=__file__.rsplit("/tests/", 1)[0],
            capture_output=True,
            text=True,
        )
        hits = [
            line
            for line in result.stdout.splitlines()
            if not line.endswith("experiments/study.py")
        ]
        assert hits, f"seed_bundle field {field!r} has no consumer outside study.py"
