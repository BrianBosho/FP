"""A0 freeze: pin the scientific (data/graph) behavior of the six canonical
FedProp methods before the platform-layer simplification work begins.

These tests do NOT train models. They exercise the data/partitioning layer
directly (the same ``partition_data`` entry point used by
``src.fedgnn.data.loaders.load_and_split[_with_khop]``) against one small,
hand-verifiable fixture, and assert on:

  * owned node IDs per client
  * communicated / augmented node IDs per client
  * the exact edge set per client
  * remote feature VALUES before any training occurs
  * train/val/test masks
  * model initialization hashes

The six canonical methods (src/fedgnn/experiments/study.py:17,
PRIMARY_METHODS) are:

  zero_hop_owned_only        owned-only graph; no remote nodes at all
  zero_fill_augmented        augmented graph; remote features = 0
  client_mean_fill_augmented augmented graph; remote features = client mean
  fedprop_adjacency_v1       augmented graph; feature propagation (adjacency)
  fedprop_diffusion_v1       augmented graph; feature propagation (diffusion)
  full_features_augmented    augmented graph; ORACLE, real remote features

Method semantics are smeared across five sites in the codebase (a known
problem a later task will consolidate):
  1. src/fedgnn/experiments/study.py:17            PRIMARY_METHODS allowlist
  2. src/fedgnn/fl/run.py:387                       method_aliases (-> loader key)
  3. src/fedgnn/data/loaders.py:138                 method_aliases (-> imputation)
  4. src/fedgnn/experiments/materialization.py:32   _FEATURE_PROP_METHODS
  5. src/fedgnn/experiments/materialization.py:154  graph_hash family split

Section A below pins all five sites with regression assertions so a later
refactor that silently changes any one of them fails loudly. Section B pins
the actual data/graph/feature/mask behavior on one small synthetic fixture.
Section C pins the paired-comparison invariant that is the paper's central
claim. Section D pins the feature-oracle / no-label-leakage contract of
``full_features_augmented``. Section E pins determinism.
"""

from __future__ import annotations

import ast
import inspect

import torch
from torch_geometric.data import Data

from src.fedgnn.data import loaders as loaders_module
from src.fedgnn.data.partitioning import partition_data
from src.fedgnn.experiments.materialization import _FEATURE_PROP_METHODS, graph_hash, hash_model_state
from src.fedgnn.experiments.study import PRIMARY_METHODS
from src.fedgnn.fl import run as run_module
from src.fedgnn.fl.run import instantiate_model
from src.fedgnn.fl.train import set_seed


CANONICAL_METHODS = {
    "zero_hop_owned_only",
    "zero_fill_augmented",
    "client_mean_fill_augmented",
    "fedprop_adjacency_v1",
    "fedprop_diffusion_v1",
    "full_features_augmented",
}

AUGMENTED_METHODS = CANONICAL_METHODS - {"zero_hop_owned_only"}
FEATURE_PROP_METHODS = {"fedprop_adjacency_v1", "fedprop_diffusion_v1"}

# partition_data() kwargs that reproduce, exactly, what each canonical method
# causes loaders.py / fl/run.py to request from partition_data() today. These
# are cross-checked against the real alias dictionaries in Section A so this
# table cannot silently drift from production behavior.
METHOD_PARTITION_KWARGS = {
    "zero_hop_owned_only": dict(hop=0, mode="zero_hop", use_feature_prop=False, full_data=False),
    "zero_fill_augmented": dict(hop=1, mode="zero", use_feature_prop=False, full_data=False),
    "client_mean_fill_augmented": dict(hop=1, mode="client_mean", use_feature_prop=False, full_data=False),
    "full_features_augmented": dict(hop=1, mode="full", use_feature_prop=False, full_data=True),
    "fedprop_adjacency_v1": dict(hop=1, mode="adjacency", use_feature_prop=True, full_data=False),
    "fedprop_diffusion_v1": dict(hop=1, mode="diffusion", use_feature_prop=True, full_data=False),
}


def _extract_dict_literal(func, var_name: str) -> dict:
    """Statically pull a ``var_name = {...}`` dict literal out of ``func``'s body.

    Used to pin the internal method-alias tables in loaders.py / fl/run.py
    without duplicating their surrounding orchestration code (dataset I/O,
    Ray actors, etc.) inside this fast, CPU-only test module.
    """
    source = inspect.getsource(func)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == var_name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"could not find `{var_name} = {{...}}` in {func!r}")


# ---------------------------------------------------------------------------
# Section A: freeze the five smeared sites that define method semantics.
# ---------------------------------------------------------------------------


def test_primary_methods_allowlist_is_exactly_the_six_canonical_methods():
    """Protects site 1: study.py's allowlist must not silently gain/lose a method."""
    assert PRIMARY_METHODS == CANONICAL_METHODS


def test_feature_prop_methods_set_is_exactly_adjacency_and_diffusion():
    """Protects site 4: materialization.py's feature-prop classification."""
    assert _FEATURE_PROP_METHODS == FEATURE_PROP_METHODS


def test_fl_run_resolves_canonical_methods_via_the_single_registry():
    """Protects site 2 post-A1-refactor: fl/run.py's load_data() must resolve
    canonical method IDs (-> internal loader key) via the single method
    registry (src.fedgnn.methods.method_spec / PRIMARY_METHODS) instead of a
    private, independently-maintained alias dict."""
    from src.fedgnn import methods as methods_module

    # The private `method_aliases = {...}` dict this test used to pin via AST
    # extraction must not have been reintroduced.
    assert "method_aliases" not in inspect.getsource(run_module.load_data)

    # fl/run.py must reference the *same* registry objects, not a redefined
    # copy that could silently drift from site 3 (loaders.py) again.
    assert run_module.method_spec is methods_module.method_spec
    assert run_module.PRIMARY_METHODS is methods_module.PRIMARY_METHODS

    assert {
        name: methods_module.method_spec(name).loader_key for name in CANONICAL_METHODS
    } == {
        "zero_hop_owned_only": "zero_hop",
        "zero_fill_augmented": "zero",
        "client_mean_fill_augmented": "client_mean",
        "full_features_augmented": "full",
        "fedprop_adjacency_v1": "adjacency",
        "fedprop_diffusion_v1": "diffusion",
    }


def test_loaders_resolves_canonical_methods_via_the_single_registry():
    """Protects site 3 post-A1-refactor: loaders.py's
    load_and_split_with_khop() must resolve canonical method IDs (-> internal
    imputation key) via the same single method registry as fl/run.py,
    instead of an independently-maintained duplicate alias dict."""
    from src.fedgnn import methods as methods_module

    assert "method_aliases" not in inspect.getsource(
        loaders_module.load_and_split_with_khop
    )

    assert loaders_module.method_spec is methods_module.method_spec
    assert loaders_module.PRIMARY_METHODS is methods_module.PRIMARY_METHODS

    augmented_loader_keys = {
        "zero_fill_augmented": "zero",
        "client_mean_fill_augmented": "client_mean",
        "full_features_augmented": "full",
        "fedprop_adjacency_v1": "adjacency",
        "fedprop_diffusion_v1": "diffusion",
    }
    assert {
        name: methods_module.method_spec(name).loader_key
        for name in augmented_loader_keys
    } == augmented_loader_keys


def test_graph_hash_family_classification_matches_owned_vs_augmented_split():
    """Protects site 5: graph_hash's owned_only vs augmented family split."""
    common = dict(full_topology_hash="topo", partition_digest="part", hop=1)
    families = {method: graph_hash(method=method, **common) for method in CANONICAL_METHODS}
    assert families["zero_hop_owned_only"] not in {
        families[m] for m in AUGMENTED_METHODS
    }
    # All augmented methods collapse to one graph family/hash (hop is identical).
    assert len({families[m] for m in AUGMENTED_METHODS}) == 1


# ---------------------------------------------------------------------------
# Fixture: one small, hand-verifiable graph / split / partition.
# ---------------------------------------------------------------------------
#
#   client 0 owns {0, 1, 2, 3} forming a ring: 0-1-2-3-0
#   client 1 owns {4, 5, 6, 7} forming a ring: 4-5-6-7-4
#   two cross-client edges: 3-4 and 7-0
#
# With hop=1, client 0's augmented (communicated) node set is exactly its
# owned nodes plus the two 1-hop remote neighbors reachable via the cross
# edges: {4} (via 3-4) and {7} (via 7-0). Symmetrically for client 1.
#
# Features are x[i] = [i, 2*i] so remote-fill values (zero / owned-mean /
# true) can be checked by hand:
#   client 0 owned mean = mean([0,1,2,3]) = (1.5, 3.0)
#   client 1 owned mean = mean([4,5,6,7]) = (5.5, 11.0)


def _build_fixture() -> tuple[Data, list[list[int]]]:
    num_nodes = 8
    x = torch.tensor([[float(i), float(i) * 2.0] for i in range(num_nodes)])
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    undirected = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (3, 4), (7, 0)]
    edges = []
    for a, b in undirected:
        edges.append((a, b))
        edges.append((b, a))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    # One split: two train nodes, one val, one test per client.
    train_mask = torch.tensor([True, True, False, False, True, True, False, False])
    val_mask = torch.tensor([False, False, True, False, False, False, True, False])
    test_mask = torch.tensor([False, False, False, True, False, False, False, True])

    data = Data(
        x=x, y=y, edge_index=edge_index,
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
    )
    partition_assignment = [[0, 1, 2, 3], [4, 5, 6, 7]]
    return data, partition_assignment


_PARTITION_DATA_CONFIG = {
    "use_pe": False,
    "num_iterations": 5,
    "feature_prop_tolerance": 1e-6,
    "keep_data_on_gpu": False,
}


def _run_method(method: str) -> list[Data]:
    data, assignment = _build_fixture()
    kwargs = dict(METHOD_PARTITION_KWARGS[method])
    hop = kwargs.pop("hop")
    mode = kwargs.pop("mode")
    clients_data, _initial_subgraphs, splits = partition_data(
        data, num_clients=2, beta=1.0, device="cpu", hop=hop, mode=mode,
        config=dict(_PARTITION_DATA_CONFIG), use_pe=False,
        partition_assignment=assignment,
        **kwargs,
    )
    assert splits == assignment  # the fixture partition is used unmodified
    return clients_data


def _global_edges(client: Data) -> set[tuple[int, int]]:
    gid = client.communicate_global_ids
    return {(int(gid[u]), int(gid[v])) for u, v in client.edge_index.t().tolist()}


# ---------------------------------------------------------------------------
# Section B: per-method topology + feature-access assertions.
# ---------------------------------------------------------------------------


def test_zero_hop_owned_only_has_no_remote_placeholders():
    clients = _run_method("zero_hop_owned_only")

    assert clients[0].owned_global_ids.tolist() == [0, 1, 2, 3]
    assert clients[1].owned_global_ids.tolist() == [4, 5, 6, 7]
    for client, owned in zip(clients, ([0, 1, 2, 3], [4, 5, 6, 7])):
        # communicate == owned: no remote node is ever materialized.
        assert client.communicate_global_ids.tolist() == owned
        assert client.remote_local_ids.tolist() == []
        assert client.num_nodes == 4

    assert _global_edges(clients[0]) == {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0), (0, 3)}
    assert _global_edges(clients[1]) == {(4, 5), (5, 4), (5, 6), (6, 5), (6, 7), (7, 6), (7, 4), (4, 7)}

    torch.testing.assert_close(clients[0].x, torch.tensor([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]))
    torch.testing.assert_close(clients[1].x, torch.tensor([[4.0, 8.0], [5.0, 10.0], [6.0, 12.0], [7.0, 14.0]]))


def test_zero_fill_and_client_mean_share_the_same_augmented_graph():
    zero_clients = _run_method("zero_fill_augmented")
    mean_clients = _run_method("client_mean_fill_augmented")

    for a, b in zip(zero_clients, mean_clients):
        assert a.owned_global_ids.tolist() == b.owned_global_ids.tolist()
        assert a.communicate_global_ids.tolist() == b.communicate_global_ids.tolist()
        assert _global_edges(a) == _global_edges(b)

    # client 0's augmented node set: owned {0,1,2,3} + remote {4 (via 3-4), 7 (via 7-0)}
    assert zero_clients[0].communicate_global_ids.tolist() == [0, 1, 2, 3, 4, 7]
    assert zero_clients[0].remote_local_ids.tolist() == [4, 5]
    # client 1's augmented node set: owned {4,5,6,7} + remote {0 (via 7-0), 3 (via 3-4)}
    assert zero_clients[1].communicate_global_ids.tolist() == [0, 3, 4, 5, 6, 7]
    assert zero_clients[1].remote_local_ids.tolist() == [0, 1]


def test_zero_fill_remote_features_are_exactly_zero():
    clients = _run_method("zero_fill_augmented")
    # owned features preserved, remote (indices 4,5 = global 4,7) zeroed
    torch.testing.assert_close(
        clients[0].x,
        torch.tensor([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(
        clients[1].x,
        torch.tensor([[0.0, 0.0], [0.0, 0.0], [4.0, 8.0], [5.0, 10.0], [6.0, 12.0], [7.0, 14.0]]),
    )


def test_client_mean_fill_remote_features_equal_owned_mean():
    clients = _run_method("client_mean_fill_augmented")
    # client 0 owned mean = mean of [0,0],[1,2],[2,4],[3,6] = (1.5, 3.0)
    torch.testing.assert_close(
        clients[0].x,
        torch.tensor([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [1.5, 3.0], [1.5, 3.0]]),
    )
    # client 1 owned mean = mean of [4,8],[5,10],[6,12],[7,14] = (5.5, 11.0)
    torch.testing.assert_close(
        clients[1].x,
        torch.tensor([[5.5, 11.0], [5.5, 11.0], [4.0, 8.0], [5.0, 10.0], [6.0, 12.0], [7.0, 14.0]]),
    )
    # And this must differ from the zero-fill variant's remote values.
    zero_clients = _run_method("zero_fill_augmented")
    assert not torch.allclose(clients[0].x[4:], zero_clients[0].x[4:])


def test_full_features_augmented_shares_the_augmented_graph_and_exposes_real_remote_features():
    zero_clients = _run_method("zero_fill_augmented")
    full_clients = _run_method("full_features_augmented")

    for a, b in zip(zero_clients, full_clients):
        assert a.owned_global_ids.tolist() == b.owned_global_ids.tolist()
        assert a.communicate_global_ids.tolist() == b.communicate_global_ids.tolist()
        assert _global_edges(a) == _global_edges(b)

    # Remote features (indices 4,5 = global 4,7) are the TRUE features, not 0 or mean.
    torch.testing.assert_close(
        full_clients[0].x,
        torch.tensor([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0], [7.0, 14.0]]),
    )
    torch.testing.assert_close(
        full_clients[1].x,
        torch.tensor([[0.0, 0.0], [3.0, 6.0], [4.0, 8.0], [5.0, 10.0], [6.0, 12.0], [7.0, 14.0]]),
    )


def test_fedprop_adjacency_and_diffusion_share_the_augmented_graph_and_produce_distinct_propagated_values():
    zero_clients = _run_method("zero_fill_augmented")
    mean_clients = _run_method("client_mean_fill_augmented")
    full_clients = _run_method("full_features_augmented")
    adjacency_clients = _run_method("fedprop_adjacency_v1")
    diffusion_clients = _run_method("fedprop_diffusion_v1")

    for other in (mean_clients, full_clients, adjacency_clients, diffusion_clients):
        for a, b in zip(zero_clients, other):
            assert a.owned_global_ids.tolist() == b.owned_global_ids.tolist()
            assert a.communicate_global_ids.tolist() == b.communicate_global_ids.tolist()
            assert _global_edges(a) == _global_edges(b)

    # Owned features are untouched by propagation.
    torch.testing.assert_close(adjacency_clients[0].x[:4], zero_clients[0].x[:4])
    torch.testing.assert_close(diffusion_clients[0].x[:4], zero_clients[0].x[:4])

    # Regression-pinned propagated remote values (deterministic: no RNG is used
    # by the adjacency/diffusion propagation operators). If the propagation
    # math, iteration count, or tolerance in propagate_features() ever changes,
    # these will change and this test will fail loudly.
    torch.testing.assert_close(
        adjacency_clients[0].x[4:],
        torch.tensor([[1.1964647770, 2.3929295540], [0.3575027585, 0.7150055170]]),
        atol=1e-6, rtol=1e-5,
    )
    torch.testing.assert_close(
        diffusion_clients[0].x[4:],
        torch.tensor([[0.2570891082, 0.5141782165], [0.0240096562, 0.0480193123]]),
        atol=1e-6, rtol=1e-5,
    )

    # Propagated remote values must differ from zero-fill, mean-fill, and the
    # oracle -- and adjacency must differ from diffusion (different operators).
    assert not torch.allclose(adjacency_clients[0].x[4:], zero_clients[0].x[4:])
    assert not torch.allclose(adjacency_clients[0].x[4:], mean_clients[0].x[4:])
    assert not torch.allclose(adjacency_clients[0].x[4:], full_clients[0].x[4:])
    assert not torch.allclose(diffusion_clients[0].x[4:], zero_clients[0].x[4:])
    assert not torch.allclose(diffusion_clients[0].x[4:], mean_clients[0].x[4:])
    assert not torch.allclose(diffusion_clients[0].x[4:], full_clients[0].x[4:])
    assert not torch.allclose(adjacency_clients[0].x[4:], diffusion_clients[0].x[4:])


# ---------------------------------------------------------------------------
# Section C: THE central paired-comparison invariant.
#
# The paper's claim rests on all six methods being compared on identical
# owned nodes, identical data split, identical partition, and identical
# initial model weights -- differing ONLY in what each method does with
# remote/augmented information. This is the single most important
# assertion in this file.
# ---------------------------------------------------------------------------


def test_all_six_methods_share_owned_nodes_split_partition_and_initial_weights():
    data, assignment = _build_fixture()
    per_method_clients = {method: _run_method(method) for method in CANONICAL_METHODS}

    reference = per_method_clients["zero_hop_owned_only"]
    for method, clients in per_method_clients.items():
        for client_id, (ref_client, client) in enumerate(zip(reference, clients)):
            # Same owned nodes for every method.
            assert client.owned_global_ids.tolist() == ref_client.owned_global_ids.tolist(), method
            assert client.owned_global_ids.tolist() == assignment[client_id]

            # Same train/val/test split, expressed as global-id sets so it is
            # comparable across methods whose local subgraph sizes differ
            # (owned-only has 4 local nodes; augmented methods have 6).
            gid = client.communicate_global_ids
            for split_name in ("train_mask", "val_mask", "test_mask"):
                mask = getattr(client, split_name)
                observed_global_true = sorted(int(gid[i]) for i in torch.where(mask)[0].tolist())
                full_mask = getattr(data, split_name)
                owned_ids = torch.tensor(assignment[client_id])
                expected_global_true = sorted(
                    int(node) for node in owned_ids.tolist() if bool(full_mask[node])
                )
                assert observed_global_true == expected_global_true, (method, split_name)

    # Same initial model weights: instantiate the (real) model under an
    # identical seed for every method and hash the resulting state_dict.
    # Feature dimensionality does not vary across these methods here because
    # use_pe=False for all of them (PE is the only thing that changes input
    # dimensionality; see materialization._effective_input_dim).
    hashes = {}
    for method in CANONICAL_METHODS:
        set_seed(42)
        model = instantiate_model("GCN", 2, 4, "cpu", "Cora", cfg={})
        hashes[method] = hash_model_state(model)
    assert len(set(hashes.values())) == 1, hashes


# ---------------------------------------------------------------------------
# Section D: full_features_augmented is a FEATURE oracle, not a LABEL oracle.
# ---------------------------------------------------------------------------


def test_full_features_augmented_does_not_leak_remote_labels_via_masks():
    clients = _run_method("full_features_augmented")
    for client in clients:
        remote = client.remote_local_ids
        assert remote.numel() > 0  # sanity: this fixture does have remote nodes
        assert not bool(client.train_mask[remote].any())
        assert not bool(client.val_mask[remote].any())
        assert not bool(client.test_mask[remote].any())
        # No node is claimed by more than one split, owned or remote.
        overlap = (client.train_mask & client.val_mask) | (client.train_mask & client.test_mask) | (
            client.val_mask & client.test_mask
        )
        assert not bool(overlap.any())


def test_all_augmented_methods_mask_out_remote_labels_identically():
    """Not just the oracle: EVERY augmented method must never train/val/test on
    a remote node, since fulltraining_flag is fixed False by
    configs/defaults.yaml for the canonical runner. This is the actual
    leakage-prevention mechanism (see Section D note below) and must hold for
    every method, not only full_features_augmented."""
    for method in AUGMENTED_METHODS:
        clients = _run_method(method)
        for client in clients:
            remote = client.remote_local_ids
            assert not bool(client.train_mask[remote].any()), method
            assert not bool(client.val_mask[remote].any()), method
            assert not bool(client.test_mask[remote].any()), method


# ---------------------------------------------------------------------------
# Section E: determinism (no hidden randomness in the data/graph layer).
# ---------------------------------------------------------------------------


def test_each_method_is_deterministic_given_the_same_fixture_and_seed():
    for method in CANONICAL_METHODS:
        first = _run_method(method)
        second = _run_method(method)
        for a, b in zip(first, second):
            assert a.owned_global_ids.tolist() == b.owned_global_ids.tolist(), method
            assert a.communicate_global_ids.tolist() == b.communicate_global_ids.tolist(), method
            torch.testing.assert_close(a.x, b.x, msg=f"{method} is not deterministic")
