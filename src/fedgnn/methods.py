"""Single source of truth for FedProp's six canonical method identities.

Replaces five call sites (study.py's allowlist, two duplicated alias dicts
in fl/run.py and data/loaders.py, materialization.py's feature-prop set, and
its hardcoded graph_hash family split) that used to be edited by hand in
lockstep, three of which failed silently if missed.
"""

from __future__ import annotations

from collections import namedtuple

# graph_family: owned_only (hop forced to 0, no remote nodes) | augmented.
# loader_key: dispatch key used by data/loaders.py & fl/run.py (also
# propagate_features()'s `mode`). remote_imputation: none|zero|client_mean|
# propagated|oracle. is_oracle: TRUE remote features exposed (labels still
# masked; see tests/test_scientific_invariants_frozen.py Section D).
MethodSpec = namedtuple(
    "MethodSpec",
    "graph_family loader_key remote_imputation propagation_operator "
    "is_feature_propagation is_oracle",
)

METHOD_REGISTRY: dict[str, MethodSpec] = {
    "zero_hop_owned_only": MethodSpec("owned_only", "zero_hop", "none", None, False, False),
    "zero_fill_augmented": MethodSpec("augmented", "zero", "zero", None, False, False),
    "client_mean_fill_augmented": MethodSpec("augmented", "client_mean", "client_mean", None, False, False),
    "fedprop_adjacency_v1": MethodSpec("augmented", "adjacency", "propagated", "adjacency", True, False),
    "fedprop_diffusion_v1": MethodSpec("augmented", "diffusion", "propagated", "diffusion", True, False),
    "full_features_augmented": MethodSpec("augmented", "full", "oracle", None, False, True),
}

# Reconstruction-only conditions.  They use the same augmented graph and
# zero-filled input as the ordinary baseline, then replace remote rows with a
# specifically defined non-iterative imputer in the simple runner.  Keeping
# these outside PRIMARY_METHODS prevents them from silently changing the six
# confirmatory-method panel while still making them runnable downstream.
ANALYSIS_METHOD_REGISTRY: dict[str, MethodSpec] = {
    "known_neighbor_mean_augmented": MethodSpec("augmented", "zero", "known_neighbor_mean", None, False, False),
    "harmonic_exact_augmented": MethodSpec("augmented", "zero", "harmonic_exact", None, False, False),
    "one_step_adjacency_augmented": MethodSpec("augmented", "zero", "one_step_adjacency", None, False, False),
    # FedProp v2 (study S1).  fedprop_rw: boundary-reset propagation with the
    # random-walk operator D^-1 A, whose fixed point is the exact harmonic
    # extension (an exact neighbour mean at L=1 under the leaf model); the
    # symmetric operator of fedprop_adjacency_v1 shrinks imputations by about
    # sqrt(d_u/d_v).  The other three are mechanism controls; see
    # src/fedgnn/analysis/controls.py.
    "fedprop_rw_augmented": MethodSpec("augmented", "asymmetric_random_walk", "propagated", "asymmetric_random_walk", True, False),
    "anonymous_stub_augmented": MethodSpec("augmented", "zero", "anonymous_stub", None, False, False),
    "degree_only_augmented": MethodSpec("augmented", "zero", "degree_only", None, False, False),
    "self_loop_reweight_owned_only": MethodSpec("owned_only", "zero_hop", "self_loop_reweight", None, False, False),
}

PRIMARY_METHODS: frozenset[str] = frozenset(METHOD_REGISTRY)
FEATURE_PROP_METHODS: frozenset[str] = frozenset(
    name for name, spec in METHOD_REGISTRY.items() if spec.is_feature_propagation
)
# Internal propagation-operator keys usable directly, bypassing the six
# canonical methods, for legacy sweeps in loaders.py/run.py; not canonical.
LEGACY_PROPAGATION_MODES: frozenset[str] = frozenset({
    "page_rank", "random_walk", "asymmetric_random_walk", "efficient",
    "propagation", "chebyshev_diffusion", "chebyshev-diffusion",
    "chebyshev_diffusion_operator", "chebyshev-diffusion-operator",
    "appnp", "heat_kernel_exact",
})


class UnknownMethodError(ValueError):
    """A method ID is not one of the six canonical FedProp methods."""


def method_spec(method: str) -> MethodSpec:
    """Look up a method's identity; call before any loading/training so an
    unknown method fails loudly instead of falling through silently."""
    try:
        return METHOD_REGISTRY[method]
    except KeyError:
        try:
            return ANALYSIS_METHOD_REGISTRY[method]
        except KeyError:
            raise UnknownMethodError(
                f"Unknown FedProp method ID: {method!r}. Known methods: "
                f"{sorted(METHOD_REGISTRY | ANALYSIS_METHOD_REGISTRY)}"
            ) from None
