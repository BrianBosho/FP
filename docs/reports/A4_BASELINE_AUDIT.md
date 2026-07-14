# A4 baseline audit

## Scope decision

The six downstream training methods remain the canonical primary panel. The
revision execution plan describes KnownNeighborMean, an exact harmonic solve,
and a one-step adjacency update as optional reconstruction conditions rather
than additions to that six-method panel. They therefore live in the analysis
layer and do not change `METHOD_REGISTRY`, downstream loader dispatch, or the
current A3 work.

The focused implementation is
`src/fedgnn/analysis/baselines.py`. It has no result-directory, logging, Ray,
or iterative-propagation dependency.

## Contracts

- `known_neighbor_mean`: unweighted arithmetic mean of owned neighbours for
  each remote placeholder. Owned rows are unchanged. A remote node with no
  owned neighbour is zero-filled and counted in the returned `uncovered`
  integer. Remote feature values are never read.
- `harmonic_imputation`: exact unweighted Dirichlet solution
  `L_UU X_U = -L_UV X_V` on a small graph. Owned values are clamped exactly.
  A remote component without an owned boundary is singular; this implementation
  raises `ValueError` rather than silently selecting a value. It is an
  analysis-sized anchor, not a training-time operator.
- `one_step_adjacency`: one symmetric GCN-normalized update using `A + I`,
  initialized with zero remote rows, followed by one owned-row clamp. It does
  not run a tolerance loop, blending, or early stopping.

All three functions canonicalize input edges as undirected, coalesced, and
self-loop-free before applying their own operator. This prevents storage
direction and duplicate-edge conventions from changing the condition.

## Harmonic equivalence warning

The arithmetic KnownNeighborMean is **not generally equal** to the normalized
harmonic estimator. Symmetric normalized operators weight neighbours through
degree normalization; equality requires additional regular-degree assumptions
or a different (unnormalized) Laplacian. The toy path equality is therefore not
a general equivalence claim.

## Remaining integration work

The analysis functions are covered by focused tensor-level tests but are not
yet wired into `run_reconstruction_eval.py` or a revision sweep. Before doing
that, the team must choose whether the optional harmonic condition belongs in
the final revision grid and decide how to represent singular remote
components in the reported panel. Wiring these conditions into the primary
method registry would change the six-method invariant and should be a separate,
explicit protocol decision.
