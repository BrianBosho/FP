# A9 Parity Audit: Minimal Runner vs. Legacy Platform

Audit date: 2026-07-14
Branch: `reorg/experiments-configs-results`
Repository snapshot: `79d0d73`
Scope: read-only code and fixture review. No dataset sweep or expensive experiment was launched.

## Executive verdict

The minimal runner is ready to be the preferred interface for new local
experiments, but it is **not yet a numerical replacement for the legacy Ray
platform**. Retiring the legacy runner now would make historical reproduction
and direct result comparison ambiguous.

The six data/method contracts are substantially aligned. The remaining gaps are
in training state, evaluation surface, checkpoint selection, positional
encoding, and result fields. These are scientific semantics, not merely output
format differences.

Recommended policy:

1. Keep the legacy platform read-only for historical recovery and parity.
2. Use the simple command for new development and bounded smoke tests.
3. Do not delete the legacy platform until the parity gates in Section 6 pass,
   or until the paper explicitly declares the minimal runner to be a new
   protocol and reruns the confirmatory panel under it.

## Evidence reviewed

- Canonical method registry: [`src/fedgnn/methods.py`](../../src/fedgnn/methods.py)
- Minimal config/runner: [`src/fedgnn/simple_cli.py`](../../src/fedgnn/simple_cli.py)
- Minimal training loop: [`src/fedgnn/fl/reference.py`](../../src/fedgnn/fl/reference.py)
- Legacy orchestration: [`src/fedgnn/fl/run.py`](../../src/fedgnn/fl/run.py)
- Shared partition primitive: [`src/fedgnn/data/partitioning.py`](../../src/fedgnn/data/partitioning.py)
- Legacy loader wrappers: [`src/fedgnn/data/loaders.py`](../../src/fedgnn/data/loaders.py)
- Frozen method access contract: [`A0_METHOD_ACCESS_CONTRACTS.md`](A0_METHOD_ACCESS_CONTRACTS.md)
- Frozen graph/mask/model tests: [`tests/test_scientific_invariants_frozen.py`](../../tests/test_scientific_invariants_frozen.py)
- Minimal result contract: [`A7_SIMPLE_RESULT_CONTRACT.md`](A7_SIMPLE_RESULT_CONTRACT.md)

The focused audit suite passed with the current environment:

```text
47 passed
/home/bosho/.conda/envs/fedgnn/bin/python -m pytest -q \
  tests/test_scientific_invariants_frozen.py \
  tests/test_method_contracts.py tests/test_simple_cli.py \
  tests/test_reference_loop.py tests/test_simple_results.py \
  tests/test_evaluation_metrics.py
```

These tests establish contract and component behavior. They are not a claim of
end-to-end numerical parity.

## 1. Six-method contract comparison

The simple runner resolves every method through the single registry, then calls
`partition_data()` with the registry's graph/imputation flags. The legacy path
resolves the same IDs in `fl.run.load_data()` and `data.loaders`, then calls the
same underlying partition implementation through
`partition_data_with_logs()`. This gives strong data-contract parity when
diagnostic logging and shard caching are disabled.

| Canonical method | Registry loader key | Simple request | Legacy request | Contract status |
|---|---|---|---|---|
| `zero_hop_owned_only` | `zero_hop` | `hop=0`, owned-only, no FP | `load_and_split`, `hop=0` | **Aligned** |
| `zero_fill_augmented` | `zero` | augmented, zero remote features | k-hop `imputation_method=zero` | **Aligned** |
| `client_mean_fill_augmented` | `client_mean` | augmented, owned-client mean | k-hop `imputation_method=client_mean` | **Aligned** |
| `fedprop_adjacency_v1` | `adjacency` | augmented, adjacency FP | k-hop `imputation_method=adjacency` | **Aligned; effective mode not surfaced** |
| `fedprop_diffusion_v1` | `diffusion` | augmented, heat/diffusion FP | k-hop `imputation_method=diffusion` | **Requested operator aligned; effective substitution not surfaced** |
| `full_features_augmented` | `full` | augmented, true remote features, masks retained | k-hop `imputation_method=full` | **Aligned when `fulltraining_flag=false`** |

The frozen fixture confirms owned IDs, communicated graph topology, remote
feature values, masks, and paired initial model weights for all six methods. It
also confirms that `full_features_augmented` is a feature oracle, not a label
oracle. See Sections B-D of
[`test_scientific_invariants_frozen.py`](../../tests/test_scientific_invariants_frozen.py).

Important qualification: `partition_data()` and the legacy wrapper share the
graph construction, but the legacy wrapper may additionally write propagation
diagnostics and may use shard caches. Those are operational differences, not
the method definition, and should be disabled for a direct parity comparison.

## 2. One-round result-field comparison

### Minimal result

The simple path writes `config.yaml`, streamed `metrics.csv`, and atomic
`result.json`. Its reference result contains:

- resolved method/model/dataset and explicit seed bundle;
- round number, global validation loss/accuracy, and global test accuracy;
- best-validation or terminal checkpoint policy and selected round;
- global and client evaluation summaries, including macro-F1 and balanced
  accuracy;
- provenance metadata: Git state, device, phase timings, model and initial-state
  hashes, split/partition/graph hashes, client/partition/boundary counts, peak
  resource observations, theoretical communication bytes, and (for feature
  propagation) requested/effective operator identity.

### Legacy result

The legacy path returns a larger platform record from
[`run_with_server()`](../../src/fedgnn/fl/run.py), including:

- optional `round_history` with average client validation metrics;
- `client_test_acc_micro`, client-test macro accuracy, and per-client values;
- `global_test_surface` (`full_graph` for one client, `client_test_graphs` for
  multiple clients);
- partition statistics and timing sinks;
- requested/effective propagation modes;
- platform manifests, run IDs, attempts, and registry/index records.

The schemas can be mapped, but they are not currently equivalent. In
particular, a one-round result with the same config does not guarantee the same
metric because the evaluation and optimizer semantics differ below.

## 3. Scientific parity gaps

### 3.1 Evaluation surface differs for multiple clients

The minimal loop evaluates the aggregated model on `full_data` for validation
and test. The legacy runner evaluates multi-client test performance on the
preprocessed client graphs and reports `global_test_surface=client_test_graphs`.
Only the single-client legacy branch uses the full graph.

This changes the question being measured when remote features are imputed or
propagated. It is the highest-priority parity decision.

### 3.2 Checkpoint selection uses different validation signals

The minimal loop selects the highest **global full-graph validation accuracy**.
The legacy loop selects on average client validation accuracy or validation loss
(either can mark an improvement), then restores that state. It uses zero-based
round indices in its legacy extras; the minimal loop reports one-based rounds.

These policies can select different models even with identical local updates.

### 3.3 Optimizer state is reset in the minimal loop

The legacy `FLClient` constructs one optimizer per client and retains its state
across federated rounds. The minimal loop creates a fresh optimizer when each
client model is trained each round. This is equivalent for plain SGD without
momentum, but not for SGD momentum, Adam, or AdamW.

Consequently, `optimizer: Adam` or `SGD` with nonzero momentum cannot claim
numerical parity yet.

### 3.4 Per-round training seeds intentionally differ

The legacy client derives a seed as `client_training_seed + client_id` and
reuses it on each round. The minimal loop derives a distinct seed for each
round/client pair. The minimal behavior is preferable for an independent
stochastic stream, but it is not a reproduction of the legacy random sequence.

### 3.5 Global positional encoding is not the same

The legacy k-hop loader recomputes and appends RFP features to the global graph
when `use_pe` is enabled. The minimal path applies PE during client
materialization but evaluates `full_data` as supplied. For PE-enabled runs this
can produce a feature-dimension or feature-surface mismatch.

### 3.6 Effective propagation is not recorded by the minimal result

Dense diffusion requests can resolve to a Chebyshev heat-kernel implementation
through `resolve_effective_mode()`. The legacy extras report requested and
effective modes. The minimal result records the requested method but currently
does not expose the effective operator. Diffusion parity therefore cannot be
audited from `result.json` alone.

### 3.7 Supported execution features are intentionally narrower

The simple config rejects or does not implement several legacy execution
features, including Ray shard caching, mini-batch NeighborLoader training,
mixed precision, adaptive device switching, and legacy early stopping. This is
acceptable for the minimal core, but it is not feature parity.

### 3.8 Model/output-dimension inference can differ at the margins

The minimal loop infers class count from `full_data.y.max()+1` and input width
from `full_data`. The legacy loop uses the dataset object's `num_classes` and
the first client graph's feature width. They agree on ordinary Cora-like
fixtures, but a dataset with absent labels or method-specific feature
augmentation should be checked explicitly.

## 4. What is already safe to rely on

The following properties are well covered and can be used by the simple path:

- the six canonical method IDs and their graph/imputation contracts;
- paired topology, feature-access, mask, and initial-weight invariants;
- explicit aggregation policy (`fedavg_weighted` or `mean`);
- explicit checkpoint policy (`best_validation` or `terminal`);
- explicit six-field seed bundle in resolved scalar configs;
- no Ray/W&B/SQLite dependency in the simple command import path;
- atomic, schema-checked result files and resumable sequential sweep scripts.

## 5. Retirement decision

### Safe now

- Make `fedprop --config CONFIG --output DIRECTORY` the documented command for
  new smoke tests and development.
- Keep one scalar config per run and use scripts for sweeps.
- Use the legacy runner only to recover or inspect already-produced artifacts.

### Not safe now

- Delete `src/fedgnn/fl/run.py`, `server.py`, `client.py`, or the study/run-store
  modules.
- Claim that a simple-run result reproduces a historical multi-client result.
- Start the paper's confirmatory panel while silently mixing legacy and simple
  evaluation surfaces.

## 6. Minimum gates before legacy retirement or paper-panel substitution

1. **Fixture parity gate:** on the frozen graph, materialize each method once
   and compare client node IDs, edges, features, masks, feature dimensions, and
   partition assignment between both entry paths.
2. **One-round numerical gate:** with a shared materialized client list,
   explicit model-init seed, plain SGD (no momentum), one local epoch, and one
   round, compare the selected model state and metrics under an explicitly
   chosen evaluation surface.
3. **Protocol decision:** choose and document whether the new paper protocol is
   full-graph evaluation or legacy client-graph evaluation. Do not call them
   interchangeable.
4. **State/seed decision:** either make the simple loop preserve optimizer
   state and legacy seed reuse, or declare the simple loop a new protocol and
   rerun all confirmatory results under it.
5. **PE/operator gate:** ensure PE-enabled runs use the same global feature
   surface and record requested/effective propagation operators.
6. **Result mapping gate:** verify that every paper table field can be derived
   from the simple result directory without opening the legacy registry.
7. **Six-method smoke gate:** execute one bounded Cora CPU run for all six
   methods and verify successful outputs, finite metrics, seed bundle, and
   complete metadata before any expensive dataset panel.

Until these gates pass, the correct status is **minimal interface ready;
platform retirement blocked by scientific parity**.
