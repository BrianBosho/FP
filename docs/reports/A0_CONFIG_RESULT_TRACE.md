# A0 Config-to-Result Trace

Trace recorded from the Cora smoke on 2026-07-14 at commit `907e06f`.

1. Input: `configs/studies/cora_smoke.yaml`.
2. `expand_study` validates and expands the matrix to one atomic condition:
   Cora, `zero_hop_owned_only`, GCN, one client, beta 1.0, hop 1, seed 0.
3. `materialize_condition` resolves the base configuration and records the
   scientific input identity.
4. `run_atomic_condition` creates an attempt, invokes the existing Ray-backed
   `main_experiment`, and captures stdout/stderr and training artifacts.
5. The completed run is promoted to:
   `/tmp/fedprop-a0-store/runs/cora_smoke/cora_smoke-29f135689dab86c4/`.
6. The resolved configuration records aggregation, partition policy, checkpoint
   policy, and the six consumed seed streams in `resolved.yaml`.
7. `manifest.json`, `scientific_inputs.json`, `summary.json`, `metrics.jsonl`,
   and `status.json` record the result and scientific hashes. The manifest
   validation checks passed: complete repetition, explicit seed bundle, complete
   paper hashes, and matching scientific hashes.

This trace documents the current platform path. It is intentionally a baseline
for the later A6-A8 work; it is not yet the target minimal
`run_experiment(config, output_dir)` path.
