# Experiment Results

This is the runtime output control room for FP experiments.

Most files under this directory are intentionally gitignored. Raw historical results are preserved here for local provenance, while tracked paper tables and code should use manifests, configs, and scripts.

## Layout

```text
experiments/results/
├── current/          # New run output should land here by default.
├── registry/         # Structured/canonical mirrors and manifests.
├── legacy/           # Old scattered result roots moved here non-destructively.
└── propagator_eval/  # Propagator evaluation runtime outputs.
```

## Compatibility

Several old result paths are temporary symlinks into this tree, for example:

```text
results -> experiments/results/legacy/root_results
experiments/cora_results_test -> experiments/results/legacy/prelim/cora_results_test
experiments/output/result_registry -> experiments/results/registry
```

Do not add new runs to those old paths. Use `experiments/results/current/` for new raw outputs and regenerate the structured registry when needed.
