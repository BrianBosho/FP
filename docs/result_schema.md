# Canonical run bundle

One run represents one dataset, method, model, partition setting, and explicit
seed bundle. A successful bundle lives at:

```text
$FEDPROP_HOME/runs/<study_id>/<run_id>/
├── manifest.json
├── requested.yaml
├── resolved.yaml
├── environment.json
├── status.json
├── metrics.jsonl
├── summary.json
├── stdout.log
├── stderr.log
└── artifacts/
```

The manifest is written last, after required files validate, and records their
SHA-256 checksums. A directory without a valid manifest is never considered a
successful run. Failed and interrupted attempts stay under `attempts/` so their
logs remain inspectable without contaminating confirmatory analyses.

`condition_id` hashes scientific inputs and the seed bundle while excluding
output and orchestration fields. `run_id` additionally binds code, environment,
dataset, split, partition, graph, and effective-method identities when available.

`summary.json` keeps a common run/provenance envelope but may contain a nested
study-specific payload. Reconstruction sufficient statistics must not be
flattened into the downstream-accuracy schema.
