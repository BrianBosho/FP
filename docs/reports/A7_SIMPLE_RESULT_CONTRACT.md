# A7 simple result contract

The minimal experiment path writes one ordinary directory:

```text
output/
  config.yaml
  metrics.csv
  result.json
```

`src.fedgnn.simple_results.ExperimentOutput` is used by the in-process runner.
It has no dependency on Ray, W&B, pandas, SQLite, run IDs, or a study registry.
The constructor writes the resolved config; `append_metrics()` streams one
fixed-schema row per round; `finish()` writes a success record; and `fail()`
writes an explicit terminal failure record. Successful records also expose
provenance and compute metadata (Git state, device, phase timings, model and
initial-state hashes, split/partition/graph hashes, realized client counts,
boundary statistics, peak resource observations, and theoretical communication
bytes). Feature-propagation records additionally state the requested and
effective operator; the simple path does not substitute operators unless the
legacy Chebyshev safety option is explicitly enabled.

The older `src.fedgnn.results` module remains untouched for compatibility with
the existing platform runner. It has a larger schema and currently imports
pandas, so it is not used by the simple command. The legacy runner remains
available for historical recovery and parity checks; new scalar experiments use
`fedprop --config ... --output ...`.
