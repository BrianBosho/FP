# A7 simple result contract

The minimal experiment path writes one ordinary directory:

```text
output/
  config.yaml
  metrics.csv
  result.json
```

`src.fedgnn.simple_results.ExperimentOutput` is the migration target for the
future in-process runner. It has no dependency on Ray, W&B, pandas, SQLite,
run IDs, or a study registry. The constructor writes the resolved config;
`append_metrics()` streams one fixed-schema row per round; `finish()` writes a
success record; and `fail()` writes an explicit terminal failure record.

The older `src.fedgnn.results` module remains untouched for compatibility with
the existing platform runner. It has a larger schema and currently imports
pandas, so it should not be used by the simple command once A6/A8 integration
begins. This adapter intentionally is not wired into `experiments/cli.py` or
`fl/run.py` yet; that is the separate A6/A8 task and avoids changing the
currently working legacy path during the contract migration.
