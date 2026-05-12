# FP Re-org Plan

Goal: make `experiments/` the clean control room. When we open it, configs and results should be obvious, stable, and navigable.

The highest priority for this branch is:

```text
experiments/
├── configs/    # neat source-of-truth run definitions
└── results/    # neat source-of-truth runtime/result organization
```

Everything else can follow after those two are sane.

## Live Checklist

- [x] Phase 0: Snapshot current tree and sizes
- [x] Phase 0: Baseline tests recorded
- [x] Phase 1: Archive legacy `conf/`
- [x] Phase 1: Add `conf` compatibility symlink
- [x] Phase 1: Validate config loading/tests
- [x] Phase 2: Create `experiments/results/` target directories
- [x] Phase 2: Move legacy result roots and add compatibility symlinks
- [x] Phase 2: Regenerate structured result registry in new home
- [x] Phase 2: Validate registry and notebook JSON
- [ ] Phase 3: Move experiment/root scripts into `experiments/scripts/`
- [ ] Phase 3: Validate shell/Python script syntax
- [ ] Phase 4: Move experiment-specific notebooks into `experiments/notebooks/`
- [ ] Phase 4: Validate notebook JSON
- [ ] Phase 5: Move broad docs/reports into final docs homes
- [ ] Phase 6: Consolidate dataset roots
- [ ] Phase 7: Update stale path references and remove symlink reliance
- [ ] Final: Full tests pass
- [ ] Final: Big runtime results remain ignored/untracked

Status notes:

- Phase 0 baseline: raw `pytest -q` is blocked in this shell by import/environment issues (`src` path, missing `torch_geometric`, Python 3.8 type-hint compatibility).
- Phase 1 targeted config tests: `PYTHONPATH=. pytest -q tests/test_config_merge.py tests/test_cli_smoke.py` passes with one skipped test.
- Phase 1 validator: `python experiments/validate_configs.py` currently hits `AttributeError: module 'torch' has no attribute 'nn'`; treat as environment/import cleanup, not a config-path failure.
- Phase 2 registry validation: required paths exist, old paths resolve through compatibility symlinks, `notebooks/catalog_results.ipynb` is valid JSON, and targeted config smoke tests still pass.
- Phase 2 visual cleanup: removed internal top-level symlinks from `experiments/results/` so the folder now shows only `README.md`, `current/`, `legacy/`, `propagator_eval/`, and `registry/`.

## Current Branch

Work is happening on:

```text
reorg/experiments-configs-results
```

Before each phase:

```bash
git branch --show-current
git status --short --branch
```

## Desired Final Structure

```text
FP/
├── src/
├── tests/
├── notebooks/
├── datasets/
├── docs/
├── experiments/
│   ├── configs/
│   │   ├── README.md
│   │   ├── shared/
│   │   ├── planetoid/
│   │   ├── large/
│   │   ├── heterophilic/
│   │   ├── ablations/
│   │   ├── reruns/
│   │   ├── smoke/
│   │   └── archive/
│   │       └── conf_legacy/
│   │
│   ├── results/
│   │   ├── README.md
│   │   ├── current/
│   │   ├── registry/
│   │   │   ├── structured_sources/
│   │   │   ├── inventory/
│   │   │   ├── summaries/
│   │   │   ├── status/
│   │   │   └── archive/
│   │   ├── legacy/
│   │   │   ├── batches/
│   │   │   ├── prelim/
│   │   │   ├── root_results/
│   │   │   ├── root_results_summary/
│   │   │   └── root_runs/
│   │   └── propagator_eval/
│   │
│   ├── notebooks/
│   │   ├── README.md
│   │   ├── planetoid/
│   │   ├── large/
│   │   ├── heterophilic/
│   │   ├── registry/
│   │   └── archive/
│   │
│   ├── scripts/
│   ├── docs/
│   └── archive/
│       ├── notebooks_legacy/
│       ├── scripts_legacy/
│       ├── docs_legacy/
│       └── misc_legacy/
└── logs/
```

The top-level `notebooks/` folder can stay for paper-wide or exploratory notebooks. Experiment-specific notebooks should live under `experiments/notebooks/` so the experiment control room has configs, results, scripts, docs, and notebooks together.

## Borrow From FedGraph

`/home/bosho/FP/fedgraph` is not part of this codebase, but it has a few useful organization ideas:

- It treats benchmark work as a first-class area with configs, execution artifacts, and figures grouped together.
- It has separate tutorial examples, which suggests we should keep small runnable examples separate from production scripts.
- Its docs are separate from package code, which matches our `docs/` plus `experiments/docs/` split.
- It keeps cluster/Ray infrastructure separate from benchmark configs, which supports keeping scheduler/cluster scripts in `experiments/scripts/scheduler/`.

What we should borrow:

```text
experiments/
├── configs/       # like FedGraph benchmark/configs
├── results/       # like benchmark/exp, but cleaner and gitignored
├── notebooks/     # experiment analysis notebooks next to experiment artifacts
├── figures/       # optional future home for generated publication figures
├── scripts/       # runners, parsers, registry builders, scheduler tools
└── docs/          # protocols and status notes
```

What we should not borrow directly:

- Do not mix logs/results into source-controlled benchmark folders.
- Do not keep one-off test scripts at repo root.
- Do not copy FedGraph code paths or APIs; this is only structural inspiration.

## Config Structure

`experiments/configs/` is the source of truth for new runs.

Canonical pattern:

```text
experiments/configs/<family>/<dataset>/<backbone>/<hop>/<purpose>.yaml
```

Examples:

```text
experiments/configs/planetoid/cora/gcn/hop1/main.yaml
experiments/configs/planetoid/cora/gat/hop2/pe.yaml
experiments/configs/large/amazon-computers/gcn/hop2/main.yaml
experiments/configs/heterophilic/roman-empire/gcn/hop1/main.yaml
```

Families:

```text
planetoid/       # Cora, Citeseer, Pubmed
large/           # ogbn-arxiv, Amazon Computers, Amazon Photos
heterophilic/    # Texas, Wisconsin, Actor, Roman-empire, Amazon-ratings, Minesweeper
ablations/       # PE, hop depth, beta, client count, operator sweeps
reruns/          # topups and failed rows
smoke/           # cheap sanity checks
archive/         # old configs and provenance
```

Purpose names:

```text
main.yaml
pe.yaml
topups.yaml
quickval.yaml
preflight.yaml
client_sweep.yaml
```

Legacy `conf/` should not be deleted. Move it to:

```text
experiments/configs/archive/conf_legacy/
```

During transition, keep a compatibility symlink:

```text
conf -> experiments/configs/archive/conf_legacy
```

## Results Structure

`experiments/results/` should become the single place to look for outputs.

Desired result layout:

```text
experiments/results/
├── README.md
├── current/
├── registry/
│   └── structured_sources/
├── legacy/
│   ├── batches/
│   ├── prelim/
│   ├── root_results/
│   ├── root_results_summary/
│   └── root_runs/
└── propagator_eval/
```

### Structured Registry Pattern

The structured registry mirrors configs, then fans out by condition:

```text
experiments/results/registry/structured_sources/
└── <family>/<dataset>/<model>/<hop>/<purpose>/<propagation>/<beta>/
    ├── summary.csv
    ├── provenance.json
    ├── source_paths.txt
    └── reps/
        └── run_<timestamp>/
            ├── training.csv
            ├── results.json
            └── results.txt
```

Example:

```text
experiments/results/registry/structured_sources/
└── planetoid/citeseer/gat/hop2/main/zero_hop/beta10000/
    ├── summary.csv
    ├── provenance.json
    ├── source_paths.txt
    └── reps/
        ├── run_20260429_103513/
        └── run_20260430_124656/
```

Important: `summary.csv` in the structured registry is computed from final client training accuracy in `training_*.csv`. It is useful for browsing raw artifacts, but paper tables should still use validated consolidated outputs.

## Experiment Notebooks

Experiment-specific notebooks should move under:

```text
experiments/notebooks/
├── README.md
├── planetoid/
├── large/
├── heterophilic/
├── registry/
└── archive/
```

Examples:

```text
experiments/notebooks/registry/catalog_results.ipynb
experiments/notebooks/planetoid/cora_ablation_analysis.ipynb
experiments/notebooks/large/ogbn_arxiv_scalability.ipynb
experiments/notebooks/heterophilic/heterophily_table.ipynb
```

Guideline:

- Keep paper-wide notebooks at top-level `notebooks/` if they synthesize everything.
- Move notebooks tied to a specific experiment family into `experiments/notebooks/<family>/`.
- Move old, duplicated, typo, or exploratory notebooks into `experiments/notebooks/archive/`.
- Keep notebook outputs either cleared or ignored unless they are intentionally part of a report.

## Archive And Legacy Policy

There will be a lot of history. Do not delete it during the re-org. Put it somewhere named clearly enough that future-us understands its status.

Use these buckets:

```text
experiments/configs/archive/       # old configs and legacy conf/
experiments/results/legacy/        # old raw runtime outputs
experiments/notebooks/archive/     # old exploratory or superseded notebooks
experiments/scripts/legacy/        # old launch/parsing scripts
experiments/docs/archive/          # old status reports and superseded plans
experiments/archive/misc_legacy/   # only for leftovers that do not fit elsewhere
```

Rule of thumb:

- `archive/` means preserved for provenance, not active.
- `legacy/` means old runtime/result shape that may still be read through compatibility paths.
- New work should not be added to archive or legacy folders.

## Legacy Results Mapping

Move ignored runtime result folders into `experiments/results/legacy/`.

```text
results/                         -> experiments/results/legacy/root_results/
results_summary/                 -> experiments/results/legacy/root_results_summary/
runs/                            -> experiments/results/legacy/root_runs/
experiments/results/R1*          -> experiments/results/legacy/batches/
experiments/results/R1b*         -> experiments/results/legacy/batches/
experiments/results/R5           -> experiments/results/legacy/batches/
experiments/cora_results_test/   -> experiments/results/legacy/prelim/cora_results_test/
experiments/citeseer_results_prelim/ -> experiments/results/legacy/prelim/citeseer_results_prelim/
experiments/pubmed_results_prelim/   -> experiments/results/legacy/prelim/pubmed_results_prelim/
experiments/output/result_registry/  -> experiments/results/registry/
experiments/propagator_eval/results/ -> experiments/results/propagator_eval/results/
```

During transition, keep compatibility symlinks for old paths outside `experiments/results/` so notebooks and scripts do not break all at once. Do not keep a symlink for every old batch at the top of `experiments/results/`; that defeats the main purpose of making the folder readable. Old batch outputs live under `experiments/results/legacy/batches/`.

## Step-by-Step Plan

### Phase 0: Snapshot

Create before-state manifests.

```bash
git branch --show-current
git status --short --branch

find conf experiments/configs scripts experiments docs reports data local_datasets \
  results results_summary runs experiments/results experiments/output \
  -maxdepth 3 -print > reorg_manifest_before.txt

du -sh results results_summary runs experiments/results experiments/output \
  experiments/*_results_* data local_datasets 2>/dev/null > reorg_sizes_before.txt
```

Baseline tests:

```bash
pytest -q
```

### Phase 1: Configs

1. Keep `experiments/configs/` as active.
2. Move `conf/` into `experiments/configs/archive/conf_legacy/`.
3. Add temporary compatibility symlink: `conf -> experiments/configs/archive/conf_legacy`.
4. Update obvious docs that point to old `conf/...` paths.

Tests:

```bash
pytest -q tests/test_config_merge.py tests/test_cli_smoke.py
python experiments/validate_configs.py
```

### Phase 2: Results

1. Create:

```text
experiments/results/current/
experiments/results/registry/
experiments/results/legacy/batches/
experiments/results/legacy/prelim/
experiments/results/legacy/root_results/
experiments/results/legacy/root_results_summary/
experiments/results/legacy/root_runs/
experiments/results/propagator_eval/
```

2. Move old ignored result roots using the mapping above.
3. Add compatibility symlinks from old locations to new locations.
4. Move or regenerate the structured registry under:

```text
experiments/results/registry/structured_sources/
```

5. Keep all result data gitignored.

Tests:

```bash
python experiments/build_structured_result_registry.py --clean \
  --dest experiments/results/registry/structured_sources

python - <<'PY'
from pathlib import Path
required = [
    "experiments/results/registry/structured_sources/manifest.csv",
    "experiments/results/legacy/prelim/cora_results_test",
    "experiments/results/legacy/batches",
]
for p in required:
    print(p, Path(p).exists())
PY
```

Notebook JSON smoke:

```bash
python - <<'PY'
import json
from pathlib import Path
json.loads(Path("notebooks/catalog_results.ipynb").read_text())
print("notebook JSON OK")
PY
```

### Phase 3: Scripts

Move script entrypoints into:

```text
experiments/scripts/
├── run/
├── parse/
├── registry/
├── scheduler/
└── legacy/
```

Tests:

```bash
bash -n $(find experiments/scripts -name '*.sh')
python -m py_compile $(find experiments/scripts -name '*.py')
pytest -q tests/test_cli_smoke.py
```

Search for stale references:

```bash
rg "scripts/|experiments/[A-Za-z0-9_]+\\.py|experiments/[A-Za-z0-9_]+\\.sh"
```

### Phase 4: Experiment Notebooks

Create:

```text
experiments/notebooks/planetoid/
experiments/notebooks/large/
experiments/notebooks/heterophilic/
experiments/notebooks/registry/
experiments/notebooks/archive/
```

Move experiment-specific notebooks into the matching subfolder. Keep paper-wide notebooks at top-level `notebooks/` until we decide they are experiment-specific.

Suggested first moves:

```text
notebooks/catalog_results.ipynb       -> experiments/notebooks/registry/catalog_results.ipynb
notebooks/ablations.ipynb             -> experiments/notebooks/planetoid/ablations.ipynb
notebooks/pubmed_results.ipynb        -> experiments/notebooks/planetoid/pubmed_results.ipynb
notebooks/communication_cost_analysis.ipynb -> experiments/notebooks/large/communication_cost_analysis.ipynb
```

Archive old/duplicated notebooks:

```text
notebooks/resulsts_report.ipynb       -> experiments/notebooks/archive/resulsts_report.ipynb
notebooks/test.ipynb                  -> experiments/notebooks/archive/test.ipynb
```

Tests:

```bash
python - <<'PY'
import json
from pathlib import Path
for p in Path("experiments/notebooks").rglob("*.ipynb"):
    json.loads(p.read_text())
print("experiment notebook JSON OK")
PY
```

Search for stale notebook paths:

```bash
rg "notebooks/catalog_results|notebooks/ablations|notebooks/pubmed_results|notebooks/communication_cost_analysis"
```

### Phase 5: Docs

Move broad reports into:

```text
docs/reports/
```

Keep experiment-specific protocols/status in:

```text
experiments/docs/
```

Tests:

```bash
rg "reports/|experiments/.*\\.md" README.md docs experiments notebooks
```

### Phase 6: Data

Move:

```text
data/           -> datasets/legacy_data/
local_datasets/ -> datasets/local/
```

Add temporary compatibility symlinks:

```text
data -> datasets/legacy_data
local_datasets -> datasets/local
```

Tests:

```bash
pytest -q tests/test_datasets.py
rg "data/|local_datasets" src tests experiments notebooks conf docs
```

### Phase 7: Remove Compatibility Reliance

Once scripts and notebooks are updated, search for old paths:

```bash
rg "conf/|results_summary|experiments/output|cora_results_test|citeseer_results_prelim|pubmed_results_prelim|local_datasets|data/|notebooks/catalog_results"
```

Update code to use stable helpers, ideally in:

```text
src/utils/project_paths.py
```

Final tests:

```bash
pytest -q
python -m py_compile $(find src experiments -name '*.py')
python experiments/build_structured_result_registry.py --clean \
  --dest experiments/results/registry/structured_sources
```

## Commit Strategy

Commit in small chunks:

```text
reorg: consolidate experiment configs
reorg: consolidate experiment results registry
reorg: move experiment scripts
reorg: move experiment notebooks
reorg: consolidate docs
reorg: consolidate dataset roots
fix: update path references after reorg
```

Before each commit:

```bash
git status --short
git diff --stat
pytest -q
```

Make sure big runtime result data remains ignored and unstaged.
