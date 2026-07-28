## Reports (curated artifacts)

This folder is for **intentional, curated** outputs you want to version control:

- Paper-ready figures (e.g., `figures/*.png`, `figures/*.pdf`)
- Final tables (e.g., `tables/*.csv`)
- Notes describing how a figure/table was produced

### What does NOT belong here

Generated run outputs should go under `runs/` (gitignored), including:

- Experiment logs / raw result dumps
- Intermediate plots
- Per-run CSVs/JSONs
- W&B artifacts

### Suggested structure

- `reports/figures/`
- `reports/tables/`
- `reports/notes/`

### Current corrected result snapshot

- `CORRECTED_ALL_NODES_3SEED_RESULTS_REPORT.md` is the curated codebase copy of
  the completed ownership-first `all_nodes` three-seed GCN/GAT results. The
  reproducible generator, machine-readable aggregates, manifest, and
  manuscript-ready CSV/Markdown/LaTeX tables live in the untracked paper vault
  under `experiments/results/corrected_all_nodes_3seed/`.
