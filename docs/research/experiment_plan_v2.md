# FedProp v2 — experiment plan (draft, 2026-12-18)

**Status:** draft for discussion. Nothing in this plan has been launched.
**Sources:** `review_aaai_manuscript.md`, `lit_A_propagation_and_scale.md`, `lit_B_theory_roadmap.md`, `lit_C_tasks_and_settings.md`.

## 0. What the experiments must establish

The v2 claim is not "FedProp beats every federated GNN". It is:

> **Communication-free boundary (halo) imputation.** Using only what a client already holds (its own features and the edges to its remote neighbours), a closed-form or few-step harmonic fill recovers a predictable share of the information lost at partition boundaries. It does so at zero extra bytes, scales to graphs with millions of nodes, and the share it recovers is predicted by the theory (boundary fraction, anchoring, smoothness).

Every study below tests one part of that sentence. Each study states its hypothesis before it runs, and all studies share one code path, one results store and one W&B project.

## 1. Infrastructure

| Item | Decision |
|---|---|
| Code | FP `main`. Entry point `fedprop` / `src.fedgnn.simple_cli`; sweeps via `scripts/run_sweep.py`. |
| Configs | `configs/v2/<study>.yaml`. Each is a self-contained `sweep:` file, checked by `scripts/validate_revision_configs.py`. No legacy configs are reused. |
| Environment | `/sharedscratch/bkipkiru/envs/fedprop-cu121`. Datasets via `FEDPROP_DATASETS_DIR=/sharedscratch/bkipkiru/data/fedgnn-datasets`. |
| Results store | `/sharedscratch/bkipkiru/fedprop/v2/<study>/run_*/` (`result.json`, `metrics.csv`, `client_metrics.csv`, `config.yaml`). These files are the source of truth. |
| W&B | Project `fedprop-v2`; group = study ID; run name = condition ID; tags = dataset, partitioner, method. A new `scripts/wandb_sync.py` uploads each finished `result.json` and its per-round curve. Training never talks to W&B, so offline nodes, reruns and resumes are safe. Needs a one-time `wandb login` by the user. |
| Scheduling | Slurm on ecegpu: small-GPU nodes (L4, 2× T4 ×2). One sweep per job; `--keep-going` and resume are built in. Optionally register studies in rlab (`lab.toml` and `lab/studies/`) so they appear in cluster-ops `RUNS.md`, like the other projects. |
| Metrics recorded per run | Client-macro test accuracy and global (micro) test accuracy; balanced accuracy; lower-tail client accuracy; best round; bytes per round (model and features); propagation wall time; peak GPU memory; boundary statistics (fraction of nodes with remote neighbours, remote–remote edge count, mean anchoring). |
| Seeds | 10 for small graphs, 5 for arxiv-scale, 3 for products-scale. Paired seeds across methods, so the paired-difference tests already used in the report still apply. |

### Code additions (small and testable; each gets a unit test)
1. **`remote_edges: induced | leaf`.** The L=1 knowledge model. `leaf` drops remote–remote edges, matching the paper's stated privacy model. Today the code always behaves as `induced`.
2. **New fills:**
   - `self_copy_augmented`: each remote node gets its boundary node's own features.
   - `degree_only`: drop the cut edges but keep the true-degree normalisation.
   - `self_loop_reweight` and `anonymous_stub`: controls for degree and self-loop effects (Lit B).
   - `fedprop_rw`: random-walk (or global-degree) operator. The current symmetric operator scales imputations by about √(d_u/d_v).
   - Feature centring as an option.
   - Already present: `known_neighbor_mean`, `one_step_adjacency`, `harmonic_exact`.
3. **Partitioners:** `metis` (PyG METIS works in our environment), `louvain`, `random`, alongside the existing `dirichlet_label`.
4. **Datasets:** Reddit, Flickr, ogbn-products, roman-empire, amazon-ratings, tolokers. PyG and OGB loaders exist for all of them; Products and Arxiv are already wired in.
5. **Cost accounting:** propagation time and peak memory in `result.json`. Bytes are already recorded.
6. **Theory diagnostics** per client: ‖r_U‖, ρ(P_UU), the error bound vs the actual reconstruction error. Most of the plumbing exists in the reconstruction eval.

## 2. Studies

| ID | Question | Design | Runs (approx.) |
|---|---|---|---|
| **S0 Anchor** | Does the corrected panel reproduce with 10 seeds? | Cora, Citeseer, Pubmed; β ∈ {10000, 1}; L=1; GCN; the 6 canonical methods; 10 seeds | 360 |
| **S1 Mechanism** | Where does the gain at L=1 come from: real information, or degree and normalisation repair? Does propagation beat its closed form? | `remote_edges` ∈ {induced, leaf} × {zero_fill, degree_only, self_loop_reweight, anonymous_stub, self_copy, neighbour_mean, one_step, harmonic_exact, adj_sym (current), adj_rw (random-walk operator, see Lit B on normalisation), diff, full}, with and without feature centring; Cora, Citeseer, Pubmed; β=1; 10 seeds | ~1,400 |
| **S2 Boundary law (main figure)** | Is FedProp's recovered share predicted by boundary fraction and partitioner? | Partitioners {dirichlet β ∈ 0.1, 1, 100, 10000; metis; louvain; random} × K ∈ {5, 10, 20} × {zero_hop, zero_fill, fedprop, full}; Cora, Pubmed, arxiv; 5 seeds. Plot gain and remaining gap against boundary fraction. | ~1,260 |
| **S3 Scale and cost** | Does it hold at millions of nodes, and what does it cost? | arxiv, Reddit, Flickr, ogbn-products × {metis, dirichlet β=1} × K=10 × 4 methods; 3–5 seeds. Table of accuracy, propagation seconds, peak memory and bytes. | ~100 (larger runs) |
| **S4 Failure regime and theory check** | Does the bound predict when FedProp fails (heterophily)? | roman-empire, amazon-ratings, tolokers (and Actor) × β=1 × 6 methods × 5 seeds, plus per-client bound vs actual error | ~120 |
| **S5 Model-agnostic** | Does it work beyond GCN? | GAT and GraphSAGE on Cora, Pubmed, arxiv; 5–10 seeds | ~200 |
| **S6 Accuracy vs bytes (phase 2)** | Where does FedProp sit on the accuracy–communication frontier? | Same protocol, in both directions: our Dirichlet split, and FedLap's Louvain/Random 10/10/80 split. Baselines: FedLap/FedLap+ (NeurIPS'25, code public), FedStruct (ICLR'25), FedGCN 1/2-hop, FedSage+, FED-PUB. Possibly via OpenFGL or FedGraph. | phase 2 |
| **S7 New task pilot (phase 2)** | Does the idea carry over to another task? | Federated traffic forecasting: METR-LA / PEMS-BAY split by region, with boundary sensors imputed by harmonic fill vs dropping them vs exchanging them, on FedGTP's public code. Alternative: cross-client link prediction. | pilot |

### Budget
- Small-graph runs take 1–2 minutes each on a T4, including Ray start-up. Measured: 6 methods × 400 rounds in 9 min 47 s.
- S0, S1, S2, S4 and S5 together come to about 2,500 runs, roughly 60–80 GPU-hours. On the 5 small GPUs that is 1–2 days, with no H100/H200 time needed.
- S3 Products-scale runs need the L4 (24 GB) and 230 GB of host RAM per node, which is available.

## 3. Order of work
1. Code additions 1, 2, 5 and the W&B sync, with tests. Then S0 (it also validates the W&B pipeline).
2. S1 and S2: the mechanism and the main figure. These decide the framing.
3. S3 and S4: scale and the failure regime, in parallel with writing the theory section.
4. Phase 2: S6 baselines and the S7 pilot, if the earlier results support the v2 claim.

## 4. Decisions needed from the authors
- **L=1 knowledge model for the headline:** `leaf` (strict privacy, as written in the paper) or `induced` (current code). S1 reports both either way.
- **Paper scope:** one paper, or keep the April plan's split (main FedProp paper plus a propagator-analysis paper).
- **Phase-2 task:** traffic forecasting or link prediction.
- **W&B entity and project name**, and the `wandb login` on ecegpu.
