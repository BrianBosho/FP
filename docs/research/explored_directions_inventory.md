# FedProp: directions already explored (inventory, 2026-12-18)

This inventory comes from three searches of the existing material:
- the personal-Drive FedProp folder (`ResearchHub/fedprop`);
- the CMU Drive notes: the manuscript, the FGML notebooks, plans, meetings and the lab publications sheet;
- the FP code, all 339 commits and branches, and the 2024 prototype.

It lists what you already tried or planned, how far each got, and what it means for v2. The new ideas are in *FedProp top ideas for extension*.

Status key: **R** = run, with results · **I** = implemented, no results · **P** = planned or designed · **D** = idea or discussion only.

## 1. Propagation operators: the most developed direction
- **R.** Seven operators were compared: normalised adjacency, random walk, Taylor diffusion, Chebyshev, exact heat kernel, APPNP/PPR and PPR-RW. The campaign was 518 clean runs and 1,620 intrinsic JSONs. Sources: *Propagator Evaluation — Full Results Report*; `experiments/legacy/propagator_eval/RESULTS_REPORT.md`, `V2.md`.
  - Share of the zero-hop→full gap closed: Chebyshev 0.736 on average, Adj 0.715, RW 0.714, APPNP 0.695, Diff 0.643. Cora GCN β=1 0.92, Pubmed 0.97.
  - **Intrinsic reconstruction error does not predict downstream rank.** APPNP is first on MSE and fourth downstream.
  - arXiv (intrinsic only): RW reconstructs best (recovery 0.79), but takes about 2,500 s against APPNP's 38 s.
- **P.** A separate paper, *Role of Propagation Operators in Communication-Free Subgraph FL*, targeting a CIKM short (lab publications sheet). Its revision plan is empty.
- **D.** Learnable or adaptive operators; an operator-selection heuristic; "any operator with spectral radius < 1".
- **Correction.** The propagator docs call D⁻¹A a baseline with "a different, non-Dirichlet fixed point". With boundary reset it converges to the harmonic extension. At L=1 under the leaf model that is the exact owned-neighbour mean (tested in `tests/test_v2_controls.py`).

## 2. What the imputed features actually recover
- **R.** Intrinsic reconstruction study (`docs/reports/RECONSTRUCTION_COMPREHENSIVE_REPORT.md`):
  - Cora diffusion recovers 12.5% of the active signal and adds 13.0% leakage, so net recovery is −0.5%.
  - Pubmed net recovery is +9.6%.
  - On arXiv, simple mean baselines beat FP on squared error.
- **Implication.** FedProp lifts accuracy by about 10 points (client-macro) on Cora while reconstructing the features no better than zero. Its value is task-relevant signal, not feature recovery. The supervisor meeting of 9 Oct 2026 linked a "missing inputs / task-aware imputation" paper; this is the same thread.

## 3. Depth, structure knowledge, positional encodings
- **R.** L=2: Cora 0.68 → 0.80 (L1) / 0.81 (L2) in the manuscript; corrected panel Cora L2-GAT 80.1 (zero-hop 67.9, full 82.5). An internal reviewer suggested studying the trade-off between reconstruction error and receptive field over L for a journal version.
- **R.** Random-feature-propagation positional encodings: small or no effect (Pubmed GCN 0.751 vs 0.757). Never run on Pubmed or arXiv.
- **I.** Multiscale fusion (T = 5, 20, 50), diameter-adaptive diffusion time, initialisation strategies, a residual/energy "FP conscience" diagnostic. A1 diagnostics were run (48 runs).
- **I (never run).** A structural-consistency regulariser λ‖h₁ − X_fp‖² (`struct_reg_lambda`), with a known shape bug under GAT.
- **D.** Graphs whose cross-client structure is unknown (poster), weaker structural priors, and the concern that L=2 leaks server topology (ICC review).

## 4. Data, scale, regimes
- **R.** ogbn-arxiv: FedProp above full at L1 β=1 (70.5 vs 70.0), the "beats the oracle" observation.
- **R, negative.** Amazon Computers (GCN non-IID): diffusion 0.68 vs zero-hop 0.847. On Photo, zero-hop ≈ full, so there is no headroom. **This must be explained before anything is published.**
- **R.** Heterophily:
  - Texas: Adj +4.3 pp over zero-hop.
  - Wisconsin: Adj −3.1 pp.
  - In the pre-correction runs, full is *worse* than zero-hop on Texas (64.3 vs 75.8) and Roman-empire (36.1 vs 55.7).
  - Minesweeper sits at its majority-class rate.
- **R.** Client-count scaling K = 1–20 on Cora; β sweeps.
- **I, not run.** ogbn-products with GraphSAGE; FacebookPagePage loader; MixHop synthetic-homophily loader (stub).

## 5. Theory
- **R, drafted.** Convergence and a three-part error bound (manuscript appendix; *Convergence of the Propagation Algorithm*, which extends it to any operator S). The 2026-12 review found the "boundary bias" term is identically zero, and that the heat-kernel version does not minimise the Dirichlet energy.
- **D.** Convergence of GNN training under imputed features (ICC reviewer); "Dirichlet-constrained" propagation; a "data-processing limit" on what imputation can add (internal reviewer).

## 6. Federated-learning side
- **D.** FedProx-style or personalised aggregation, and personalised propagation.
- **D.** Label propagation: one notebook (Feb 2025); the module was never built.
- **D.** "More training labels vs missing neighbour information"; generalising to newly joining clients (ICC reviewer).
- **D.** DP, homomorphic-encryption and SecAgg integration (AAAI reviewer 2; discussion only).
- **R.** Communication accounting and comm-vs-accuracy figures. The FedGCN/FedGAT numbers there are copied from those papers, not run in our code. The old `feature_payload_bytes_per_round` field is the size of the clients' local tensors, not communication.
- **P.** Baselines FedSage+, FedDEP, FedCog, FedStruct and AdaFGL, and OpenFGL benchmarking (stub only).

## 7. Beyond node classification
- **D only.** The manuscript's future work names link prediction and graph classification, plus dynamic and multi-type graphs (MLSys draft). The introduction motivates with fraud rings across banks and regional recommender graphs. EXPERIMENT_PROTOCOL's scope freeze explicitly excluded link prediction and graph classification.
- Nothing beyond node classification was ever implemented.

## 8. Venue history
- AAAI: rejected (5/4/3).
- ICC: reviewed; one reviewer rated novelty "minor variations".
- Later candidates: TheWebConf, PETS, ICMLCN, FL@NeurIPS.
- Now: TMLR, plus a CIKM short for the operator study.

## What this means for v2
1. Almost everything you explored deepens one axis: operators, depth, encodings, datasets for node classification. Reviewers read that axis as "minor variations". Adding more of it won't change the verdict.
2. Two existing findings are the most valuable material we have:
   - (a) imputation helps the task while barely reconstructing the features, and intrinsic error doesn't predict accuracy;
   - (b) the failure regimes: heterophily, the Amazon negative, and full being worse than zero-hop.

   Both point to a theory of *what kind* of neighbour information a model needs, and *when* filling it in helps or hurts. That is a stronger contribution than a better imputer.
3. The operator study already has results and suits a short paper. Keep it separate, and fix the RW fixed-point statement first.
4. Drop or park: positional encodings (no gain), the structural regulariser (never run), multiscale/adaptive-t (no results), and graph classification (the core idea has nothing to fill when each client holds whole graphs).
