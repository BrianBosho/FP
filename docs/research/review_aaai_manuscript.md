# Technical review of the AAAI FedProp manuscript (2026-12-18)

Scope: the AAAI submission "FedProp: Federated Graph Neural Networks with Feature Propagation" (main text and appendices A–C). It is read against the current code (`main`, December 2026) and the corrected 3-seed all-node panel.

The code has moved on since this draft, so some points concern the draft's text and some concern the current code. Each item says which.

## 1. Issues that change the claims

### 1.1 The L=1 knowledge model differs between the paper and the code
- **Paper.** §4 and footnote 1 say that remote nodes are isolated leaves and that "no new remote structural information is exposed". Table 10 says structural disclosure is "None".
- **Current code.** The training path `partition_data → build_client_graphs → create_k_hop_subgraph` uses PyG `k_hop_subgraph`. This returns the induced subgraph on the 1-hop set, including the edges between two remote nodes. No later step removes them.
- **Size of the effect.** On Cora with a 10-client Dirichlet label split (my own split, not the repo's seeded one), remote–remote edges are 43% of each client's accessible edges at β=10000 and 39% at β=1. Remote nodes with more than one local neighbour are 20% and 24%.
- **Consequence.** Every augmented method (ZeroFill, ClientMean, FedProp, Full) uses this extra structure. It also explains why the residual in Figure 6 needs about 40 iterations: under the stated leaf model the solution is closed-form.
- **Decision needed.** Either implement the stated model (`remote_edges: leaf`) or state the induced-subgraph assumption and drop "structural disclosure: None". Recommended: run both, as an ablation that measures what remote structure is worth.

### 1.2 "Diff" is defined four different ways
| Where | Definition |
|---|---|
| Main text §4 | Heat kernel exp(−λL), via a truncated Taylor series |
| Appendix A.3 | Heat kernel e^{−τL} |
| Appendices C.4 / C.6 | Explicit-Euler step I − hL with h = 1. That equals the normalised adjacency without self-loops, i.e. essentially the Adj operator. |
| Code (`fedprop_diffusion_v1`) | (1−α)I + α·e^{−tL} |

### 1.3 Numbers that contradict each other
- **Figures vs tables.** Figures 3 and 4 look swapped with Tables 2 and 4. Non-IID Cora best FedProp is 0.808 in Fig. 3 but 0.757 in Table 2; FedProp-Zero is 0.687 vs 0.626.
- **Table 5.** The text says IID is β=1 and non-IID is β=10000, the reverse of Appendix C.2. The text quotes "0.800 ± 0.006", which is not in the table. FedProp rows are bold where FedGAT is higher. The baseline numbers are copied from the FedGAT paper (a different metric and different seeds).
- **Implausible spreads.** Table 4: Adj-PE Cora 0.738 ± 0.193 and Adj Pubmed 0.780 ± 0.000 over 10 seeds.
- **Beats the oracle.** Table 2: FedProp (Adj) on Pubmed non-IID (0.794) beats both FedProp-Full (0.786) and Centralised (0.785).
- **Settings disagree.**
  - Training is 600 epochs with patience 10 in Appendix C.3, but 200 epochs with patience 20 in the IEEE draft.
  - Appendix C.7 uses 10 seeds; the corrected panel uses 3.
- **Headline numbers.** The abstract's "17%" and "99.6% of centralised", and contribution 3's "97–99%", must be recomputed from the corrected panel.
- **The narrative is out of date.** The text says "Diffusion-PE is best". The corrected panel has Adj best in 22 of 25 cells and no PE.

## 2. Theory (Appendices A and B)

### 2.1 A cleaner, general convergence theorem
Take P symmetric, entrywise non-negative, with ρ(P) ≤ 1, where every connected component of the accessible graph contains a known node. Then boundary-reset propagation converges linearly at rate ρ(P_UU) < 1 to the unique minimiser of

E_P(X) = ½·tr(Xᵀ(I−P)X) with X_V fixed, namely X*_U = (I − P_UU)⁻¹ P_UV X_V.

- **Proof.** Use the Perron–Frobenius strict inequality for proper principal submatrices of an irreducible non-negative matrix. This replaces the informal "removing the all-ones direction" argument in A.3.
- **Corollaries:**
  - The Euler step and Adj minimise the classical Dirichlet energy (of L, or of the self-loop Laplacian).
  - The heat kernel minimises the energy with spectral filter 1 − e^{−τλ}. That is exact, not just "approaches as τ→0".
  - Lazy blends (1−h)I + hP have the same fixed point.
- **Numerical check (random 40-node graph).** The heat-kernel fixed point is at relative distance 0.36 from the L-minimiser, and matches the E_P minimiser to machine precision.
- **Positioning.** Rossi et al. (LoG 2022, Prop. 3.2) already prove the Adj case. Present this theorem as a generalisation and cite them.

### 2.2 The error bound (Appendix B) needs correcting
- **"Initial boundary bias" is identically zero.** X_V^{(0)} are the true known features. The fixed point also does not depend on the initial guess, so "mitigated by better initialisation (mean-centring)" is wrong; initialisation only affects the transient term.
- **The global case (B.2) is irrelevant.** It converges to the top-eigenvector projection, an over-smoothed constant, so it has nothing to do with the method.
- **Exact replacement.** Write r_U = ((I−P)X_true)_U. Then X*_U − X_U^true = −(I − P_UU)⁻¹ r_U, and

  ‖err‖ ≤ ‖r_U‖ / (1 − ρ(P_UU)).

  The error is the true features' unsmoothness at the missing nodes (a heterophily measure), scaled by how well those nodes are anchored to known nodes. Both quantities can be measured, and the bound predicts failure on heterophilous graphs.

### 2.3 Missing: a link from imputation to learning
FedGCN's Theorem 5.6 has a non-vanishing floor (λ/K)·η·‖I_local − I_glob‖², caused by missing cross-client information. FedProp's boundary-aggregation error ‖Â_VU(X̂_U − X_U)‖ can be bounded with 2.2 and compared with ZeroFill's ‖Â_VU X_U‖. The result is a homophily-type condition under which FedProp provably lowers the floor.

### 2.4 L=1 is closed-form
Under the stated leaf model, L_UU is diagonal, so the harmonic extension is a one-step, degree-weighted neighbour average.
- §4's claim that the inverse is "computationally expensive" does not hold at L=1.
- Most remote nodes have exactly one local neighbour, so their imputed feature is a scaled copy of that boundary node's own features.
- **Ablations needed:**
  - neighbour-mean fill (`known_neighbor_mean_augmented` already exists);
  - self-copy fill (new);
  - one-step adjacency (`one_step_adjacency_augmented` exists);
  - exact harmonic (`harmonic_exact_augmented` exists).

## 3. Experiments
- **Baselines.** Run under the same protocol:
  - neighbour-mean and self-copy fills;
  - FedGCN 2-hop;
  - FedSage+;
  - FedStruct (ICLR'25; closest assumptions);
  - one personalised method (FED-PUB, FedTAD or AdaFGL, via OpenFGL);
  - centralised training with the same seeds.
- **Metric.** Report both client-macro accuracy and global (micro) accuracy. In our seed-0 Cora β=1 run, the ZeroHop→Full gap is 12.6 points on client-macro accuracy but only 4.2 on global.
- **Seeds and splits.**
  - Use 10 seeds (Adj vs Diff differ by 1.4 points, within noise).
  - Add a METIS partition, which the installed PyG supports.
  - Add heterophilous graphs to test the failure regime predicted in 2.2.

## 4. Smaller issues
- Eq. (1) normalises with 1 + D_ii, but L is defined without self-loops.
- Table 6's "APPNP" row is a lazy random walk, not APPNP.
- "Inherently compatible with Differential Privacy" has no analysis behind it; soften it.
- Table 10's privacy column conflicts with 1.1.

## 5. Reproduction status on ecegpu (2026-12-18)
- CUDA environment built; tests pass (265/265).
- Corrected protocol, Cora β=1 seed 0 (client-macro accuracy):
  - ZeroHop 68.52; ZeroFill 72.55; ClientMean 75.38; Adj 77.63; Diff 76.44; Full 81.12.
  - All within about one standard deviation of the 3-seed report means.
- Each run takes 1–2 minutes on a T4.
