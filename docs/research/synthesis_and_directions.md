# FedProp v2 — synthesis and directions (2026-12-18)

This is the decision document. Details and references are in:
- `Lit A`: the feature-propagation lineage, halo imputation and scale;
- `Lit B`: the theory roadmap;
- `Lit C`: tasks and settings;
- the technical review of the AAAI manuscript;
- `Experiment plan v2`.

It builds on the April 2026 "Literature Synthesis and Borrowing Map". That map's core framing still holds: the contribution is accuracy recovered per byte, not state-of-the-art accuracy.

## 1. Is the contribution small?

**As written in the AAAI draft, yes.** Four reasons:
- **The core is borrowed.** It is Rossi et al.'s feature propagation (LoG 2022) applied to the missing cross-client neighbours of subgraph FL. The convergence theorem restates their Proposition 3.2, and the draft's error bound has a term that is identically zero (see the review).
- **The method is simpler than presented.** At L=1, under the paper's own leaf model, the "iterative propagation" is a closed-form one-step neighbour average. A reviewer who notices this will ask what is left.
- **The field has moved.** FedStruct (ICLR 2025) and FedLap/FedLap+ (NeurIPS 2025) make the same assumption (clients know their cross-client edges). They report 80–82 on Cora and about 68 on ogbn-arxiv with 10 clients, using one encrypted setup exchange (FedLap+) or structure features. Neither imputes features or cites feature propagation, but both are now required baselines.
- **The numbers in the draft are internally inconsistent** and are superseded by the corrected panel. That panel has Adj best and no positional encodings.

**Can it become significant? Yes, with a sharper claim, predictive theory and evidence at scale.** Neither literature search found any method that imputes cross-partition (halo) features with zero communication. That holds for subgraph FL (FedSage+, FedDEP, FedGCN, FedGAT, FedCog, FedStruct, FedLap and OpES all communicate or learn an imputer). It also holds for partition-parallel GNN training, which samples halos (BNS-GCN), uses stale copies (PipeGCN, SANCUS, DIGEST), delays them (DistGNN), drops and corrects them (LLCG), or avoids them by repartitioning (CoFree-GNN). The niche is open. It has to be claimed with more than "FP plus FedAvg".

## 2. The sharper claim

> **Communication-free halo imputation.** Wherever a graph is split and cross-partition features are missing (federated clients, or workers in partition-parallel training), each partition can fill its halo from what it already holds, at zero extra bytes. The fill is the harmonic extension of an operator P, which is closed-form at L=1. The share of lost accuracy it recovers is *predicted* by three measurable quantities: the boundary fraction, how well the halo is anchored to known nodes, and the smoothness or homophily of the features.

This turns FedProp from "a method" into "the zero-byte endpoint of the accuracy–communication frontier, with a law that says when it is enough". That is a stronger and more defensible contribution than any single accuracy number.

## 3. Theory: what to prove (from Lit B; to be verified)

| # | Result | Status | Why it matters |
|---|---|---|---|
| T0 | **Unified fixed point.** Boundary-reset propagation with symmetric non-negative P (ρ ≤ 1, every component anchored) converges at rate ρ(P_UU) to the minimiser of ½·tr(Xᵀ(I−P)X). | Verified numerically (heat-kernel case 36% off the L-minimiser; exact for the E_P minimiser) | Fixes the draft. Generalises Rossi Prop. 3.2 (cite it; don't copy its index typo). |
| **T1** | **Boundary-node SNR under a contextual SBM.** The exact class signal, noise and mean shift of the aggregated feature at a boundary node, for zero-fill, FedProp and true features. In the large-degree random-partition limit, FedProp's SNR gain over zero-fill is (1 + (K−1)Γ)², with Γ = (p−q)/(p+q). | Derived in Lit B; a small simulation agrees within about 20% (finite-degree corrections). **Needs a careful re-derivation.** | The headline theorem. It predicts the gain (homophily), the failure under mild heterophily (−2/(K−1) < Γ < 0, observed in simulation), and why FedProp can exceed true 1-hop features (imputed neighbours are denoised 2-hop averages). No prior CSBM analysis of imputed cross-client neighbours was found. |
| T2 | **Two-sided imputation-error bound.** Excess energy (a Schur-complement form) over anchoring λ_min(Q_UU). Equivalently, an exact identity: error = −(I−P_UU)⁻¹·r_U. | Exact identity verified; the bound is checked numerically | Measurable per client. It predicts where reconstruction fails and links to the heterophily study. |
| T4 | **FedAvg error floor.** FedProp's floor ≤ 2κ², with κ = feature-Lipschitz constant × the T2 error (LLCG form). | Proof sketch | Links imputation quality to federated convergence. Note: FedGCN's Theorem 5.6 floor is heuristic and η-scaled; don't adopt it as a rigorous bound. Upper bounds don't separate methods; T1 (or a linear-GCN result, T6) gives the separation. |
| T5 | **Privacy.** No channel beyond FedAvg on the client-visible graph. | Simple | State the cross-edge-knowledge assumption (shared with FedGCN and FedStruct) and the node-level DP caveat: a node's influence reaches 3 hops instead of 2. |

Two theory-driven fixes to the method itself:
- **Normalisation.** The code's symmetric operator uses client-subgraph degrees. That scales a remote node's imputation by about √(d_u/d_v), so imputations shrink at high-degree boundary nodes, and the affine equivariance that removes zero-fill's mean shift is lost. Use the random-walk operator (an exact neighbour mean) or global degrees. This is a cheap fix that is likely to raise accuracy; S1 tests it.
- **Feature centring.** Zero-fill's penalty grows with the feature mean. Bag-of-words features are non-negative, so it is large on Planetoid graphs. Report results with and without centring.

## 4. Developing the idea further (method directions)

Ranked by value for the paper versus effort:

1. **A communication-budget family with FedProp as the zero-byte endpoint (high value, moderate effort).** Add optional tiny exchanges: each remote node's true degree (one scalar); class-conditional or cluster means per client (C × d floats); a low-rank sketch of the boundary features. Then trace accuracy against bytes, from 0 up to FedGCN's full exchange and FedLap's one-time setup. That makes the comparison with FedLap, FedStruct and FedGCN a frontier, not a single point.
2. **Layer-wise halo imputation (high value, moderate effort).** Impute hidden representations of remote nodes at each GNN layer, not just the input features. This uses the current global model locally at each round, so it is still zero communication. It is the communication-free analogue of stale-embedding caches (PipeGCN, SANCUS) and the natural bridge to partition-parallel training.
3. **Trust-weighted aggregation (medium value, low effort).** Down-weight imputed edges in proportion to a per-node error proxy (local roughness over anchoring, from T2), so the GNN relies less on poorly anchored halo nodes. This guards the heterophily failure regime.
4. **Operator choice per client by validation (low effort).** Choose among {rw, sym, heat} on each client's validation split.
5. **Out of scope for this paper:** learned imputers (FedSage+ territory) and the full operator zoo. The operator zoo belongs to the April plan's second, propagator-analysis paper.

## 5. Evidence needed

- **Scale.** ogbn-products (2.45M nodes, 62M edges; fits our L4 with 24 GB), Reddit (233K nodes, 114M edges) and Flickr or Yelp, alongside Cora, Citeseer, Pubmed and arxiv. FP itself ran Products in about 10 s, so cost is not a barrier. papers100M is a stretch goal (57 GB of features; CPU streaming).
- **The boundary law (main figure).** Partitioners METIS, Louvain, random and Dirichlet with β ∈ {0.1, 1, 100, 10000}, with K ∈ {5, 10, 20}. Plot FedProp's gain over dropping halos, and its remaining gap to full exchange, against the boundary fraction.
  - Expect small gains on METIS: BNS-GCN reports that dropping all halos costs under 0.5 points there, but about 3.7 on a random partition of Reddit.
  - The law, not a single winning number, is the result.
- **Failure regime.** roman-empire, amazon-ratings and tolokers. Report the failure predicted by T1 and T2.
- **Mechanism.** Strict-leaf vs induced remote structure; self-copy, neighbour-mean, degree-only and self-loop-reweighting fills; anonymous stubs (no remote identities). This shows what FedProp adds beyond repairing degrees.
- **Frontier.** Accuracy against log-bytes versus FedLap/FedLap+ (code public), FedStruct, FedGCN 1/2-hop, FedSage+ and FED-PUB, under both our Dirichlet protocol and FedLap's Louvain/Random 10/10/80 protocol.
- **Reporting.** Client-macro and global accuracy, 10 seeds for small graphs, paired tests, cost (seconds, memory, bytes).

## 6. Beyond node classification (Lit C)

1. **Federated traffic forecasting (recommended second task).** The field's central problem is the missing dependency between neighbouring regions' sensors, and current methods pay communication for it: FedGTP and FedSTGD (per-round aggregates), FedeRICo (per-batch boundary messages, Sept 2026), CNFGNN (split learning). Datasets: METR-LA, PEMS-BAY, PEMS03/04/07/08; FedGTP code is public. Main novelty risk: FedHINT (AAAI 2026) builds proxy nodes from local data only, but does not use the boundary edges. A second framing is federated kriging (no paper found).
2. **Partition-parallel training and inference at scale.** The same mechanism framed for distributed GNN training. Compare with dropping halos (LLCG), CoFree-GNN's node duplication and stale caches.
3. **Cross-client link prediction.** No established protocol: FED-PUB's link prediction stays within clients. Higher effort, since a protocol must be defined.
4. **Skip:** knowledge-graph FL, graph-level FL (no cross-client edges) and vertical FL.

## 7. Recommended paper shape

**One strong TMLR revision**, titled roughly "Communication-free halo imputation for partitioned graph learning":
- method (rw-harmonic fill, closed-form at L=1, layer-wise variant);
- theory (T0, T1, T2, T4, T5);
- evidence (S0–S5 plus the frontier, S6);
- one additional task (traffic forecasting) as a short section, or a pilot in the appendix.

The operator zoo goes to the separate propagator paper, as the April map suggested.

## 8. Decisions for the authors
1. The L=1 knowledge model for the headline: strict leaf (as the paper states) or induced (current code). S1 reports both either way.
2. Whether to adopt the reframing in §2 and the paper shape in §7.
3. Whether to include the second task (traffic forecasting) in this paper or keep it for the next one.
4. W&B: run `wandb login` on ecegpu and choose the entity and project name (proposed: `fedprop-v2`).
