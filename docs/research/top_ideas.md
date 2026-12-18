# FedProp — top core ideas for extending the work (2026-12-18)

**Question.** Can the core idea, filling in missing neighbour information with minimal computation and zero communication, go beyond "feature propagation for node classification in subgraph FL"?

**Basis.** Lit A, Lit B, Lit C, the technical review, and the earlier documents now collected in `ResearchHub/fedprop` (the operator study, the reformulated methodology, the propagator-paper proposal).

**Novelty status.** "No prior found" means the searches came back negative. That supports the claim but does not prove it.

## The core idea, stated generally

When a graph is split, every part is missing what lies across its boundary: neighbour features, hidden states, time series, or edge endpoints. A part can **fill its boundary from what it already holds**, by harmonic extension over the edges it knows. It needs no learned imputer, adds no bytes on the wire, and is closed-form when the boundary is one hop. The open questions are where this pays off, by how much, and why. Each idea below applies that primitive to a different "what is missing".

## Idea 1 (core of the paper): communication-free halo imputation for any partitioned graph learning
- **What.** One primitive for two settings that share the same problem:
  - subgraph federated learning (privacy is the reason features are missing);
  - partition-parallel GNN training (communication cost is the reason).
- **Why it's new.** Distributed GNN training samples halo nodes (BNS-GCN), uses stale copies (PipeGCN, SANCUS, DIGEST), delays them (DistGNN), drops them and corrects (LLCG), or avoids them by repartitioning (CoFree-GNN). None of these fills them by propagation (Lit A). In subgraph FL, every rival communicates or learns an imputer: FedGCN, FedSage+, FedDEP, FedStruct, FedLap (NeurIPS'25, a one-time encrypted exchange).
- **Evidence.**
  - A "boundary law": recovered accuracy against boundary fraction, across METIS, Louvain, random and Dirichlet partitions.
  - Scale to ogbn-products and Reddit.
  - Bytes saved compared with halo exchange.
- **Risk.** On METIS partitions, dropping halos costs little (BNS-GCN reports under 0.5 points). The law, not a single number, must carry the claim.

## Idea 2 (method upgrade): layer-wise / embedding halo propagation
- **What.** Each round, every client runs the current global model locally and propagates hidden representations into its halo nodes at each layer, not just the raw input features.
- **Why it helps.**
  - Hidden states are more class-aligned (smoother) than raw bag-of-words features, so harmonic extension is more accurate. In T1 the SNR uses the embedding's homophily, not the raw features'.
  - It is the zero-communication analogue of stale-embedding caches, which ties Idea 1 to the distributed-training literature.
  - It works with deeper GNNs and GAT, where attention needs neighbour states.
- **Cost.** One sparse matrix product per layer per round; still zero bytes.
- **Status.** No prior found for propagation-filled halo embeddings.

## Idea 3 (theory as a contribution): when does boundary filling help?
- **What.** A contextual-SBM theorem for boundary nodes. FedProp's SNR gain over zero-fill is about (1 + (K−1)Γ)², where Γ is a homophily measure.
  - It predicts the gain under homophily.
  - It predicts a failure window under mild heterophily, which a small simulation reproduces.
  - It explains why FedProp can beat true 1-hop features: imputed neighbours act as denoised 2-hop averages.
- **Supporting results.** A per-client error bound (local roughness over anchoring) and a FedAvg error floor.
- **Fixes it prescribes.** The random-walk (or global-degree) operator, because the current symmetric operator shrinks imputations; feature centring; trust-weighting of poorly anchored halo nodes.
- **Status.** No prior CSBM analysis of imputed cross-client neighbours found. **Needs a careful re-derivation before we claim it.**

## Idea 4 (best new task): federated spatio-temporal forecasting and kriging
- **What.** Traffic or sensor networks split by region (agencies or cities). Each region knows which of its sensors border the other regions on the road graph, but not those sensors' readings.
  - Fill the boundary sensors' time series by harmonic extension over space at each time step, optionally with temporal smoothing, then train a local spatio-temporal GNN with FedAvg.
  - Kriging (unobserved sensors) is the same operation.
- **Why it fits.** The field's central problem is exactly the "missing inter-client dependency", and current methods pay for it (Lit C):
  - per-round aggregates (FedGTP, FedSTGD);
  - per-batch boundary messages (FedeRICo, 2026);
  - split learning (CNFGNN, hundreds of GB of traffic).
- **Data and code.**
  - METR-LA (already on your personal Drive), PEMS-BAY, PEMS03/04/07/08.
  - FedGTP's code is public.
- **Risk.** FedHINT (AAAI 2026) builds proxy nodes from local data only, but does not use the boundary edges. Must be compared and distinguished. No federated-kriging paper found.

## Idea 5 (high-impact application): cross-institution edge tasks, e.g. anti-money-laundering across banks
- **What.** A bank sees every transaction between its own accounts and other banks' accounts (the cross edges), but none of the other banks' account features. That is exactly FedProp's assumption, in a domain where the assumption is obviously realistic.
  - Task: edge classification (illicit transactions) and cross-client link prediction.
  - FedProp fills in the features of the counterparty accounts, so a bank can score cross-bank edges without any exchange.
- **Data.**
  - IBM AMLworld synthetic datasets (NeurIPS 2023 Datasets track; each account has a bank ID, giving a natural partition).
  - Elliptic, with an artificial partition.
- **Why new.** No established protocol exists for cross-client link prediction in subgraph FL; FED-PUB's link task stays inside each client (Lit C). Defining the protocol is itself a contribution.
- **Effort.** Higher, because the protocol must be designed. Good as a second paper or a strong application section.

## Idea 6 (positioning): the accuracy–communication–privacy frontier
- **What.** Make FedProp the zero-byte endpoint of a family that spends small, optional budgets:
  - one scalar per remote node (its true degree, which also fixes the normalisation);
  - class-conditional or cluster means per client;
  - a low-rank or DP-noised sketch of the boundary features.
- **Result.** A frontier from 0 bytes up to FedLap's one-time setup and FedGCN's full exchange, where each competitor becomes a point on our curve.
- **Why.** Reviewers previously judged FedProp on accuracy alone. A frontier moves the comparison onto our ground: accuracy per byte, with a privacy guarantee on whatever is shared.

## Idea 7 (side study): the privacy flip side
The same harmonic extension tells a client how well it could *reconstruct* its neighbours' private features from the boundary edges it already knows. Measuring this gives a privacy audit for the common "clients know their cross-client edges" assumption, which FedGCN, FedStruct, FedLap and FedProp all make. It is a short paper or an appendix, and it strengthens the honesty of the privacy section.

## Recommendation
- **This paper (TMLR revision):**
  - Ideas 1 and 3 as the spine: the primitive, the boundary law and the theory.
  - Idea 2 as the method upgrade, if S1 and S2 show it helps.
  - Idea 6 for positioning.
  - Idea 4 as the second task: METR-LA and PEMS-BAY, with public code.
- **Next papers:**
  - Idea 5 (AML / cross-client edge tasks).
  - The propagation-operator study from the April plan, now motivated by Idea 3's operator findings.
  - Idea 7 as a short privacy note.

## First concrete steps (small, cheap, and they decide the framing)
1. S0 anchor, 10 seeds; also the first W&B runs in `bosho/fedprop-v2`.
2. S1 mechanism: leaf vs induced, self-copy, neighbour-mean, rw vs sym operator. This tells us what FedProp really adds.
3. S2 boundary law on Cora, Pubmed and arxiv across partitioners.
4. Prototype Idea 2 (layer-wise halo propagation) on Cora and arxiv.
5. A pilot of Idea 4: METR-LA split into 4–8 regions, comparing harmonic boundary fill, dropping the boundary, and the full-exchange oracle.
