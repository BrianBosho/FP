# Literature review A: the feature-propagation lineage, cheap propagation at scale, halo approximation, and federated neighbour filling

Date: 2026-12-18. Scope: positioning FedProp (zero-communication imputation of remote 1-hop features in subgraph FL by boundary-reset feature propagation, then a GCN or GAT trained with FedAvg).

**Evidence marks.**
- **[V]** I read it in the primary source during this review: the paper text, the arXiv abstract page, the proceedings page, or a verbatim abstract quote.
- **[I]** Inferred, or from memory. Check before citing.

Numbers without a mark are my own arithmetic.

**Search policy.** Searches used topic and method names only. Section 6 lists the queries behind the novelty verdict.

---

## 0. Executive summary

1. **FP is a 2022 baseline that later work keeps beating, but only on small graphs.** Feature Propagation (FP; LoG 2022) is the harmonic extension of known features, i.e. Dirichlet-energy minimisation [V]. It reached ogbn-products (2.45M nodes) in about 10 s on one GPU [V]. Its stated limits are homophily, channel independence, and a single node and edge type [V]. The 2023–2026 follow-ups target extreme missing rates, heterophily, over-smoothing, and graph-structured missingness:
   - PCFI (ICLR 2023)
   - FSD-CAP (2026)
   - DART (SIGIR 2026)
   - APP (IEEE, 2026)
   - GAMM (IDA 2026)
   - "When Missingness Follows the Graph" (Oct 2026)

   Almost all are evaluated on graphs no larger than ogbn-arxiv. None is federated or distributed.
2. **The 2026 paper "When Missingness Follows the Graph" bears directly on FedProp's theory** (arXiv 2610.18113) [V]. It proves that the FP solution map B = (I − Â_MM)⁻¹Â_MO has rank at most the size of the observed boundary, a "boundary bottleneck". FedProp's remote set U_k is a compact missing region by construction, so the result applies directly, and it should be cited and extended.
3. **The distributed-training literature has studied "what to do with halo features" thoroughly.** The known options:
   - sample them (BNS-GCN)
   - use stale copies (PipeGCN, SANCUS, DIGEST)
   - delay them (DistGNN)
   - drop them and correct at the server (LLCG)
   - change the partitioner (CoFree-GNN vertex cut)
   - exchange gradients only (Grappa, 2026)

   No paper I found imputes halo features by propagating from local nodes. That gap is real and is FedProp's best framing.
4. **There is a serious threat in that literature.** BNS-GCN reports that dropping all boundary nodes (p=0) on METIS partitions loses only 0.1–0.5 points on Reddit, ogbn-products and Yelp [V]. With random partitions, Reddit falls from 97.11 to 93.37 [V]. FedProp's headroom therefore depends heavily on the partitioner and the cut ratio. The paper must show its gain as a function of boundary fraction, not just at one β.
5. **No federated GNN paper does zero-communication, propagation-based imputation of remote neighbours.** I checked FedSage+, FedDEP, FedGCN, FedStruct, FedCog, FedGAT, OpES/OptimES, SpreadFGL, FedLoG, FedGrAINS, FMVC-IAI, PRISM and the surveys. Every neighbour-filling method communicates something (gradients, encrypted aggregates, embeddings, or a server-side topology), or else drops edges. FedGCN's own Cora β=1, 10-client numbers [V] frame the trade-off:
   - 0-hop (no communication): 65.0
   - 1-hop (one encrypted pre-training round): 81.0
   - centralised: 80.7
   - FedProp (your result): 77.8

   FedProp is a point on the accuracy–communication Pareto front. It is not a new state of the art in accuracy.
6. **Verdict.** "FP applied in FL" alone is incremental. A defensible and significant paper needs four things:
   - (a) the framing "communication-free halo imputation", covering both subgraph FL and partition-parallel training;
   - (b) theory: a Kron-reduction / Schur-complement view, an imputation-error bound driven by local unsmoothness and anchoring, and the rank/boundary bottleneck;
   - (c) a Pareto analysis in bytes against FedGCN-1hop, FedSage+, BNS-GCN-p, and stale or historical embeddings;
   - (d) scale and breadth: ogbn-products, Reddit, Yelp or Flickr, and 2–3 heterophilous graphs, across METIS, Louvain, random and label-Dirichlet partitioners.

---

## 1. Missing-feature imputation on graphs (2020–2026)

### 1.1 Summary table

| Method | Venue, year | Key idea | Largest graph evaluated | Cost | Known failure modes |
|---|---|---|---|---|---|
| **SAT** (Structure-Attribute Transformer) | IEEE TPAMI 44(2), 2022; arXiv 2011.01623 [V] | Distribution matching between structure and attribute latents; adds a node-attribute completion task [V] | Seven "real-world datasets" [V], all small, Cora/Citeseer scale [I] | Adversarial training of an autoencoder per graph; heavy [I] | Does not scale. Not tested at missing rates above 90% (as noted by FP) [V] |
| **GCNmf** | Future Gener. Comput. Syst. 117, 2021; arXiv 2007.04583 [V] | GMM over missing entries; expected first-layer activation computed analytically, end-to-end [V] | 4 benchmark graphs [V] (Cora, Citeseer, AmaPhoto, AmaComp [I]) | Same order as GCN [V]. In practice runs out of memory on ogbn-arxiv and ogbn-products [V, per FP Tab./Fig. 4] | Out of memory at scale; weak at very high missing rates [V, FP] |
| **PaGNN** (partial graph NN) | 2020/21 [I] | Partial message passing over observed entries [I] | — | Out of memory on ogbn-products [V, FP] | Scale |
| **FP** (Feature Propagation) | LoG 2022, PMLR 198:11:1–16 [V]; arXiv 2111.12128 | Minimise Dirichlet energy with known features fixed. Iterate X ← ÃX, then reset known rows; 40 iterations [V]. Closed form x_u = −Δ_uu⁻¹Δ_uk x_k; Prop. 3.1 (sub-Laplacian invertible) and Prop. 3.2 (convergence of the reset iteration) [V] | ogbn-products, 2,449,029 nodes / 123,718,280 directed edges [V] | About 0.6 s on Computers, 0.8 s on ogbn-arxiv, 10.5 s on ogbn-products on one GPU [V] | Designed for homophily: near zero-fill at zero homophily [V]. Channels are independent [V]. One node and edge type only [V]. Low-pass effect strengthens as the missing rate grows [V] |
| **ITR** (Initializing Then Refining) | IJCAI 2022, pp. 3494–3500 [V] | Structure embeddings give the initial guess for missing attributes, then refinement with an affinity matrix updated from sample correlations [V] | Cora, Citeseer, Amazon-Photo, Amazon-Computers [V] | Dense affinity matrices, O(n²) [I] | Scale. Extended as RITR, arXiv 2302.07524 [V] |
| **SVGA** (structured variational graph autoencoder) | KDD 2022 [I] | Gaussian Markov random field prior plus a VAE for feature estimation [I] | Small or medium [I] | — | — |
| **PCFI** (pseudo-confidence feature imputation) | ICLR 2023 [V, search abstract]; arXiv 2305.16618 | Each node/channel gets a pseudo-confidence from its shortest-path distance to the nearest known node. Confidence-weighted channel-wise inter-node diffusion, plus node-wise inter-channel propagation [V] | Up to ogbn-arxiv [I]. Tests node classification and link prediction at a 99.5% missing rate [V] | FP plus an all-sources shortest-path computation [I] | Still built on homophily [I] |
| **GRAFENNE** | ICML 2023, PMLR 202 [V]; arXiv 2306.03447 | "Allotropic" bipartite node–feature encoding; no imputation at all; inductive to new features [V] | Homophilous and heterophilous benchmarks of small to medium size [V/I] | The bipartite graph grows with node×feature nonzeros [I] | — |
| **SGHFP** | arXiv 2302.08250 [V] | Self-supervised hypergraph FP. Names a learnable general diffusion as an open problem [V] | Small [I] | — | — |
| **MFP** (multi-view FP) | arXiv 2510.11347, 2025 [V] | Splits features into Gaussian-noised views, propagates each, aggregates; a privacy angle [V] | Not stated in the abstract [V] | k × FP | Not federated [V] |
| **DART** | SIGIR 2026 (accepted) [V]; arXiv 2512.06356 | Names FP's "structural overfitting": it fails on disjoint components, over-smooths, and shifts under inductive structure change. Adds global structural augmentation, a masked-autoencoder rectifier and test-time projection [V] | Six public datasets plus a new "Sailing" dataset with natural missingness [V] | Trains an MAE | — |
| **FSD-CAP** | arXiv 2601.18938, Jan 2026; venue not listed [V] | Fractional diffusion operator with graph-distance-guided subgraph expansion, then class-aware propagation using pseudo-labels and neighbourhood entropy [V] | "Five benchmarks" plus "large-scale and heterophily datasets" (unnamed in the abstract) [V] | No cost claims in the abstract [V] | — |
| **GAMM** (taxonomy of graph-attribute missing mechanisms) | IDA 2026 (LNCS) [V]; arXiv 2602.08407 | Missingness linked to attributes and to structure. State-of-the-art imputers "significantly struggle" under graph-aware masks [V] | Not given on the abstract page [V] | — | Shows the uniform-MCAR evaluation is optimistic [V] |
| **APP** (prototype-guided personalised propagation) | IEEE journal, 2026 (PubMed 41979975) [V/I] | "Heterophily-missing coupling". Prototype rectification, then Dirichlet-energy minimisation over the real graph plus prototype-aligned virtual edges [V] | — | Clustering plus propagation | — |
| **"When Missingness Follows the Graph"** (PEMix) | arXiv 2610.18113, Oct 2026; no venue [V] | Graph-structured mask dependence; Recursive-Transmission masks grow compact missing regions [V]. **Prop. 2:** if ρ(Â_MM) < 1, FP converges to x̂_M = B·x_O with B = (I − Â_MM)⁻¹Â_MO and rank(B) ≤ the size of the observed boundary of the missing region [V] | TADPOLE, PEMS-BAY, METR-LA, AQI, PV-US, RelBench (rel-f1, rel-trial, rel-stack) [V] | — | Directly predicts FedProp's limits: U_k is a compact missing region whose observed boundary is the set of local nodes adjacent to it |
| **Survey: Incomplete Graph Learning** | arXiv 2502.12412, 2025 [V] | Taxonomy: attribute-incomplete, attribute-missing, hybrid-absent [V] | — | — | No federated or distributed section on the abstract page [V] |

### 1.2 Theoretical lineage FedProp should cite

- **Harmonic functions and label propagation.** FP is the harmonic-function solution of Gaussian-fields semi-supervised learning (ICML 2003), applied to features instead of labels [I]. Prop. 3.1–3.2 of FP are linear algebra on sub-Laplacians [V]. FedProp's convergence statement restates this. The internal review already proposes the correct generalisation: any symmetric non-negative P with ρ ≤ 1, energy E_P, rate ρ(P_UU).
- **Kron reduction / Schur complement** (graph-theoretic, IEEE TCAS-I 2013) [I]. Eliminating the harmonic nodes U from the Laplacian gives the Schur complement L_VV − L_VU L_UU⁻¹ L_UV on V. This is a valid Laplacian of a denser graph on V. Feeding harmonic remote features into one GCN layer is therefore equivalent to adding "virtual" local edges i–j through shared remote neighbours u, weighted by Ã_iu·B_uj.
  - With leaf-only remotes at L=1, B_uj is one hop (the closed-form average the review found).
  - With remote–remote edges (what the code actually builds; see review §1.1), B mixes over U.
  - This is a clean, honest characterisation that pre-empts the "it's just a neighbour average" critique. FedProp is local graph rewiring induced by the cut.
- **Rank / boundary bottleneck** (2610.18113, Prop. 2) [V]. The rank of FedProp's imputation map for client k is at most |∂_k|, the number of local nodes adjacent to U_k. Its information is confined to the 1–2-hop local neighbourhood of the cut. This explains why FedProp cannot reach the "true features" oracle: on Cora, 77.8 vs 82.2.
- **Heat-kernel variant.** With reset, it minimises E_P for P = e^{−τL}, i.e. the spectral filter 1 − e^{−τλ} (review §2.1). Heat-kernel diffusion as a GNN preprocessing operator is GDC (NeurIPS 2019) [I].

### 1.3 Takeaways for FedProp

- Every imputation paper evaluates uniform-random or node-wise MCAR masks inside one graph. FedProp's mask is different: every feature of every node outside the client is missing, so it is a structural and compact mask, the hardest case for FP (2610.18113, GAMM). This works for FedProp's novelty: it is a new, natural graph-structured missingness mechanism, with a known boundary and an exactly known missing set.
- The original FP and its follow-ups compete on missing rates up to 99.5%. FedProp's effective missing rate per client is |U_k|/(|V_k|+|U_k|), often 20–60%. That regime is moderate, but the missing region is adversarially placed at the cut.
- None of these imputers addresses communication or privacy across owners. MFP touches privacy, but in a centralised setting [V].

---

## 2. Cheap propagation decoupled from learning: what "minimal compute" evidence looks like at scale

| Method | Venue | Mechanism | Largest graph | Cost evidence |
|---|---|---|---|---|
| SGC | ICML 2019 [I] | Precompute S^K X, then a linear model | Reddit, 233K nodes [I] | Orders of magnitude faster than GCN on Reddit [I] |
| APPNP | ICLR 2019 [I] | Predict, then propagate with personalised PageRank | Pubmed / MS-Academic scale [I] | — |
| Cluster-GCN | KDD 2019 [I] | METIS clusters as mini-batches; inter-cluster edges dropped. On Citeseer, removing the METIS-cut edges (~20%) leaves GCN accuracy similar [V, KDD poster quote] | Amazon2M, 2.45M nodes / 61.9M edges [I] | Memory O(batch) [I] |
| GraphSAINT | ICLR 2020 [I] | Subgraph sampling with normalisation | Amazon, 1.6M nodes / 132M edges [I] | — |
| SIGN | arXiv 2004.11198 (ICML-W 2020) [V/I] | Precompute several diffusion operators (adjacency powers, PPR, triangle) and concatenate them [V] | ogbn-papers100M, more than 110M nodes and 1.5B edges [V] | "A fraction of the training and inference time"; no absolute numbers on the abstract page [V] |
| PPRGo | KDD 2020 [V] | Approximate top-k PPR push, then an MLP | MAG-Scholar, 12.4M nodes / 173M edges / 2.8M features [V] | Training plus inference on all nodes in under 2 minutes on one machine [V] |
| GBP | NeurIPS 2020 [V] | Bidirectional localised propagation, from features and from training nodes [V] | 60M nodes / 1.8B edges [V] | Under half an hour on a single machine; sub-linear precomputation [V] |
| C&S (Correct & Smooth) | arXiv 2010.13993; ICLR 2021 [I] | MLP, then label-propagation-style residual correction and smoothing [V] | ogbn-products [V] | 137× fewer parameters and more than 100× less training time than the best GNN on Products [V] |
| AGP | KDD 2021 [V] | One randomised algorithm for PPR, heat kernel, Katz, SGC, GDC and APPNP propagation with bounded error [V] | ogbn-papers100M, over 1B edges [V] | "Almost optimal" time [V] |
| SCARA | PVLDB 15, 2022; VLDB J. 2024 [V] | Feature-push propagation from the feature side, plus feature reuse [V] | ogbn-papers100M, 111M nodes / 1.6B edges [V] | Precomputation in 100 s (conference) or 13 s (journal) [V] |

**Implications for FedProp.**

- FP is the "SIGN/SGC step with a boundary reset". Its cost is K sparse matrix products restricted to each client's accessible subgraph, O(K·|E_k|·d) per client, done once before training, with zero bytes on the wire.
- A reviewer at a scale-aware venue will expect three things:
  1. FedProp's preprocessing wall-clock and peak memory on a graph of at least ogbn-products size (2.45M nodes), reported per client and in total.
  2. A comparison against FedGCN's one-shot pre-training exchange: (Σ_i|c(N_i)|·d + N·d) values plus homomorphic-encryption cost [V, FedGCN Table 4]. FedSage+ needs per-round gradient exchange for NeighGen [V]. OpES/EmbC needs per-round embedding push and pull: about 40M embeddings, roughly 31 GB per round, on Papers [V].
  3. Bytes per client per round, for FedProp vs all baselines.
- At ogbn-papers100M, SIGN, AGP, SCARA and GBP all run on a single machine [V], but with large host RAM. The features alone are 111M × 128 × 4 B ≈ 57 GB, which will not fit a 24 GB GPU. Treat papers100M as a CPU-streamed stretch goal, not a core experiment.

---

## 3. Partitioned and distributed GNN training: what happens to halo features

### 3.1 Summary table

| Method | Venue | Halo strategy | Graphs, partitioner | Key numbers |
|---|---|---|---|---|
| **DistDGL** | IA3 / SC-W 2020 [I] | Replicates halo nodes and fetches remote features by RPC [V, search summary] | papers100M scale [I] | — |
| **CAGNET** | SC 2020 [I] | Exact full-graph training with 1.5D/2D/3D partitioned SpMM [I] | — | — |
| **DistGNN** | arXiv 2104.06700 (SC 2021 [I]) | Minimum vertex-cut partitioning, plus a family of delayed-update algorithms ("communication avoidance") [V]. The variants cd-0 / cd-r / 0c (zero communication) are [I] | Reddit, OGB-Products, OGB-Papers, Proteins [V], on CPUs | Up to 3.7× speed-up on 1 socket and 97× on 128 sockets [V] |
| **BNS-GCN** | MLSys 2022 [V]; arXiv 2203.10983 | Keeps each boundary node with probability p per epoch and exchanges only the sampled ones [V] | Reddit (233K / 114M), ogbn-products (2.4M / 62M), Yelp (716K / 7.0M), ogbn-papers100M (111M / 1.6B) [V]. METIS by default, random in an ablation [V] | Boundary/inner ratio up to about 5.5 on Reddit with 10 METIS parts, and about 8 on papers100M with 192 parts [V]. **p=0 (drop all halo) vs p=1:** Reddit 96.84–97.03 vs 97.11; Products 78.65–78.83 vs 79.14; Yelp about equal [V]. **Random partition, Reddit, 8 parts: p=0 gives 93.37 vs 97.11** [V]. Up to 16.2× throughput, 58% less memory [V] |
| **PipeGCN** | ICLR 2022 [V]; arXiv 2203.10428 | Uses boundary features and gradients from iteration t−1, overlapping communication with computation; smoothing correction; convergence O(T^{-2/3}) under staleness [V] | Reddit, Products, Yelp, papers100M [I] | 1.7–28.5× throughput [V] |
| **SANCUS** | PVLDB 15(9), 2022, Best Research Paper [V] | Caches historical embeddings and skips broadcasts while staleness is bounded; error bounds [V] | — [I] | Avoids up to 74% of communication, ≥1.86× faster [V] |
| **LLCG** | ICLR 2022 [V]; arXiv 2111.08202 | Local training that ignores cut edges (PSGD-PA), plus a global server-correction step. Shows an irreducible residual error without the correction [V, search summary] | — [I] | — |
| **DIGEST** | arXiv 2206.00057 [V] | Stale out-of-partition representations from a shared key-value store, synced every N epochs [V] | Flickr (89,250 / 899,756), Reddit (232,965 / 23.2M), ogbn-arxiv, ogbn-products (2.45M / 123.7M) [V]. METIS [V] | — |
| **GNNAutoScale** | ICML 2021 [I] | Historical embeddings for out-of-batch neighbours [I] | ogbn-products, Yelp [I] | — |
| **CoFree-GNN** | arXiv 2308.03209, 2023 [V] | Vertex-cut partitions with duplicated nodes, so no communication, plus degree-aware gradient reweighting [V] | Reddit, Yelp, ogbn-products, ogbn-papers100M [V]. Compares METIS edge cut with random, NE, DBH and HEP vertex cuts [V] | At 256 partitions, METIS edge-cut + DAR: Reddit 95.42 / Products 78.63 / Yelp 61.01, vs NE vertex cut 97.08 / 80.26 / 65.39 [V]. 1.7–16.8× over BNS-GCN [V] |
| **Grappa** | arXiv 2602.01872, Feb 2026 [V] | Partitions train in isolation and exchange gradients only; periodic repartitioning; coverage-corrected gradient aggregation [V] | "Real and synthetic graphs, trillion-edge scale" [V] | About 4× faster on average (up to 13×), with better accuracy [V] |
| AdaQP, Sylvie, EC-Graph | MLSys 2023 etc. [I] | Quantised halo messages [I] | — | — |

### 3.2 Has anyone imputed halo features by propagation?

I found no paper that does. The strategies in use:
- exact exchange (CAGNET, DistDGL)
- sampling (BNS-GCN)
- staleness or caching (PipeGCN, SANCUS, DIGEST, GNNAutoScale)
- delay (DistGNN)
- dropping plus correction (LLCG, Cluster-GCN, BNS-GCN p=0)
- re-partitioning or vertex cut (CoFree-GNN, Grappa)
- quantisation (AdaQP and others)

None fills halo features from local data with zero bytes. Section 6 lists the searches.

The closest conceptual neighbour is BNS-GCN's p=0 isolation, and the closest analytical neighbour is LLCG's "residual error from ignoring cut edges". FedProp can be positioned as a third option between "drop" (p=0) and "exchange" (p=1 / stale): **impute**.

### 3.3 Standard experimental conventions in this literature (what reviewers expect)

- **Datasets.** Reddit, ogbn-products, Yelp, and ogbn-papers100M as the top tier [V, BNS-GCN, CoFree-GNN, OptimES]. Flickr and ogbn-arxiv as medium [V, DIGEST].
- **Partitioners.** METIS by default. Random partitioning as a stress test [V, BNS-GCN]. Vertex-cut partitioners (NE, DBH, HEP) [V, CoFree-GNN].
- **Metrics.** Throughput, communication volume, memory, and accuracy vs number of partitions [V].

### 3.4 The threat and how to turn it into a result

- The BNS-GCN p=0 numbers [V] show that on METIS partitions of large homophilous graphs, the halo is worth less than 0.5 points. CoFree-GNN's METIS-edge-cut numbers [V] also show only a small gap at 256 partitions.
- FedProp can only help where the halo carries signal that local data cannot reproduce. That happens with:
  - high cut ratios: random, label-Dirichlet, or many clients;
  - deeper models;
  - small clients.
- **Recommendation.** Make "boundary fraction" or edge-cut ratio the x-axis of the main figure. Plot the FedProp gain over Drop (p=0 / 0-hop), and the gap to Exchange (FedGCN-1hop / p=1), across partitioners and graph sizes.
- If FedProp recovers a large share of the Drop-to-Exchange gap exactly where that gap is large (random or label-skewed splits), that is a strong, honest result. Its value is also bounded by theory (§1.2), which makes it a predictive paper rather than a leaderboard paper.

---

## 4. Federated GNNs that fill missing neighbours

| Method | Venue | What crosses the wire | Assumes clients know cross-client edges? | Graphs |
|---|---|---|---|---|
| **FedSage / FedSage+** | NeurIPS 2021 spotlight [V]; arXiv 2106.13430 | Gradients of the NeighGen generator are shared across owners, in a first phase before FedSage [V] | No. Missing cross-subgraph links are unknown; NeighGen learns from holding out local nodes [V] | Four real datasets [V] |
| **FedDEP** | SDM 2024 [V]; arXiv 2401.04336 | Federated DGen training; embedding prototypes for local search; noiseless edge-LDP [V] | No [I] | Four datasets [V] |
| **FedGCN** | NeurIPS 2023 [V]; arXiv 2201.12433 | **One pre-training round**: each client sends homomorphically encrypted sums of its nodes' neighbour features; the server aggregates them [V]. Cost Σ_i |c(N_i)|·d + N·d [V] | Yes. FedProp makes the same assumption [V/I] | Cora (2,708 / 5,429), Citeseer, ogbn-arxiv (169,343 / 1,166,243), ogbn-products (2,449,029 / 61,859,140). Dirichlet label split with β ∈ {1, 100, 10000}; 10 clients (5 for Products) [V] |
| FedGCN Cora numbers, 10 clients, β=1 / 100 / 10000 [V] | — | — | — | 0-hop 65.0 / 59.6 / 59.9; FedSage+ 80.3 / 79.4 / 79.6; 1-hop 81.0 / 80.1 / 80.1; 2-hop 80.6 / 80.8 / 80.9; centralised 80.7 |
| **FedCog** (Federated Learning over Coupled Graphs) | IEEE TPDS [V, search summary]; arXiv 2301.11099 | Decouples each subgraph into internal and border graphs; claims to equal centralised GCN; requires exchanging border information [V/I] | Yes [I] | — |
| **FedStruct** (Decoupled Subgraph FL) | ICLR 2025 [V]; arXiv 2402.19163 | Uses global graph structure to build structural embeddings; no node features or embeddings shared; handles heterophily [V] | Yes. It needs global structure information [I] | Six datasets [V] |
| **FedGAT** | arXiv 2412.16144, Dec 2024 [V] | One pre-training round; Chebyshev approximation of attention with error bounds [V] | Yes [I] | — |
| **EmbC → OpES → OptimES** | Euro-Par 2024; arXiv 2506.12425 and 2509.22922 [V] | Per-round push and pull of boundary embeddings via an embedding server; pruning and overlap [V] | Yes, they query the server for remote vertices [V] | Arxiv, Reddit, Products, Papers (111M / 1.62B). METIS; 4–8 clients [V]. EmbC moves about 40M embeddings (~31 GB) per round on Papers [V]. Gain over no-exchange: Products +1.6–2.6, Arxiv +1.4–2.1, Papers +3.8; Reddit about 65→82 (GraphConv) [V] |
| **SpreadFGL** | arXiv 2407.11085 (INFOCOM 2024 [I]) | Clients upload embeddings; edge servers infer cross-subgraph links; adaptive neighbour generation [V] | No | — |
| **FedLoG** | ICLR 2025 oral [V]; arXiv 2503.03995 | Condensed global synthetic data for local generalisation; does not fill neighbours [V] | — | — |
| **FedGrAINS** | arXiv 2501.12592, 2025 [V] | Adaptive neighbour sampling, used as regularisation [V] | — | — |
| **FMVC-IAI** | IJCAI 2025 [V] | Imputes missing attributes by feature diffusion over a *global* adjacency graph, over several federated rounds [V] | — | Multi-view clustering, not subgraph FL |
| **PRISM** | arXiv 2606.09301, 2026 [V] | Retrieves missing-modality semantics from the federation and injects them structurally [V] | — | Multimodal FGL |
| **OpenFGL benchmark** | PVLDB 18, 2025 [V]; arXiv 2408.16288 | 42 datasets, 8 simulation strategies including Louvain and METIS, 18 algorithms [V] | — | The standard harness reviewers may ask about |

**Confirmation of the gap.** The FedGCN 0-hop equivalence with "federated training without communication (FedGraphNN)" [V] is the only zero-communication option in this literature, and it drops edges. I found no federated method that fills remote neighbour features from local data by propagation with zero communication.

Two caveats:
- FedProp assumes clients know U_k and the cut edges. FedGCN, FedGAT, FedCog, FedStruct and OpES make the same assumption, but FedSage+ and FedDEP do not [V]. The paper must state this assumption and argue it.
- Knowing cut edges is natural in partition-parallel training, and in "coupled-graph" FL such as banks with inter-bank transfers.

**Implication for positioning.**
- FedProp is below FedGCN-1hop and FedSage+ on Cora (77.8 vs 81.0 and 80.3). Note that FedGCN's numbers may use a different split and seeds; rerun both under one harness.
- FedProp is well above 0-hop: 68.6 locally vs FedGCN's 65.0.
- The paper's claim should therefore be Pareto: **the best accuracy at zero bytes and zero cryptography**, plus composability. FedProp can be the initialiser for FedSage+'s generator or for FedGCN's missing hops, or it can replace stale embeddings at the first round.

---

## 5. Synthesis

### 5.1 What FedProp can defensibly claim today

1. **A new problem instance.** Cross-owner cut-induced missingness is a structured, compact, fully known missing region. Current FP theory shows this is FP's hardest regime (boundary bottleneck [V]).
2. **A zero-communication halo-imputation baseline** that is simple and is, as far as these searches show, absent from both the subgraph-FL and the distributed-training literatures.
3. **A precise characterisation.** At L=1 with leaf remotes, FedProp is a one-step normalised neighbour average. In general it is a Kron-reduced rewiring of the local graph. The imputation error is ≤ ‖r_U‖/(1−ρ(P_UU)) (review §2.2).
4. **Empirical evidence**, so far on Cora, Citeseer, Pubmed and ogbn-arxiv only.

This is currently a modest contribution. The convergence proof is not a contribution on its own, because it restates FP Prop. 3.2 [V].

### 5.2 What would make it significant

1. **Reframe and broaden.** Use "communication-free halo imputation for graph learning across partitions". Present the federated case and the partition-parallel case (BNS-GCN, PipeGCN, CoFree-GNN setting) together. Show that FedProp slots into BNS-GCN as "p=0 + impute" and into PipeGCN/SANCUS as "impute instead of stale at round 0 or between syncs".
2. **Theory that predicts.** Three pieces:
   - (a) the generalised convergence and energy statement (review §2.1);
   - (b) the error bound in terms of measurable local unsmoothness and anchoring;
   - (c) the rank bound from 2610.18113, specialised to cut boundaries, plus a downstream bound that compares FedProp's aggregation error ‖Â_VU(X̂_U − X_U)‖ with Drop's ‖Â_VU X_U‖. This gives a condition, a homophily-type inequality, under which FedProp beats Drop.

   Then verify the bound's prediction across partitioners and homophily levels. Reviewers reward a measurable predictor of when the method helps.
3. **Communication accounting.** Report a bytes-on-wire table per method:
   - FedProp: 0
   - FedGCN 1-hop: one shot, Σ|c(N_i)|d + Nd, plus HE ciphertext expansion
   - FedSage+: NeighGen gradients for R rounds
   - OpES/EmbC: |∂|·h·4 B per round
   - BNS-GCN-p: p·|∂|·d per layer per epoch

   Plot accuracy against log-bytes.
4. **Scale.** At least one graph of about 2M nodes: ogbn-products. Report FP preprocessing time and peak memory per client, compared with the FP paper's 10.5 s [V].
5. **Breadth of partitioners.**
   - METIS, where the expected gain is small (BNS-GCN p=0 evidence).
   - Louvain, the OpenFGL default family.
   - Random, where the expected gain is large.
   - Dirichlet-label β ∈ {0.1, 1, 100}, the FedGCN convention.
   - Number of clients K ∈ {5, 10, 20, 50}.
6. **Heterophily.** Two or three heterophilous graphs where FP should fail (FP paper Fig. 5 [V]). Report the failure honestly, and optionally add a cheap fix: a feature-dependent or class-aware operator (FSD-CAP / APP ideas) at the same zero-communication budget.
7. **Missingness realism.** Within-client feature missingness plus cross-client missingness, using GAMM / Recursive-Transmission-style masks. This links FedProp to the 2026 imputation literature.
8. **Beyond node classification.**
   - **Cross-client link prediction.** FP-imputed remote endpoints make cross-client edge scoring possible. PCFI already evaluates link prediction [V].
   - **Federated spatio-temporal forecasting.** Sensor graphs (PEMS-BAY, METR-LA) are split by operator, and neighbouring operators' sensors are halo nodes. 2610.18113 already uses these datasets for FP [V].
   - **Inductive or new-client inference.** Impute halos at test time with zero communication; FedLoG's "New Client" setting [V].

### 5.3 Recommended dataset list

Sizes are [V] where a source table was read in this review and [I] otherwise. h is edge homophily.

| Dataset | Nodes | Edges | h | Loader | Why reviewers expect it |
|---|---|---|---|---|---|
| Cora | 2,708 | 5,429 (undirected) [V] | ≈0.81 [I] | PyG `Planetoid` | Continuity with FedGCN, FedSage+ and FP |
| Citeseer | 3,327 | 4,732 [V] | ≈0.74 [I] | PyG `Planetoid` | Same |
| Pubmed | 19,717 [I] | 44,338 [I] | ≈0.80 [I] | PyG `Planetoid` | Same |
| Amazon-Photo or Coauthor-CS | 7,650 / 18,333 [I] | 119K / 82K [I] | ≈0.83 / 0.81 [I] | PyG `Amazon`, `Coauthor` | FP and PCFI standard; denser graphs |
| ogbn-arxiv | 169,343 | 1,166,243 [V] | ≈0.65 [I] | OGB `PygNodePropPredDataset` | Mid-scale; in FedGCN, FP and OptimES |
| Flickr | 89,250 | 899,756 [V] | ≈0.32 [I] | PyG `Flickr` | Low-homophily, medium; used by DIGEST and GraphSAINT |
| **Reddit** | 232,965 | ≈114.6M directed [V: 114M per BNS-GCN] | ≈0.78 [I] | PyG `Reddit` (or `Reddit2`, about 23M edges [V, DIGEST]) | The distributed-training standard (BNS-GCN, CoFree-GNN, OptimES). High degree means many halo nodes per client |
| Yelp | 716,847 [V: 716K] | ≈7.0M undirected [V] | multi-label | PyG `Yelp` | Distributed-training standard; multi-label tests a different regime |
| **ogbn-products** | 2,449,029 | 61,859,140 undirected (123.7M directed) [V] | ≈0.81 [I] | OGB | **The core scale result.** In FP [V], FedGCN [V], BNS-GCN [V], CoFree-GNN [V] and OptimES [V]. Fits 24 GB (see below) |
| roman-empire | 22,662 | 32,927 [V] | 0.05 (adjusted −0.05) [V] | PyG `HeterophilousGraphDataset` [I] | Strong heterophily; modern benchmark (ICLR 2023 [I]) |
| amazon-ratings | 24,492 | 93,050 [V] | 0.38 (adjusted 0.14) [V] | Same | Moderate heterophily |
| tolokers or questions | 11,758 / 48,921 | 519,000 / 153,540 [V] | 0.59 / 0.84 (adjusted 0.09 / 0.02) [V] | Same | Class-imbalanced; ROC-AUC metric; FP may fail despite high edge homophily |
| arxiv-year (optional) | 169,343 | 1,166,243 [V] | 0.222 [V] | LINKX repo (OGB arxiv with year labels) | Same graph as ogbn-arxiv with heterophilous labels: a clean controlled comparison |
| pokec (optional large heterophilous) | 1,632,803 | 30,622,564 [V] | 0.445 [V] | LINKX repo [I] | A large non-homophilous graph that fits 24 GB |
| ogbn-papers100M (stretch) | 111M | 1.6B [V] | — | OGB | Only via CPU streaming. Features alone are about 57 GB; needs ≥128 GB host RAM. Not core |

**24 GB feasibility.**
- **ogbn-products.**
  - Features: 2.45M × 100 × 4 B ≈ 1.0 GB.
  - Directed COO indices: 2 × 123.7M × 8 B ≈ 2.0 GB.
  - FP on the whole graph fits comfortably; the FP paper ran it in about 10.5 s [V].
  - In federated simulation, each client holds about 1/K of the graph, so client-sequential full-batch GCN or GAT with hidden size 128–256 fits. GAT on Reddit- or Products-sized clients may need neighbour sampling.
- **Reddit.** About 0.56 GB of features (602-dim [I]) plus about 2.3 GB of edges.
- **Yelp and pokec.** Both are smaller.

**Minimal core set** for the revision:
- Cora, Citeseer, Pubmed, ogbn-arxiv (continuity)
- Reddit and ogbn-products (scale and the distributed-training standard)
- Flickr or Yelp
- roman-empire, amazon-ratings, and one of tolokers / arxiv-year (heterophily)

Each across METIS, Louvain, random and Dirichlet-label splits, with K ∈ {5, 10, 20}.

**Baselines for the core set.**
- Local / 0-hop (= BNS-GCN p=0)
- ZeroFill
- ClientMean
- FedProp (Adj, heat)
- FedGCN-1hop and FedSage+, as communication-using upper references
- A stale-embedding baseline (DIGEST- or PipeGCN-style) for the distributed framing
- Oracle: true features, i.e. p=1
- Centralised

---

## 6. Novelty search log (for the "no one does this" claim)

These queries found no paper that imputes remote or halo features by propagation with zero communication. The closest hits are listed after each query.

1. "feature propagation federated graph learning missing neighbor features zero communication imputation subgraph" (extended): SpreadFGL, FMVC-IAI, PRISM, MFP. All of them communicate or are not subgraph FL [V].
2. "communication-free halo node feature approximation distributed GNN training partition boundary" (extended): CoFree-GNN and Grappa. Neither imputes [V].
3. "distributed GNN training approximate remote neighbor features locally without communication imputation cut edges partition" (extended): DIGEST (stale), Grappa, CoFree-GNN, RapidGNN [V].
4. "\"feature propagation\" boundary nodes partition graph neural network distributed training missing remote features" (extended): BNS-GCN, Heta, RapidGNN, Grappa, 2610.18113. No FP-for-halo paper [V].
5. "subgraph federated learning cross-client edges missing neighbors 2025 2026 …" (extended): FedGrAINS, FedHGL, the unbiased-FGL paper (2504.09963), FedDEP [V].
6. "federated graph learning label propagation or feature diffusion local imputation of cross-client neighbor features without communication baseline" (extended): only FedGCN 0-hop as the zero-communication baseline [V].
7. "federated graph learning incomplete node features missing attributes clients feature propagation imputation" (extended): PRISM, FMVC-IAI, Fed-ReMasker, FedHF-Impute. None matches [V].

**Residual risk.** Workshop papers, non-English venues, and systems papers that use "neighbour averaging" for halos without the FP name. Before submission, run a Semantic Scholar citation sweep of the FP paper (arXiv 2111.12128) filtered by "federated" or "distributed".

---

## 7. References

**Imputation.**
- Feature Propagation. LoG 2022, PMLR 198:11. arXiv 2111.12128.
- PCFI: Confidence-Based Feature Imputation for Graphs with Partially Known Features. ICLR 2023. arXiv 2305.16618.
- GCNmf: Graph Convolutional Networks for Graphs Containing Missing Features. FGCS 117 (2021). arXiv 2007.04583.
- SAT: Learning on Attribute-Missing Graphs. IEEE TPAMI 44(2), 2022. arXiv 2011.01623.
- ITR: Initializing Then Refining. IJCAI 2022 (doi 10.24963/ijcai.2022/485). Extension RITR, arXiv 2302.07524.
- GRAFENNE. ICML 2023, PMLR 202. arXiv 2306.03447.
- SGHFP. arXiv 2302.08250.
- MFP: Multi-View Graph Feature Propagation. arXiv 2510.11347.
- DART. SIGIR 2026. arXiv 2512.06356.
- FSD-CAP. arXiv 2601.18938.
- GAMM. IDA 2026. arXiv 2602.08407.
- When Missingness Follows the Graph. arXiv 2610.18113.
- APP: Adaptive Prototype-Guided Personalized Propagation for Heterophilic Graphs With Missing Data. IEEE, 2026, PubMed 41979975.
- Incomplete Graph Learning survey. arXiv 2502.12412.
- Gaussian fields and harmonic functions. ICML 2003 [I].
- Kron reduction of graphs. IEEE TCAS-I 2013 [I].
- GDC: Diffusion Improves Graph Learning. NeurIPS 2019 [I].

**Scalable propagation.**
- SGC. ICML 2019, arXiv 1902.07153 [I].
- APPNP. ICLR 2019, arXiv 1810.05997 [I].
- Cluster-GCN. KDD 2019, arXiv 1905.07953.
- GraphSAINT. ICLR 2020, arXiv 1907.04931 [I].
- SIGN. arXiv 2004.11198.
- PPRGo. KDD 2020, arXiv 2007.01570.
- GBP. NeurIPS 2020, arXiv 2010.15421.
- C&S. arXiv 2010.13993 (ICLR 2021 [I]).
- AGP. KDD 2021, arXiv 2106.03058.
- SCARA. PVLDB 15 (2022), arXiv 2207.09179.
- GNNAutoScale. ICML 2021, arXiv 2106.05609 [I].

**Distributed.**
- BNS-GCN. MLSys 2022, arXiv 2203.10983.
- PipeGCN. ICLR 2022, arXiv 2203.10428.
- SANCUS. PVLDB 15(9), 2022.
- DistGNN. arXiv 2104.06700 (SC 2021 [I]).
- LLCG. ICLR 2022, arXiv 2111.08202.
- DIGEST. arXiv 2206.00057.
- CoFree-GNN. arXiv 2308.03209.
- Grappa. arXiv 2602.01872.
- RapidGNN. arXiv 2505.10806.
- DistDGL [I].
- Distributed GNN Training survey. arXiv 2211.00216.

**Federated.**
- FedSage+. NeurIPS 2021, arXiv 2106.13430.
- FedDEP. SDM 2024, arXiv 2401.04336.
- FedGCN. NeurIPS 2023, arXiv 2201.12433.
- FedCog. arXiv 2301.11099 (IEEE TPDS).
- FedStruct / Decoupled Subgraph FL. ICLR 2025, arXiv 2402.19163.
- FedGAT. arXiv 2412.16144.
- OpES. Euro-Par 2024, arXiv 2506.12425; OptimES, arXiv 2509.22922.
- SpreadFGL. arXiv 2407.11085.
- FedLoG. ICLR 2025, arXiv 2503.03995.
- FedGrAINS. arXiv 2501.12592.
- FMVC-IAI. IJCAI 2025, proceedings/2025/570.
- PRISM. arXiv 2606.09301.
- OpenFGL. PVLDB 18, arXiv 2408.16288.
- FGL survey. arXiv 2207.11812.

**Heterophily benchmarks.**
- A critical look at the evaluation of GNNs under heterophily. arXiv 2302.11640 (ICLR 2023 [I]).
- LINKX: Large Scale Learning on Non-Homophilous Graphs. arXiv 2110.14446 (NeurIPS 2021 [I]).

**Errata noticed in passing.** In the FP paper (arXiv v3), Prop. 3.2 writes the steady state as −Δ_kk⁻¹Ã_uk x_k [V]. The closed form in the preceding text is x_u = −Δ_uu⁻¹Δ_uk x_k [V]. Since Δ_uk = −Ã_uk and Δ_uu = I − Ã_uu, that equals Δ_uu⁻¹Ã_uk x_k = (I − Ã_uu)⁻¹Ã_uk x_k. Prop. 3.2 therefore appears to have both a wrong subscript and a wrong sign. If FedProp restates it, use (I − Ã_uu)⁻¹Ã_uk x_k.
