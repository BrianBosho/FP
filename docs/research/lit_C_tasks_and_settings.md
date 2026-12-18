# Literature scan C: tasks and settings where FedProp's idea could transfer

Date of scan: 2026-12-18. Scope: 2021–2026, with emphasis on 2022–2026.

**Tags.** [V] means I verified the claim in the paper text: the arXiv abstract or HTML page, the PDF text, or an abstract from the venue or OpenAlex. [I] means the claim is inferred, comes from a search-engine summary that I did not open, or comes from memory. Venue and arXiv IDs are as listed on arXiv on the scan date.

**The method under study.** FedProp is subgraph FL in which each client:
- knows its own node features;
- knows its edges to 1-hop remote neighbours;
- imputes the remote neighbours' features locally, with zero communication, using feature propagation with boundary reset (harmonic extension; Rossi et al., LoG 2022, arXiv 2111.12128);
- trains a GNN with FedAvg.

---

## 0. Executive summary

1. **Two 2025 papers share FedProp's assumption and are now mandatory baselines.** The assumption is that each client knows its own cross-client edges.
   - FedLap / FedLap+ (*Subgraph Federated Learning via Spectral Methods*, NeurIPS 2025, arXiv 2510.25657) [V]. It uses Laplacian smoothing over the global graph. It assumes interconnections are known, and FedLap+ uses a one-time, HE-protected, decentralised Arnoldi step [V].
   - FedStruct (*Decoupled Subgraph Federated Learning*, ICLR 2025, arXiv 2402.19163) [V]. It uses explicit global structure and shares no node features or embeddings [V].

   Neither paper cites or compares feature propagation [V for FedLap's main text up to ~100k characters; I for FedStruct]. The paper's novelty claim must be positioned against these two, in addition to FedSage+, FedGCN and FED-PUB.
2. **I found no subgraph-FL method that imputes remote-neighbour features with strictly zero communication using known boundary edges.** Closest relatives:
   - FedSage+ and FedDEP need cross-client generator exchange.
   - FedGCN uses one pre-training communication round.
   - LLM4FGL generates neighbours locally but needs collective feedback.
   - FedHINT (traffic, AAAI 2026) builds proxy nodes from local data only, but does not use the known boundary edges.

   The zero-communication niche therefore still looks open [I; negative search results, not proof].
3. **The best new task is federated spatio-temporal (traffic) forecasting.**
   - It is a very active 2024–2026 area: FedGTP (KDD'24), FUELS (AAAI'25), FedHINT (AAAI'26), FedSTGD (AAAI'26 / arXiv 2511.10434) and FedeRICo (arXiv 2609.20026).
   - The core problem is explicitly the "missing inter-client dependency" at region boundaries [V].
   - Existing methods pay for it with per-round secure summation (FedGTP), per-batch boundary messages between adjacent clients (FedeRICo), or split learning (CNFGNN, with hundreds of GB of computed traffic) [V].
   - A zero-communication harmonic boundary imputation is a clean and novel point on the accuracy–communication Pareto front. The datasets (METR-LA, PEMS-BAY, PEMS03/04/07/08) and some code (FedGTP) are public.
4. **The second-best direction is cross-client link prediction.** FedProp gives every remote endpoint a feature vector, so held-out cross-client edges can be scored locally. FED-PUB only reports intra-subgraph link prediction [V]. I found no federated link-prediction benchmark on ogbl-collab or ogbl-citation2 [I].
5. **Directions with low fit:**
   - Federated knowledge-graph embedding: entities are shared through overlap, and there are no input features to propagate.
   - Graph-level FL (FedStar, GCFL): the graphs are disjoint, so there are no cross-client edges.
   - Vertical graph FL: features are split by column, not by node.
6. **A technical caveat the authors should address before reviewers do** [I, my own derivation]:
   - If a client sees remote nodes only through edges to its own nodes, with no remote–remote edges, the harmonic extension has a closed form. Each remote node's value equals the mean of its local neighbours. FP iterations converge to this in one step.
   - FedProp then adds no information from outside the client. Its benefit must come from (a) restoring correct degrees and normalisation, and (b) creating local 2-hop paths through the "virtual" remote node.
   - This should be stated honestly and ablated against "drop the cut edges", "keep cut edges with zero features" and "degree correction only". It also sets up the theoretical story: harmonic extension is the minimum-Dirichlet-energy completion given the local view. The paper could then compare with FedLap, which regularises with the global Laplacian but pays for global information.

---

## 1. Federated or partitioned link prediction and recommendation

### 1.1 Subgraph-FL link prediction
- **FED-PUB** (*Personalized Subgraph FL*, ICML 2023, arXiv 2206.10206) [V].
  - Evaluates mainly node classification, "and additionally on link prediction tasks".
  - Link prediction uses cross-entropy loss with random negative sampling equal in number to the positives, and reports ROC-AUC averaged over subgraphs.
  - Reported on ogbn-arxiv with 5 and 10 clients.
  - The edges are within each subgraph; cross-client edges are not the prediction target [V].
  - Code: github.com/JinheonBaek/FED-PUB [V].
- **FedGraph** (library and benchmark, arXiv 2410.06340 v4, Sep 2025) [V].
  - Link-prediction track: FedAvg, STFL, FedGNN+, FedLink, FedRule.
  - Data: Foursquare check-ins split by country (US; US+BR; US+BR+ID+TR+JP) and WyzeRule.
  - Metrics: AUC, training time and communication.
  - Its node-classification track explicitly supports cross-client edges, through FedGCN pre-training communication with optional HE and a low-rank projection that saves about 93% of communication on Cora.
  - Scales to ogbn-papers100M split across 195 clients.
- **FedLink** (*Federated Link Prediction on Dynamic Graphs*, NeurIPS 2025 workshop, New Perspectives in Graph ML) [I; search summary]. Temporal link prediction. FedGraph reports that FedLink has the highest communication overhead [I].
- **OpenFGL** (PVLDB 18 / VLDB 2025, arXiv 2408.16288) [V].
  - Subgraph-FL tasks: node classification, node clustering and link prediction.
  - Partitions: Louvain, Metis and label-imbalance variants.
  - Clients hold induced subgraphs, so cross-client edges are dropped [I; inferred from "induced subgraphs"].
  - Algorithms: FedSage+, FED-PUB, FedGTA, FGSSL, FedGL, AdaFGL, FGGP, FedDEP, FedTAD [V].
- **FS-G / FederatedScope-GNN** (KDD 2022, arXiv 2204.05562) [I; search summary].
  - Link-level datasets Ciao and Taobao use the "meta splitter"; WN18 is also used.
  - The community splitter makes cross-client edges unavailable.
  - FedGraph describes FS-G as "not well-maintained" [I].
- **"Simplifying distributed GNN training on massive graphs: randomized partitions"** (arXiv 2305.09887) [I]. Distributed (non-FL) link prediction. Reports that ignoring more cross-partition edges does not necessarily hurt.

**Gap.** I found no published protocol for cross-client link prediction, meaning predicting held-out edges whose two endpoints sit on different clients, on Planetoid, ogbn-arxiv or ogbl-* in subgraph FL [I; negative result from 4 searches].
- FedProp is naturally suited to this task. A client holding endpoint *u* and the knowledge "*u* is adjacent to remote node *r*" can impute *r*'s features and score the pair (u, r) locally.
- One caveat: this only works for candidate remote nodes that the client already knows about. A clean protocol holds out a fraction of known cross-client edges and samples negatives among the known remote frontier.

### 1.2 Federated recommendation
- **FedGNN** (arXiv 2102.04925) and **FedPerGNN** (*Nature Communications* 13, 2022, doi 10.1038/s41467-022-30714-9) [V for FedPerGNN abstract text via search; I for details].
  - Each client is one user; "graph expansion" finds anonymous neighbouring users with co-interacted items.
  - FedPerGNN uses a third-party server to match and distribute neighbour embeddings, and protects gradients with LDP and pseudo-item sampling.
  - Datasets, from memory [I]: MovieLens-100K/1M/10M, Flixster, Douban, YahooMusic.
- **Cross-silo variants.**
  - FedGRec (arXiv 2505.18177; cross-border institutions with little user overlap) [I].
  - LP-GCN (arXiv 2412.01141) and GNN4FR (arXiv 2308.01197) claim lossless decentralised graph convolution [I].
  - FedGDVE (ESWA 2025; store-level subgraph clients) [I].

**Fit.** Weak to moderate.
- In user-level FL the "remote neighbours" are other users or items with no attributes, only learned ID embeddings. FP has nothing to propagate unless side features exist.
- In cross-silo recommendation (platforms holding disjoint interaction subgraphs over a shared item catalogue), FP could impute embeddings or side features of remote users from local co-interacted items. That fits better, but needs datasets with side features, such as Amazon-Book or MovieLens with genres [I].
- Novelty risk is low, but so is the payoff. The recommendation community will expect ranking metrics and large catalogues.

---

## 2. Federated spatio-temporal forecasting (strongest new-task fit)

### 2.1 The landscape, 2021–2026

| Method | Venue | How inter-client (boundary) dependency is handled | Communication | Data |
|---|---|---|---|---|
| CNFGNN | KDD 2021, arXiv 2106.05223 | Every sensor is a client. A server-side graph network models spatial dependency via split learning or alternating training [V]. | Hidden states, embeddings and gradients. Computed training traffic of 222–5,222 GB depending on strategy (Tables 8 and 10; computed from formulas, not measured) [V]. | PEMS-BAY, METR-LA [V] |
| FASTGNN, MFVSTGNN, FLoS, FCGCN, CTFL | 2021–2023 journals and conferences | Either ignore inter-client dependency or treat the graph as public. FASTGNN generates random inter-client connections [V, as described in FedGTP]. | — | PeMSD4/7/8, METR-LA, PEMS-BAY [V] |
| FedGTP | KDD 2024 | Learns the adaptive inter-client adjacency through polynomial activation decomposition. Clients upload aggregated intermediate terms; the server performs (secure) summation and broadcasts [V]. Clients may share neither signals nor their local graph [V]. | Per-round aggregated terms | METR-LA, PEMS-BAY, PeMSD4/7/8, TaxiFlow-BJ. *M* = 4–28 clients, depending on the baseline protocol [V]. Code: github.com/LarryHawkingYoung/KDD2024_FedGTP [V] |
| FUELS | AAAI 2025, arXiv 2404.03702 | Personalised FL with prototype contrastive alignment. Claims about 94% lower communication [I; search summary]. | Prototypes | PEMS-type [I] |
| FedHINT | AAAI 2026, doi 10.1609/aaai.v40i34.40130 | Extracts "hidden global components" from local data with an attention module guided by shared global queries, and generates **proxy nodes** that stand in for missing cross-regional nodes. No exchange of node data is described [V, abstract via OpenAlex]. | Model and query parameters only (inferred) [I] | "Multiple datasets"; reports average MAE −3.73 and RMSE −4.81 vs SOTA [V] |
| FedSTGD | arXiv 2511.10434 (AAAI 2026 per search) | Federated nonlinear computation decomposition. Clients send aggregated terms 𝒫 and 𝒬; the server sums and broadcasts [V]. | Per-round aggregated terms | HZMetro, SHMetro, NYC-Bike, NYC-Taxi; 2, 4 and 8 clients. Baselines: MFVSTGNN, FLoS, FCGCN, CTFL, FASTGNN, FedSTG, DSTGCRN, FUELS, FedGTP [V] |
| Fed-CI (channel-independent) | arXiv 2508.04517 | Avoids inter-node aggregation entirely; "eliminates the need for inter-client communication" [V]. | Model parameters only | "Multiple real-world datasets" [V] |
| Graph-based aggregation | FedKDD 2025 workshop, arXiv 2507.09805 | Weights client models by graph connectivity; no full GNN [V]. | Model parameters | METR-LA, PEMS-BAY [V] |
| FedDis | arXiv 2601.22578 | Disentangles personalised and global pattern banks [V]. | — | 4 benchmarks [V] |
| FedeRICo | arXiv 2609.20026 (Sep 2026) | Dual branch. The sender client picks the top-*k* nodes nearest the interface and transmits **boundary residual messages, built per mini-batch**, to physically adjacent clients. "Removed boundary edges are not reconstructed or imputed" [V]. | Per-batch peer-to-peer messages, plus per-round gradient summaries | METR-LA, PEMS-BAY, PEMS03, PEMS07(M). Voronoi partitions with K = 4–20 clients. Baselines: FedAvg, MFVSTGNN, FedGTP, pFedCTP, FedDis [V] |

### 2.2 Why FedProp fits [I unless marked]
- The problem statement is the same as FedProp's: "data isolation inherently breaks the correlations between nodes … from different regions, which leads to the missing inter-client dependency" (FedHINT abstract) [V].
- In road networks, sensor locations and road topology are typically public (adjacency is built from road distances). A client can therefore plausibly know which remote sensors border it, even without seeing their readings. This is exactly FedProp's "known 1-hop remote edges" assumption. FedeRICo also assumes knowledge of physically adjacent clients and of the nodes closest to the interface [V].
- Traffic signals are strongly spatially smooth, so the low-pass, homophily assumption under harmonic extension holds much better than on many citation graphs. Harmonic or Laplacian interpolation is in fact a classical kriging baseline (for example LETC, arXiv 2210.11780, which uses Laplacian kriging [I]).
- **Communication contrast.** The competitors span per-round secure summation (FedGTP, FedSTGD), per-batch peer-to-peer boundary messages (FedeRICo) and split learning (CNFGNN, hundreds of GB). FedProp would sit at "zero extra bytes beyond FedAvg", alongside FedHINT and Fed-CI. Against those two it would add the known boundary topology, which neither uses.
- **Cheapness.** Imputing a *T × F* window for *b* boundary nodes is O(|E_boundary| · T · F) per batch. That is negligible next to an STGNN forward pass.

### 2.3 Spatio-temporal kriging and imputation
- Inductive kriging (IGNNK, arXiv 2006.07527; INCREASE, arXiv 2302.02738; KITS, arXiv 2311.02565; UniSTOK, arXiv 2603.05301; DRIK, arXiv 2509.23631; AnchorGK, arXiv 2512.21569) is centralised. Unobserved "virtual sensors" are estimated from observed neighbours [I; search summaries].
- **Federated kriging:** I found no paper on federated kriging, or on imputing remote-region sensors at federated boundaries without communication [I; negative result from 2 searches].
- FedSTGNN (*Eng. Appl. of AI*, 2025) uses graph-based imputation of missing sensor values at edge servers, but that is intra-client missingness [I].
- Two framings are therefore available:
  - (a) FedProp as **federated boundary kriging** feeding an STGNN forecaster;
  - (b) an auxiliary task: evaluate how well remote sensors' readings are reconstructed (MAE of imputed vs true), which is a direct, interpretable measure of imputation quality. A large graph benchmark cannot offer that measure.
- **Caveat.** The imputed remote series is a deterministic function of local series. So the honest comparison is with an STGNN that keeps the cut edges with degree-corrected weights, and with FedHINT's learned proxy nodes. A learned "proxy" may beat a fixed harmonic mean. FedProp's claim must rest on accuracy per byte and simplicity, not only on raw accuracy [I].

### 2.4 Recommended protocol [I]
- **Datasets:** METR-LA (207 sensors), PEMS-BAY (325), PEMS04 (307) and PEMS08 (170). Optionally PEMS03 and PEMS07 [V for sizes of METR-LA and PEMS-BAY in FedeRICo and CNFGNN].
- **Partitions:**
  - geographic Voronoi or k-means on sensor coordinates (as in FedeRICo) with K ∈ {4, 8, 12, 16, 20};
  - METIS on the distance graph for comparability with subgraph-FL papers.
- **Backbones:** Graph WaveNet, STGCN, AGCRN or DCRNN, with 12→12 horizons.
- **Baselines:**
  - Local only.
  - FedAvg with cut edges dropped.
  - FedAvg with all edges and an oracle that shares remote features (upper bound).
  - CNFGNN.
  - FedGTP (code available).
  - FedHINT (check for code).
  - FedeRICo (if code is available).
  - Fed-CI.
- **Report:** MAE, RMSE and MAPE versus bytes communicated per round and in total, and wall-clock time.

---

## 3. Federated knowledge-graph embedding
- Papers covered:
  - FedE (arXiv 2010.12882; AAAI 2021 [I]);
  - FedR (Findings of EMNLP 2022, arXiv 2203.09553);
  - FedLU (arXiv 2302.02069; WWW 2023 [I]);
  - FedS (arXiv 2406.13225, entity-wise top-K sparsification);
  - PFedEG (arXiv 2406.11943).

  All are [I; search summaries plus memory].
- **Setting:** clients hold triple sets over **overlapping entity sets**. Cross-client information flows by aggregating the embeddings of shared entities or relations. There are no node input features; the embeddings are the parameters.
- **Is the missing-neighbour issue present?** Only weakly. An entity's relations that live on other clients are invisible, but the setting resolves this through overlap and embedding aggregation, not through edge cuts with known remote endpoints.
- **Relevance to FedProp:** low. FP needs observed features to propagate. A contrived variant could propagate learned embeddings into entities seen only as relation tails. That is closer to inductive KG completion, where well-established GNN methods already exist [I].
- **Recommendation:** skip, or mention in related work only.

---

## 4. Distributed, edge or vertical GNN inference and training with missing neighbours

### 4.1 Partition-parallel training that ignores or approximates cut edges [I; search summaries]
- **LLCG** (*Learn Locally, Correct Globally*, arXiv 2111.08202).
  - Local training ignores cut edges; a server-side correction follows.
  - Shows that ignoring cut edges in periodic-averaging parallel SGD loses accuracy, while global graph sampling restores it at a large communication cost.
- **CoFree-GNN** (arXiv 2308.03209). Communication-free training via vertex cut, which duplicates boundary nodes, plus degree-aware loss reweighting. Reports up to 10× speedup.
- **Randomized partitions** (arXiv 2305.09887). See §1.1.
- **Grappa** (arXiv 2602.01872, 2026). Gradient-only communication; each partition sees only local information.
- **Historical or stale embedding caching:** Sancus (VLDB J. 2024), and implicitly defined GNNs tolerant of asynchronous staleness (arXiv 2407.00494).
- **Fog and edge serving:** Fograph (arXiv 2307.01684), ACE-GNN (arXiv 2511.11586).

**Fit.** Moderate and strategically useful. FP imputation of halo or remote nodes is a plug-in alternative to:
- (a) dropping cut edges (LLCG local step);
- (b) duplicating nodes with their real features, as CoFree-GNN does; that needs real features, so it is not zero-communication;
- (c) using stale cached embeddings.

An **inference-time** experiment is cheap and broadens the claim: train centrally or federatedly, then run inference per partition with remote neighbours imputed by FP versus dropped, cached or exchanged. Ogbn-products and ogbn-papers100M give the scale evidence the current paper lacks. FedGraph already runs ogbn-papers100M with 195 clients [V]. Novelty risk is moderate: the distributed-systems community uses halo exchange and caching, not imputation, as far as I found [I].

### 4.2 Subgraph FL with embedding exchange (communication-heavy comparators, 2026)
- **Federated layer-wise exchange for anti-money-laundering** (arXiv 2605.06433, v2 Oct 2026) [V].
  - Synchronises node representations at every forward layer, and adjoints at every backward pass.
  - Proves equivalence to centralised training under shared parameters.
  - This is the "full-communication" end of the spectrum.
- **CE-FedGNN** (arXiv 2605.26243, May 2026) [V].
  - Infrequent exchange of aggregated node representations, with moving-average reuse and metric DP.
  - Achieves O(1/√T) convergence with O(T^{3/4}) communication complexity.
  - Tested on synthetic interbank AML data and citation networks.
- **DG-CoLearn** (arXiv 2605.31427, May 2026) [V]. Dynamic graphs; server-mediated embedding exchange that hides cross-client structure. Node classification and link prediction.

These give FedProp a natural "zero-communication end of the spectrum" positioning. The anti-money-laundering (AML) setting, with banks that know their own cross-bank transfers but not the counterparty's other accounts, matches FedProp's assumption exactly. FedLap also cites banking and AML as motivation [V].

### 4.3 Vertical graph FL
- Papers covered:
  - VFGNN (IJCAI 2022, arXiv 2005.11903);
  - GLASU (arXiv 2303.09531);
  - LASER-VFL (arXiv 2410.22564);
  - FedHF-Impute (arXiv 2605.16099).

  All are [I; search summaries].
- In this setting features are split by **columns** across parties, sometimes with different edge sets.
- FP imputes missing **rows** (nodes), so it does not apply directly.
- **Recommendation:** skip.

---

## 5. Graph-level tasks, dynamic graphs and heterophily

### 5.1 Graph-level FL
- **FedStar** (AAAI 2023, arXiv 2211.13009; code github.com/yuetan031/FedStar) [I]. Shares a structure encoder across clients, on 16 graph-classification datasets.
- **GCFL** (NeurIPS 2021) [I]. Clustered FL for graph classification.
- In both, clients own **whole disjoint graphs**, so there are no cross-client edges.
- FED-PUB states this directly: "Graph-level FL methods assume that different clients have completely disjoint graphs (e.g., molecular graphs)" [V].
- **Conclusion:** not relevant to FedProp. Confirmed.

### 5.2 Dynamic and temporal graphs
- Papers: FedLink (NeurIPS 2025 workshop) [I] and DG-CoLearn (arXiv 2605.31427) [V].
- DG-CoLearn notes that an earlier dynamic-graph FL approach "inherits the disjoint-subgraph assumption, ignoring cross-client edges entirely" [I; search summary].
- FP is cheap enough to rerun per snapshot. Warm-starting from the previous snapshot's solution makes it nearly free.
- **Fit:** moderate. **Risk:** the temporal-graph FL literature is thin and lacks standard partitioned benchmarks, so evaluation-design effort is high.

### 5.3 Heterophilous graphs
- FP and PCFI (ICLR 2023, arXiv 2305.16618) degrade under heterophily and under structured missingness.
- GAMM (arXiv 2602.08407) reports FP's MAE on Tolokers worsening by 35.3% under a harder mechanism. It names heterophilic graphs with missing-not-at-random mechanisms as the hardest regime [I; search summary].
- arXiv 2610.18113 (2026) shows propagation methods do worse when missingness follows the graph [I].
- Boundary missingness in subgraph FL is **exactly** graph-structured missingness: the missing nodes are the ones across a community cut. Reviewers aware of this will ask about it.
- FedStruct claims to be "the first SFL framework capable of handling heterophilic graphs" [I; search summary]. FedLap reports Chameleon results (FedLap 32.91% vs FedLap+ 53.53%) [V].
- OpenFGL includes Chameleon, Squirrel, Actor, Minesweeper, Tolokers, Roman-empire, Amazon-ratings and Questions [V].
- **Recommendation:** include at least Roman-empire, Amazon-ratings and Chameleon as a stress or limitation study. Consider a class-aware or signed variant, for example in the spirit of FSD-CAP (ICLR 2026, arXiv 2601.18938) [I].

---

## 6. Recent subgraph-FL work (2025–2026) relevant to positioning

| Work | Venue | Cross-client info | Comm. | Relevance |
|---|---|---|---|---|
| FedSage+ | NeurIPS 2021, arXiv 2106.13430 | Generates missing neighbours (NeighGen); generators are exchanged across clients [I] | High | Classic baseline |
| FedGCN | NeurIPS 2023, arXiv 2201.12433 | One pre-training round of aggregated neighbour features via the server, optionally with HE; 2-hop costs about twice 1-hop [I; search summary] | One round | Key baseline; closest "low-comm" competitor |
| FedDEP | arXiv 2401.04336 (SDM 2024 [I]) | Deep neighbour generation; prototype embedding sharing ("pseudo-FL") [I] | Medium | Baseline |
| FedStruct | ICLR 2025, arXiv 2402.19163 | Explicit global structure; no feature or embedding sharing [V] | Structure-level | **Must compare** |
| FedLog | ICLR 2025 | Missing-neighbour generator via graph mending [I] | Medium | Baseline candidate |
| FedLap / FedLap+ | NeurIPS 2025, arXiv 2510.25657 | Laplacian smoothing regulariser; interconnections **known**; FedLap+ uses an HE-protected decentralised Arnoldi step (O(r·K·n)), then FedAvg. Datasets: Cora, Citeseer, PubMed, Chameleon, Amazon Photo, ogbn-arxiv; 5/10/20 clients; random/Louvain/KMeans partitions. Baselines: FedSage+ (out of memory on arXiv), FED-PUB, FedGCN, FedStruct. Does **not** cite FP [V] | One-time offline step | **Must compare; closest in spirit (Laplacian/harmonic)** |
| FedGrAINS | SDM 2025, arXiv 2501.12592 | GFlowNet neighbour sampling as regulariser [V] | — | Minor |
| LLM4FGL | arXiv 2503.19455 | LLM generates neighbours locally on text-attributed graphs; collective feedback [V] | Low–medium | Related "local generation" |
| UAI 2025 conformal prediction with missing neighbours | PMLR v286 | VAE-based reconstruction of missing neighbours [I] | — | Uncertainty angle |
| MN-FGAGN (Sensors 2025); FedCGP (2026) | Journals | Federated generators [I] | — | Minor |
| CE-FedGNN; layer-wise exchange for AML; DG-CoLearn | arXiv 2026 | Embedding exchange [V] | High or periodic | Upper-bound comparators |

**Benchmarks into which FedProp could plug:**
- **OpenFGL** (github.com/xkLi-Allen/OpenFGL) [I for URL; V for content].
  - Easiest home for FedProp: it already ships FedSage+, FedDEP, FED-PUB, FedTAD and others.
  - Supports Louvain/Metis partitions, many homophilous and heterophilous datasets, and node, link and clustering tasks [V].
  - Needs a hook so clients retain remote-endpoint IDs of cut edges, since OpenFGL builds induced subgraphs [I].
- **FedGraph** (github.com/FedGraph/fedgraph) [I for URL].
  - Already models cross-client edges and communication costs, has FedGCN, and scales to papers100M [V].
  - Best for the "zero bytes versus FedGCN's pre-train bytes" plot and large-scale evidence.
- **FS-G:** lower priority (maintenance concerns) [I].

---

## 7. Ranked extension directions

Effort scale: S (≤ 1 week), M (2–4 weeks), L (> 1 month), assuming the existing FedProp code base.

| Rank | Direction | Why FedProp fits | Datasets and code | Evidence needed | Effort | Novelty risk | Recommendation |
|---|---|---|---|---|---|---|---|
| 1 | **Head-to-head in the "known cross-client edges" setting, at scale, inside OpenFGL or FedGraph** (not a new task, but a prerequisite) | Same assumption as FedLap (NeurIPS'25) and FedStruct (ICLR'25); FedProp is the zero-communication extreme | Cora, CiteSeer, PubMed, ogbn-arxiv, Amazon-Photo/Computers, ogbn-products, ogbn-papers100M; heterophilous Roman-empire, Amazon-ratings, Chameleon. Code: OpenFGL, FedGraph, FedLap (check release), FedStruct (code public [I]) | Accuracy vs bytes Pareto plot against FedGCN, FedSage+, FedStruct, FedLap+, FED-PUB, FedAvg-drop and FedAvg-oracle. Ablation: zero-fill, degree fix only, closed-form mean versus iterative FP. Client sweep 5–100+ | M | Low (required) | **Do first.** Without FedLap and FedStruct, reviewers will reject the novelty claims |
| 2 | **Federated spatio-temporal (traffic) forecasting** | Central problem is "missing inter-client dependency" at region boundaries; road topology and boundary adjacency are plausibly known; traffic is smooth (harmonic prior holds); competitors pay per-round or per-batch communication | METR-LA, PEMS-BAY, PEMS03/04/07/08 (public). FedGTP code [V]; CNFGNN code (gitee/GitHub [I]); FedHINT and FedeRICo code unknown | MAE/RMSE/MAPE vs bytes; K = 4–20 Voronoi or METIS partitions; reconstruction MAE of imputed boundary sensors; beat FedAvg-drop clearly and approach FedGTP at about 0 extra bytes; compare FedHINT proxy nodes | M–L | Medium. FedHINT (AAAI'26) is a zero-node-data proxy approach; none found using known boundary edges with harmonic imputation [I] | **Strongly recommended.** Best "beyond node classification" story with a real application |
| 3 | **Cross-client link prediction** (held-out edges whose endpoints sit on different clients) | FP gives remote endpoints features, so cut edges can be scored locally with zero communication; existing subgraph-FL link prediction ignores cross-client edges | Planetoid, ogbn-arxiv (FED-PUB style); ogbl-collab and ogbl-citation2 partitioned with METIS; FedGraph's Foursquare | New protocol: hold out known cut edges and sample negatives from the remote frontier. AUC/Hits@K vs FedAvg-drop, FedGCN and oracle | M | Low–medium (no protocol found [I]) | **Recommended** as a second task; also defines a new benchmark protocol |
| 4 | **Partitioned or edge inference, and distributed training at scale** (no FL) | FP replaces halo exchange, caching or cut-edge dropping at train or inference time | ogbn-products, ogbn-papers100M (FedGraph handles 195 clients); compare LLCG, CoFree-GNN, stale-cache approaches | Inference accuracy vs bytes and latency per partition; scaling curves | M | Medium (systems community may see it as a heuristic) | **Recommended as scale evidence**, possibly an appendix |
| 5 | **AML or financial transaction graphs** (cross-bank edges known locally) | Exact match with the assumption; FedLap and the 2026 AML papers use this motivation [V] | Synthetic interbank AML (IBM AMLworld [I]); Elliptic [I] | Illicit-node F1/AUC, with cross-bank patterns only detectable across the boundary | M | Medium (2026 AML-FL papers active) | Optional; strong narrative, but label imbalance is hard |
| 6 | **Heterophily robustness** (stress test, possibly a class-aware variant) | Boundary missingness is graph-structured, FP's known weak spot | OpenFGL heterophilous sets | Show where FedProp fails, and a fix (class-aware or learned-weight propagation) | S–M | Low | **Do as limitation and ablation** |
| 7 | **Dynamic graphs** (snapshot FP, warm start) | Imputation is cheap per snapshot | No standard partitioned benchmark; FedLink and DG-CoLearn code status unknown | New protocol needed | L | Medium | Defer |
| 8 | **Cross-silo recommendation** | Remote users or items lack attributes; only works with side features | MovieLens with genres, Amazon-Book; FedPerGNN baseline | Ranking metrics; third-party-server comparison | L | Low | Defer |
| 9 | Federated KG embedding | Entity overlap rather than edge cuts; no input features | FB15k-237 / NELL splits from FedE | — | L | — | **Skip** |
| 10 | Graph-level FL (FedStar, GCFL), vertical graph FL | No cross-client edges (graph-level), or column-split features (vertical) | — | — | — | — | **Skip** (state as out of scope) |

---

## 8. Suggested framing for a revised paper [I]
- **Title-level claim:** "Zero-communication boundary completion for partitioned graph learning", rather than "a new subgraph-FL algorithm".
- **Theory:**
  - Harmonic extension is the minimum-Dirichlet-energy completion given the local view.
  - State the closed form when remote–remote edges are unknown.
  - Relate it to FedLap's global Laplacian regulariser: same objective family, local versus global Laplacian.
  - Bound the gap between local-harmonic and true remote features under a smoothness or SBM assumption, analogous to FedGCN's SBM convergence–communication analysis.
- **Empirics:**
  - (i) Node classification at scale with the full 2025 baseline set;
  - (ii) traffic forecasting (new task, Pareto in bytes);
  - (iii) cross-client link prediction (new protocol);
  - (iv) heterophily limitations.

---

## References (arXiv IDs or venues)
- Rossi et al., Feature Propagation, LoG 2022, arXiv 2111.12128.
- PCFI, ICLR 2023, arXiv 2305.16618.
- GAMM, arXiv 2602.08407.
- arXiv 2610.18113 ("When Missingness Follows the Graph").
- FSD-CAP, ICLR 2026, arXiv 2601.18938.
- FedSage+, NeurIPS 2021, arXiv 2106.13430.
- FedDEP, arXiv 2401.04336.
- FedGCN, NeurIPS 2023, arXiv 2201.12433.
- FED-PUB, ICML 2023, arXiv 2206.10206.
- FedStruct ("Decoupled Subgraph FL"), ICLR 2025, arXiv 2402.19163.
- FedLap, NeurIPS 2025, arXiv 2510.25657.
- FedGrAINS, SDM 2025, arXiv 2501.12592.
- LLM4FGL, arXiv 2503.19455.
- SpreadFGL, arXiv 2407.11085.
- CE-FedGNN, arXiv 2605.26243.
- Federated layer-wise exchange for AML, arXiv 2605.06433.
- DG-CoLearn, arXiv 2605.31427.
- PACE, arXiv 2609.04832.
- Conformal prediction for FedGNNs with missing neighbours, UAI 2025 (PMLR v286).
- OpenFGL, PVLDB 18 / VLDB 2025, arXiv 2408.16288.
- FedGraph, arXiv 2410.06340.
- FederatedScope-GNN, KDD 2022, arXiv 2204.05562.
- FedLink, NeurIPS 2025 workshop.
- FedGNN, arXiv 2102.04925.
- FedPerGNN, *Nature Communications* 2022, doi 10.1038/s41467-022-30714-9.
- FedGRec, arXiv 2505.18177.
- LP-GCN, arXiv 2412.01141.
- GNN4FR, arXiv 2308.01197.
- CNFGNN, KDD 2021, arXiv 2106.05223.
- FedGTP, KDD 2024, doi 10.1145/3637528.3671613.
- FUELS, AAAI 2025, arXiv 2404.03702.
- FedHINT, AAAI 2026, doi 10.1609/aaai.v40i34.40130.
- FedSTGD, arXiv 2511.10434.
- Fed-CI, arXiv 2508.04517.
- Graph-based aggregation for traffic, arXiv 2507.09805.
- FedDis, arXiv 2601.22578.
- FedeRICo, arXiv 2609.20026.
- FedASTA, arXiv 2405.13090.
- IGNNK, arXiv 2006.07527.
- INCREASE, arXiv 2302.02738.
- KITS, arXiv 2311.02565.
- LETC, arXiv 2210.11780.
- UniSTOK, arXiv 2603.05301.
- DRIK, arXiv 2509.23631.
- FedE, arXiv 2010.12882.
- FedR, arXiv 2203.09553.
- FedLU, arXiv 2302.02069.
- FedS, arXiv 2406.13225.
- PFedEG, arXiv 2406.11943.
- LLCG, arXiv 2111.08202.
- CoFree-GNN, arXiv 2308.03209.
- Randomized partitions, arXiv 2305.09887.
- Grappa, arXiv 2602.01872.
- Asynchronous implicit GNNs, arXiv 2407.00494.
- Fograph, arXiv 2307.01684.
- ACE-GNN, arXiv 2511.11586.
- VFGNN, arXiv 2005.11903.
- GLASU, arXiv 2303.09531.
- LASER-VFL, arXiv 2410.22564.
- FedStar, AAAI 2023, arXiv 2211.13009.
