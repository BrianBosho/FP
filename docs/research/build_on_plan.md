# FedProp: building on existing code, and demonstrating the power (2026-12-18)

Sources: four surveys run on 2026-12-18:
- the FedGraph library code;
- public federated-graph-learning, traffic and banking code and datasets;
- the empirical record of FedGCN, FedGAT and peer papers;
- the existing FedProp material (see *FedProp directions already explored*).

The repos are cloned read-only under `/sharedscratch/bkipkiru/fedprop/ext/`.

## 1. Why weak-looking papers get accepted in this area
- **FedGCN** (NeurIPS 2023, poster):
  - Beats FedSage+ by 0.1–0.8 points (Cora 0.810 vs 0.803; products 0.705 vs 0.704).
  - It was accepted for a framing (the communication vs convergence trade-off over 0/1/2 hops), a theorem (convergence gap ‖I_local − I_glob‖², worked out on an SBM), communication accounting with homomorphic encryption, and one large graph (ogbn-products, 5 clients).
  - A retrievable review (weak accept) criticised the small datasets, strict assumptions, the method being "essentially SGC", and the assumption of known cross-client edges.
- **FedGAT** is on arXiv only (2412.16144) and uses Planetoid graphs only. Its code is a stale branch of the FedGraph library.
- **The FedGraph library paper** is a NeurIPS 2025 workshop poster. The library's committed FedAvg logs are under-tuned (Cora about 0.60).
- **FedStruct** (ICLR 2025) and **FedLap** (NeurIPS 2025) were accepted at about parity accuracy. FedLap loses to FedGCN-2hop on 4 of 6 datasets. Their contribution is a new axis (privacy, heterophily, scalability) plus a theorem.
- **OpenFGL** (VLDB 2025), an independent benchmark, finds:
  - FedAvg is a strong baseline;
  - method gains are usually 1–3 points;
  - on heterophilic graphs, federated learning is often worse than training locally;
  - several methods run out of memory on ogbn-products.
- **Lesson.** Reviewers reward a new axis that is proved and accounted for, at parity accuracy, with one scale point and fair baselines. FedProp's axis is zero communication and no cryptography. What remains is to prove it and show it at scale and in harder regimes.

## 2. Building on, rather than competing with, FedGCN and FedGAT
1. **The FedGraph library** (BSD-2, PyG + Ray; FedGCN 0/1/2-hop, FedGCN-v2 with encryption, low-rank compression and DP; FedGAT on a branch).
   - FedGCN's single exchange happens in `run_NC` (`federated_methods.py`). Clients compute `get_local_feature_sum()` and the server sums the results and returns them via `load_feature_aggregation()`.
   - FedProp replaces that call with a local propagation. Effort is about 1–2 days, plus about 0.5 day for an environment. We get one harness, the same splits, their accounting monitor, and their ogbn-products and papers100M partitions.
   - The authors' active work (FedGCN-v2) makes the exchange cheaper or private; FedProp removes it. These are complementary points on one curve.
   - **Hybrid, "pay one round, impute the rest":**
     - Download exact aggregates for owned nodes only and impute the remote rows.
     - Or use FedGCN's exact remote-neighbour sums as linear constraints during propagation. That gives exact values for remote nodes with a single owned neighbour.
     - This is a new point between FedProp (0 bytes) and FedGCN.
   - **Fairness notes:**
     - FedGraph's communicate graph includes halo–halo edges, like our `induced` model.
     - Its `sym`/`row` normalisation uses local degrees (inferred from the code, not tested).
     - Retune its baselines before comparing.
     - Target the `gcn_v2-merge-prep` branch or wait for the merge (main rejects 1-hop).
2. **The theorem that builds on FedGCN.** Bound FedProp's error in the quantity FedGCN's Theorem 5.6 depends on, ‖I_local − I_glob‖². Work it out on the same SBM as FedGCN's Table 1, and show how it scales with homophily, client count and cut ratio. Compare the propagators inside the same bound. This makes the operator analysis part of the main theory, not a side study.
3. **OpenFGL** (MIT, PyG): 18 baselines (FedSage+, FedDEP, FedTAD, FedGTA, AdaFGL, FED-PUB and others), Louvain and METIS splits, and datasets including Computers, Photo, ogbn-arxiv/products, Reddit, Flickr, Chameleon, Actor, Amazon-ratings, Roman-empire, Tolokers, Questions and Minesweeper.
   - Add `flcore/fedprop`, keeping halo nodes in `data/simulation.py`. Effort is moderate.
   - One table then covers both the larger graphs and the heterophilic ones.
4. **The FedStruct and FedLap repos** (PyG): the strongest heterophily-capable comparisons, with their own FedGCN, FED-PUB and FedSage versions and the heterophilic loaders.

## 3. Heterophily: where others are weak
- "Most methods do not handle it" is true for FedGCN, FedGAT, FedSage+, FED-PUB, FedTAD and FedGTA (OpenFGL confirms this).
- It is **not** true as a novelty claim. FedStruct, FedHERO, FedIIH, AdaFGL and FedSpray all target heterophily. Typical numbers: FedStruct on Chameleon 52.6 against FedSage+ 36.3; FedHERO on Chameleon 55.6 against FedAvg 38.7.
- Our earlier runs found full features *worse* than 0-hop on Texas and Roman-empire. The realistic and defensible claim:
  - filling **never hurts**, because the theory predicts its sign and switches it off or flips the filter where neighbours disagree;
  - it **helps where predicted**;
  - all at zero bytes.
- Large heterophilic stress tests: arxiv-year (easy to build from ogbn-arxiv) and snap-patents (LINKX).

## 4. Scale
- ogbn-arxiv: done.
- ogbn-products: feasible on ecegpu (L4 24 GB, 230 GB RAM). FedGraph also publishes products and papers100M partitions.
- **Amazon Computers:** our earlier negative (diffusion 0.68 vs 0-hop 0.847) must be diagnosed first. OpenFGL reports FedAvg at 89.1 on Computers, so 0.68 looks like a bug or a feature-scale problem rather than a limit of the method.

## 5. Real-world applications
- **Banking / AML.**
  - IBM AMLworld (Kaggle, CDLA; HI-Small 515K accounts and 5M transactions; edge classification scored by minority-class F1). Baseline code: IBM Multi-GNN (Apache-2.0); Multi-PNA reaches F1 64.6 on HI-Small.
  - **Prior work:** *Pricing Cross-Bank Context in Federated AML* (arXiv 2610.35996, Oct 2026, no code). It estimates remote account states locally from transactions both banks already record (its "observable baseline"), and finds that this gives the largest gain. Sharing two counts per account adds more; sharing exact remote states helps only in some regimes.
  - This **supports the premise** and **takes the simplest version**. We build on it with multi-hop harmonic or propagation imputation, the theory, and the frontier, on the same data and silo counts.
- **Traffic.**
  - FedGTP (KDD 2024; METR-LA, PEMS-BAY, PeMSD4/7/8; METIS splits) and FedHINT (AAAI 2026, PEMS08) both have public code. Plug in propagation of boundary sensors over the road graph, with zero bytes, in place of the server exchange.
  - Fed-CI (arXiv 2508.04517) avoids communication by dropping the cross-client spatial dependence, which gives a natural three-way comparison: drop (Fed-CI), impute (FedProp) and exchange (FedGTP/FedHINT).
  - There is no federated kriging code, but centralised kriging code exists (KITS).

## 6. Proposed programme
1. **FedGraph integration**, then FedProp vs FedGCN (0/1/2-hop) vs FedGAT, in their own code, on their splits, through ogbn-products, with their accounting. Then the hybrid.
2. **Diagnose the Amazon Computers negative.** Then add the OpenFGL integration and the heterophilic and large-graph table against its 18 baselines.
3. **Theory**: FedProp's error inside FedGCN's convergence gap, on an SBM, with the operators compared; plus a sign condition for heterophily.
4. **One real application:** AML first (public data, Apache-licensed baseline code, a fresh paper that supports the premise), then traffic.
