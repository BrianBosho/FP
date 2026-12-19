# FedProp paper: experiment map

Status as of 2026-12-18.  This maps each part of the paper to the table or figure it needs, the
study and config that produce it, and where the runs stand.  Result numbers are copied from
`scripts/analysis/propagator_report.py` and will change as the runs finish.

## The claim the experiments must support

**Working title:** *Propagators for federated subgraph learning: what a client can infer about
its neighbours without asking.*

1. **Headline.** A client can impute the features of remote neighbours from what it already has
   (its own nodes and the edges that touch them) by boundary-reset propagation.  This needs no
   feature exchange, no extra rounds and a few seconds of local computation.  It closes a large
   part of the gap between zero-fill and true remote features (the FedGCN-style oracle).
2. **The condition.** How much it closes depends on what the client knows about the remote side:
   the *knowledge model*.  With the induced subgraph (remote–remote edges known) the gain is
   large; with leaf graphs (only the client's own edges) it shrinks, and on some datasets it
   vanishes.  The paper must state this plainly; it is also the most interesting result.
3. **The framework.** Every method is a choice of propagator × placement × communication ×
   knowledge.  FedProp, FedGCN, FedSage+ and zero-fill are points in that space.  The error
   decomposition (reconstruction error, structure error, training error) explains the ordering.
4. **The boundaries.** Where propagation does not help: heterophilic graphs (S4) and leaf
   knowledge.  Where it does: homophilic graphs with dense boundaries, at every scale tested (S3).

## Protocol (shared by every study)

* Dirichlet label partition over all nodes, 10 clients, β ∈ {1 (non-IID), 10000 (≈IID)}, L = 1.
* Every client trains on all of its owned nodes' labels in the split; evaluation is the
  client-macro accuracy on owned test nodes (primary) and global accuracy (secondary).
* Model selection on client-macro validation loss; early stopping.
* Planetoid: GCN 2×16, SGD lr 0.5, Ray clients.  ogbn-arxiv: GCN 3×256 + BatchNorm, Adam 1e-3,
  sequential clients.  ogbn-products: GraphSAGE 3×256 + BatchNorm, Adam 3e-3, SpMM
  (`sparse_adjacency: true`).  Heterophily: GCN 2×64, Adam 1e-2.
* Results: `/sharedscratch/bkipkiru/fedprop/v2/<study>/<config>/run_*/result.json`; W&B
  `bosho/fedprop-v2`, group = study.

## Paper sections → evidence

| § | Paper element | What it shows | Study / config | Runs | Status |
|---|---|---|---|---|---|
| 1 | Fig. 1 (teaser) | Accuracy gap closed against remote-feature bytes exchanged: FedProp at 0 bytes, the oracle at the full payload | S0 + S3 | from below | waits on S3 |
| 4.1 | Table 1 (main) | 0-hop, zero fill, client mean, FedProp (adj, rw, diffusion), oracle on Cora, Citeseer, Pubmed, arxiv, products; β ∈ {1, 10000}; 10 seeds (5 arxiv, 3 products) | `s0_anchor/*`, `s3_scale/arxiv_*`, `s3_scale/products_*` | 360 + 120 + ~54 | S0 Cora/Citeseer done; Pubmed rerunning; arxiv queued; products pilot queued |
| 4.2 | Table 2 (knowledge) | Induced vs leaf for every fill; gap closed in each | `s1_mechanism/*_knowledge`, `s3_scale/arxiv_knowledge_*`, `s3_scale/products_knowledge` | 840 + 100 + 48 | S1 Citeseer/Pubmed running |
| 4.3 | Table 3 (mechanism) | Is the gain imputation or something cheaper? Controls: anonymous stub (copy own boundary features), degree only, self-loop reweight, known-neighbour mean | `s1_mechanism/*_local`, `*_owned` | 300 | queued (deprioritised) |
| 4.4 | Fig. 2, Table 4 (propagators) | Operators compared: one-step adjacency, harmonic (exact), FedProp adjacency (symmetric), random walk, diffusion; accuracy vs seconds | S1 knowledge + `propagator_report.py` | (in S1) | first report produced |
| 4.5 | Table 5 (centring) | Feature centring before propagation: a one-vector secure aggregation | S1, S4 (`feature_centering: none/global`) | (in S1, S4) | early numbers below |
| 4.6 | Table 6 (heterophily) | Roman-empire, Amazon-ratings, Minesweeper, Actor: does propagation help, hurt, or do nothing? | `s4_heterophily/*` | 480 | queued (nice 100) |
| 4.7 | Table 7 (cost) | Propagation seconds, peak memory, remote bytes per dataset and operator | `cost` block in every v2 `result.json` | — | collected automatically |
| 5 | Theory figures | Error decomposition; reconstruction signal vs noise of the imputed features | analysis script (to write) | — | not started |
| A | Appendix | Per-client tail accuracy, β sweep, L = 2, diffusion t | S0 extras, later | — | later |

Texas and Wisconsin (183 and 251 nodes) are downloaded but too small for ten clients; they are
left out.  Minesweeper has two classes, so at β = 1 some clients get no training nodes (the CPU
smoke failed there); it runs at β = 10000 only.  The other three run at β = 1.

## Jobs on ecegpu (frozen commits under `/sharedscratch/bkipkiru/fedprop/code/<commit>`)

| Job | Study / config | Commit | Notes |
|---|---|---|---|
| 318851, 318852 | S0 Pubmed β=1, β=10000 | 4b8e97e | rerunning after a GPU loss on cyh-c0-gpu000 |
| 318885–318887 | S1 knowledge (Pubmed, Citeseer, Cora) | a06f34f | the decisive leaf vs induced runs |
| 318888–318893 | S1 local / owned controls | a06f34f | nice 200 so the scale jobs start first |
| 319015, 319016 | S3 arxiv knowledge β=10000, β=1 (50 runs each) | 8511186 | 3-day limit, 64 GB |
| 319017 | S3 arxiv 0-hop + diffusion (20 runs) | 8511186 | |
| 319014 | ogbn-products download (CPU) | — | OGB asks to confirm downloads over 1 GB; answered in the job |
| 319018 | S3 products pilot (3 runs × 3 rounds, L4, 200 GB) | 8511186 | after the download; sizes the full products panel |
| 319019 | S4 smoke (CPU, 2 rounds) | working tree | passed on Roman-empire, Amazon-ratings, Actor; Minesweeper failed at β = 1 |
| 319023–319026 | S4 heterophily, one job per dataset (120 runs each) | da2751c | nice 100: after arxiv and S1 knowledge, before the S1 controls |

The QOS allows 4 GPUs per user, so jobs run four at a time.

## Early results (propagator report, 448 runs)

Client-macro accuracy, %, mean over seeds (n in brackets).

**S0, Cora β=1 (10 seeds):** zero fill 71.4, client mean 73.1, FedProp adjacency 77.3 (+5.9 ±
0.7 paired, 10/10 seeds), diffusion 75.8, oracle 81.5.  FedProp closes 0.59 of the gap.
At β=10000: +5.7 paired, gap closed 0.39.

**S1, Citeseer β=1 (2–3 seeds):**

| Fill | Induced | Leaf |
|---|---|---|
| Zero fill | 65.2 | 66.1 |
| FedProp adjacency | 68.1 | 66.1 |
| FedProp random walk | 68.3 | 65.7 |
| Oracle | 71.4 | 71.0 |

Under leaf knowledge the gain is gone on Citeseer (gap closed ≈ 0).

**S1, Pubmed β=1 (1 seed so far), with global feature centring:**

| Fill | Induced | Leaf |
|---|---|---|
| Zero fill | 80.3 | 80.4 |
| FedProp adjacency | 83.3 | 81.2 |
| FedProp random walk | 82.9 | 81.7 |
| Harmonic (exact) | 82.9 | 81.8 |
| Oracle | 81.7 | 81.3 |

On Pubmed, FedProp beats the oracle, and still gains under leaf knowledge.  Two things to check
before this goes in the paper:

* Without centring, Pubmed training is unstable (S0 β=1 sd 6.8 points on zero fill).  Centring
  lifts zero fill from 72.4 to 80.3.  Centring may belong in the protocol for every method.
* Imputed features beating true features means the imputation also smooths (denoises), not only
  reconstructs.  The reconstruction-signal analysis (§5) must separate the two.

**Cost.** Adjacency and random-walk propagation take 1–3 s for the whole federation against
20–75 s of training.  Diffusion takes 10–80 s and is never better.

## What decides the story

* If leaf knowledge keeps a gain on arxiv and products (S3), the headline is "zero communication
  at scale, under the weaker knowledge model".
* If the gain needs induced knowledge everywhere, the headline becomes "what the client knows
  about the remote side is worth N points; propagation turns structure into features".  Then the
  contribution is the framework and the knowledge-model analysis, with FedProp as its cheapest
  point.
* S4 tells us whether to claim anything on heterophilic graphs, or to state it as a limit.

## Reproduce the analysis

```bash
V=/sharedscratch/bkipkiru/fedprop/v2
python scripts/analysis/propagator_report.py $V/s0_anchor $V/s1_mechanism $V/s3_scale $V/s4_heterophily \
    --out $V/_reports/propagators
```

Writes `propagator_report.md`, `propagator_cells.csv` (cell × method) and `propagator_runs.csv`.
