# FedProp — Experiments & Results: Organization Plan + Template

*For the TMLR submission. Two parts: (A) the organizing logic and asset inventory, (B) a fill-in-ready markdown skeleton.*

---

# PART A — How to organize it

## A.1 The governing principle

The results section is a **communication-accuracy tradeoff characterization, not an accuracy ranking**. Every main-text asset must earn its place by supporting one of the four core claims:

- **C1 — Recovery:** local propagation recovers most of the missing-neighbor gap.
- **C2 — Efficiency:** it does so at *zero* additional inter-client communication, unlike baselines.
- **C3 — Backbone-agnosticism:** the gains transfer across GNN backbones (GCN → GAT).
- **C4 — Honest failure mode:** it degrades on heterophily, exactly as the theory's irreducible-error term predicts.

If an asset doesn't serve C1–C4, it goes to the appendix.

## A.2 Main-text vs appendix split (the rule)

**Main text** = the minimum set of tables/figures that establishes C1–C4 with statistical credibility.
**Appendix** = everything a skeptical reviewer needs to *verify* or *reproduce*, but that would slow the argument: full hyperparameters, per-seed numbers, secondary ablations, cross-protocol-family baselines, and exhaustive per-dataset breakdowns.

One exception worth stating up front: the **reproducibility detail block** (final hyperparameters, exact Dirichlet partition procedure, client/round counts, diffusion order, stopping criterion) belongs in **main text**, because TMLR reviewers check the manuscript itself, not just the OpenReview checklist. A condensed version goes in the protocol section; the exhaustive tables go to the appendix.

## A.3 The 8-part results flow (argument-first ordering)

| § | Subsection | Serves | Lead asset |
|---|---|---|---|
| 7.1 | Experimental protocol (condensed) | setup | Protocol table |
| 7.2 | **Communication-accuracy tradeoff** | **C2** | **Scatter (lead figure)** |
| 7.3 | Main results — GCN backbone | C1 | Main accuracy table + Recovery% |
| 7.4 | Backbone-agnostic validation | C3 | FedProp-GAT vs FedGAT table |
| 7.5 | Robustness (non-IID sweep / scale) | C1, C2 | β-sweep figure + gap-closed bars |
| 7.6 | Heterophilic failure mode | C4 | Texas/Wisconsin table tied to error terms |
| 7.7 | Ablations (operators, iterations) | support | Ablation table |
| 7.8 | Error-decomposition discussion | theory↔empirics | Measured T1/T2/T3 vs accuracy |

Note the ordering: **tradeoff figure leads, accuracy table follows.** This frames the paper as an efficiency story FedProp uniquely wins, not an accuracy contest it sometimes loses.

## A.4 What goes where — master asset inventory

Legend for data-readiness: ✅ ready · ✍️ write-up only (data exists) · ⏳ needs new run.

### Main text

| ID | Asset | Type | Placement | Supports | Status |
|---|---|---|---|---|---|
| Tbl 1 | Main accuracy, 6 datasets, GCN, + **Recovery%** | table | §7.3 | C1 | ✍️ (Amazon rows to add) |
| Tbl 2 | Communication efficiency (bytes/round, total) + Recovery% | table | §7.2 | C2 | ✍️ (from FedGraph logs) |
| Tbl 3 | FedProp-GAT vs FedGAT (Planetoid) | table | §7.4 | C3 | ✍️ (promote from appendix) |
| Tbl 4 | Heterophilic results + measured error terms | table | §7.6/7.8 | C4 | ⏳ (β=10 condition) |
| Fig 1 | **Communication-accuracy scatter** (acc vs total bytes, one pt/method) | figure | §7.2 | C2 | ✍️ |
| Fig 2 | β-sweep (accuracy vs non-IID level) | figure | §7.5 | C1 | ✅ |
| Fig 3 | Gap-closed bars (consistent 3 conditions/dataset) | figure | §7.5 | C1 | ✅ |
| Box | Reproducibility detail block | prose | §7.1 | repro | ✍️ |

### Appendix

| ID | Asset | Type | Appendix § | Why appendix | Status |
|---|---|---|---|---|---|
| A | Full convergence proof + error-decomposition proof | proof | A | depth | ✅ |
| B | Full hyperparameter tables, per dataset | table | B | reproducibility detail | ✍️ |
| C | Exact Dirichlet partition procedure (β, seeds, client counts) | table | C | reproducibility detail | ✅ |
| D | Per-seed / std-dev breakdowns | table | D | rigor backup | ⏳ (multi-seed centralized) |
| E | **Cross-protocol-family table** (FedSage+/FedDEP, Louvain+inductive) + **family disclaimer** | table | E | methodologically not directly comparable | ⏳ (FedSage+ run) |
| F | Full operator ablation + PE variants (high-variance) | table | F | secondary; PE removed from main | ✍️ (relabel β) |
| G | Propagation-overhead timing table | table | G | secondary | ✍️ |
| H | Imputation-quality data (MSE etc.) | table | H | secondary | ✍️ (from companion JSON) |

## A.5 Hard rules to bake in
- **β convention:** β=10,000 = IID, β=10 = non-IID. Audit every caption/table.
- **Protocol mismatch:** FedProp non-IID uses β=10; FedGCN/FedGAT use β=1 → explicit disclaimer in §7.3 and Tbl 1 caption.
- **Family separation:** FedSage+/FedDEP (Louvain+inductive) NEVER in the main accuracy table — appendix E only, with disclaimer.
- **Baseline attribution:** state that FedGCN numbers come from Ambekar et al. (FedGAT paper), not the original.
- **PE variants:** out of main tables (high variance, e.g. 0.738 ± 0.193); appendix F only.
- **Recovery% / GapClosed:** define once, note its selection-bias caveat, report std devs.

---

# PART B — Fill-in markdown template

Copy from here down. Replace `[…]` placeholders. `‹status›` tags are for you, delete before submission.

```markdown
## 6. Experimental Protocol

### 6.1 Datasets
We evaluate on [6] datasets spanning homophilic and heterophilic regimes:
Cora, Citeseer, Pubmed, OGBN-Arxiv, Amazon-Computers, Amazon-Photos
(homophilic) and Texas, Wisconsin (heterophilic).

| Dataset | |V| | |E| | Feat | Classes | Homophily h | Split |
|---|---|---|---|---|---|---|---|
| Cora | … | … | … | 7 | high | transductive (Planetoid) |
| … | | | | | | |

### 6.2 Federated partitioning
Subgraphs are induced by **label-Dirichlet partitioning** with concentration β
over [10] clients. Convention: **β=10,000 → IID, β=10 → non-IID.**
Splits are transductive (fixed Planetoid). [Describe boundary-node induction.]

### 6.3 Information model
Default operating mode is [L=1 / L=2]. Under L=1, propagation uses only local
structure and boundary incidence (zero inter-client communication). Under L=2,
[one-time topology setup; not per-round; included/excluded from cost figures].

### 6.4 FedProp variants and operators
- FedProp (Adj): normalized adjacency operator.
- FedProp (Diff): diffusion / heat-kernel operator, Taylor order [K].
- Propagation runs T=[50] iterations with boundary reset; stopping criterion: [residual < ε].
- Reference points: FedProp-Zero (no imputation) and FedProp-Full (full-graph oracle).

### 6.5 Baselines
Same-protocol (Dirichlet + transductive): FedAvg, FedProx, FedGCN, FedGAT.
[Disclaimer: FedGCN/FedGAT numbers are at β=1; FedProp non-IID is β=10 — see §7.3.]
[Disclaimer: FedGCN figures sourced from Ambekar et al. (FedGAT), not the original.]
Different-protocol (Louvain + inductive): FedSage+, FedDEP — reported separately
in Appendix E and NOT directly comparable.

### 6.6 Reproducibility detail block  ‹main text — do not move to appendix›
Backbone: [GCN 2-layer, hidden 16] / [GAT 8 heads × 8].
Optimizer: [Adam lr=…, wd=5e-4]. Early stopping patience [10]. Seeds: [10].
Diffusion approximation order: [K]. Propagation iterations: T=[50].
Dirichlet β ∈ {10, 10000}; partition seeds: […]. Full tables in Appendix B–C.

---

## 7. Results

### 7.1 Protocol recap and metrics
We report mean ± std over [10] seeds. **Recovery% (GapClosed)** =
(Acc_FedProp − Acc_Zero) / (Acc_Centralized − Acc_Zero), the fraction of the
missing-neighbor gap recovered. [State the selection-bias caveat for GapClosed.]

### 7.2 The communication–accuracy tradeoff   ‹LEAD — serves C2›
[Figure 1: scatter, x = total inter-client bytes (log), y = accuracy, one point
per method. FedProp in the top-left (high acc, zero added bytes) quadrant.]

[Table 2: per-round and total communication, with Recovery%.]

FedProp attains [X]% recovery at **zero additional inter-client communication**,
while [FedGCN/FedGAT] require [N] bytes/round to reach comparable accuracy.

### 7.3 Main results: GCN backbone   ‹serves C1›
[Table 1: accuracy on all 6 datasets, IID and non-IID, with Recovery% column.
Rows: Centralized, FedProp-Full (oracle), FedAvg, FedGCN, FedGAT, FedProp-Adj,
FedProp-Diff, FedProp-Zero. PE variants excluded — see Appendix F.]

‹β disclaimer in caption›. On [datasets], FedProp recovers [68–140]% of the gap.
[Handle cases where FedProp ≥ FedProp-Full explicitly.]

### 7.4 Backbone-agnostic validation   ‹serves C3›
[Table 3: FedProp-GAT vs FedGAT on Planetoid.] The recovery effect persists
under a GAT backbone, confirming the method is operator- and backbone-agnostic.

### 7.5 Robustness to non-IID severity and scale   ‹serves C1, C2›
[Figure 2: accuracy vs β.] [Figure 3: gap-closed bars — consistent 3 conditions
per dataset: β=10 non-IID L=1, β=10000 IID L=1, β=10000 IID L=2; OGBN-Arxiv uses
β=1 non-IID L=1 in place of β=10.] [Optional: >20-client Amazon scale study.]

### 7.6 Heterophilic failure mode   ‹serves C4›
[Table 4: Texas/Wisconsin.] FedProp degrades under heterophily, consistent with
the Dirichlet-smoothness assumption. We quantify this via the irreducible
heterophily term (Term 3) rather than treating it as an unexplained loss.

### 7.7 Ablations   ‹support›
[Table: operator choice (Adj vs Diff), iteration count T, L=1 vs L=2.]
Full operator sweep and PE variants in Appendix F.

### 7.8 Connecting theory and practice: the error decomposition   ‹theory↔empirics›
[Table/figure: measured Term 1 (convergence), Term 2 (boundary bias),
Term 3 (irreducible heterophily) against accuracy.] The decomposition predicts
where FedProp succeeds (homophilic, low Term 3) and fails (heterophilic).

---

## Appendix

### A. Full proofs
Convergence (Banach fixed point, ρ(P_UU)<1) and the three-term error decomposition.

### B. Full hyperparameters per dataset
[Exhaustive tables.]

### C. Exact partitioning procedure
[Dirichlet β values, seeds, client counts, boundary induction.]

### D. Per-seed results and standard deviations
[Including multi-seed centralized baselines. ‹needs runs›]

### E. Cross-protocol-family comparison   ‹DISCLAIMER REQUIRED›
FedSage+ and FedDEP use Louvain partitioning with inductive 60/20/20 splits,
which is NOT directly comparable to our Dirichlet + transductive protocol.
We report them here for context only. [Table.] [FedSage+: 1 local epoch/round.]

### F. Full operator ablation and PE variants
[All operators; PE variants flagged for high variance, e.g. [0.738 ± 0.193].]

### G. Propagation overhead timing
[Wall-clock per iteration, iterations-to-convergence per operator.]

### H. Imputation quality
[Feature-reconstruction MSE etc., from companion-paper instrumentation.]
```

---

## Quick checklist before you fill it

- [ ] Tradeoff figure is **first**, accuracy table **second**.
- [ ] Recovery% column present in Tbl 1 and Tbl 2.
- [ ] Every β label audited (10=non-IID, 10000=IID).
- [ ] β-mismatch + FedGCN-attribution disclaimers in §7.3.
- [ ] PE variants removed from main, parked in Appendix F.
- [ ] FedSage+/FedDEP only in Appendix E with the family disclaimer.
- [ ] Reproducibility block in main text (§6.6).
- [ ] Std devs reported; GapClosed selection-bias caveat stated.