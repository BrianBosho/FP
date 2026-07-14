# Feature Reconstruction Analysis Draft

Status: working draft for the experimental section / appendix.
Primary sources:
`experiments/results/propagator_eval/results/phase_1_cora_intrinsic/raw`,
`experiments/results/propagator_eval/results/phase_2_cora_ablation/raw`, and
`experiments/results/propagator_eval/results/phase_5_scalability_ogbn_arxiv/raw`.

## Reconstruction Quality of Local Propagation

The downstream experiments show that FedProp improves classification accuracy when
clients cannot observe the features of remote boundary nodes. To isolate the
mechanism behind this gain, we evaluate feature reconstruction directly, without
training a GNN. For each client, we construct its induced \(k\)-hop computation
subgraph using the true graph. The features of client-owned nodes are retained,
while the features of non-owned boundary nodes are masked to zero. We then run the
same propagation operators used in FedProp and compare the reconstructed boundary
features against their true features.

This experiment asks a more primitive question than node classification: given
only local features and local/boundary topology, how accurately can a propagation
operator impute the missing features of boundary nodes?

### Metrics

Let \(U_c\) denote the masked nodes in client \(c\)'s computation graph, \(X^\star\)
the true feature matrix, and \(\hat X\) the propagated reconstruction. We report:

**Mean squared error (MSE).**
\[
\mathrm{MSE}
= \frac{1}{|U_c|}
\sum_{i \in U_c} \|\hat x_i - x^\star_i\|_2^2 .
\]
Lower is better.

**Cosine similarity.**
\[
\mathrm{CosSim}
= \frac{1}{|U_c|}
\sum_{i \in U_c}
\frac{\hat x_i^\top x^\star_i}{\|\hat x_i\|_2 \|x^\star_i\|_2}.
\]
Higher is better and captures directional alignment independent of scale.

**Feature recovery ratio.**
\[
\mathrm{Rec}
= \frac{\mathrm{MSE}_{0} - \mathrm{MSE}_{\mathrm{op}}}
{\mathrm{MSE}_{0}},
\]
where \(\mathrm{MSE}_{0}\) is the error of leaving masked features at zero.
Positive values indicate an improvement over the zero-filled baseline. Negative
values mean the reconstruction has higher squared error than zeros. This can occur
on sparse bag-of-words datasets such as Cora, where zero features are already a
strong MSE baseline; in those cases, cosine similarity and downstream accuracy are
important complementary signals.

### Main Reconstruction Results

Table 1 reports intrinsic reconstruction quality for the IID setting
(\(\beta=10{,}000\)). On Cora, the exact heat-kernel row is included as a
reference point. Among iterative approximations, APPNP gives the lowest Cora MSE
and converges quickly, while Chebyshev diffusion gives the highest cosine
similarity. On OGBN-Arxiv, reconstruction is substantially easier in absolute
terms: all propagation operators recover positive feature variance, and the
asymmetric random-walk operator gives the lowest MSE and highest recovery ratio.

**Table 1. Intrinsic feature reconstruction quality, IID partitions.**

| Dataset | Operator | beta | n | MSE (down) | CosSim (up) | Recovery (up) | Conv. | Iters | Wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | Heat kernel exact | 10000 | 1 | 0.01231 +/- 0.00000 | 0.2068 +/- 0.0000 | 0.0343 +/- 0.0000 | 1.00 | 1.0 | 0.21 |
| Cora | APPNP | 10000 | 3 | 0.01299 +/- 0.00002 | 0.2183 +/- 0.0006 | -0.0169 +/- 0.0005 | 1.00 | 32.4 | 2.37 |
| Cora | Diffusion | 10000 | 3 | 0.01334 +/- 0.00002 | 0.2189 +/- 0.0006 | -0.0444 +/- 0.0002 | 0.00 | 100.0 | 109.40 |
| Cora | Chebyshev diffusion | 10000 | 3 | 0.01325 +/- 0.00002 | 0.2386 +/- 0.0007 | -0.0373 +/- 0.0005 | 0.00 | 100.0 | 725.85 |
| Cora | Adjacency | 10000 | 3 | 0.01400 +/- 0.00002 | 0.2237 +/- 0.0007 | -0.0962 +/- 0.0009 | 0.97 | 91.0 | 121.56 |
| Cora | Asym. random walk | 10000 | 3 | 0.01602 +/- 0.00005 | 0.2196 +/- 0.0007 | -0.2541 +/- 0.0039 | 1.00 | 76.7 | 104.30 |
| OGBN-Arxiv | APPNP | 10000 | 3 | 0.02631 +/- 0.00002 | 0.8969 +/- 0.0000 | 0.5245 +/- 0.0003 | 1.00 | 60.0 | 37.84 |
| OGBN-Arxiv | Diffusion | 10000 | 3 | 0.01944 +/- 0.00002 | 0.8988 +/- 0.0000 | 0.6486 +/- 0.0003 | 0.00 | 100.0 | 117.05 |
| OGBN-Arxiv | Chebyshev diffusion | 10000 | 3 | 0.01944 +/- 0.00002 | 0.8988 +/- 0.0000 | 0.6486 +/- 0.0003 | 0.00 | 100.0 | 116.80 |
| OGBN-Arxiv | Adjacency | 10000 | 3 | 0.01884 +/- 0.00002 | 0.8975 +/- 0.0000 | 0.6594 +/- 0.0003 | 0.00 | 100.0 | 2464.62 |
| OGBN-Arxiv | Asym. random walk | 10000 | 3 | 0.01153 +/- 0.00000 | 0.8966 +/- 0.0000 | 0.7916 +/- 0.0000 | 0.00 | 100.0 | 2434.94 |

Table 2 gives the corresponding non-IID/low-beta setting. The relative ordering is
stable: partition skew changes the reconstruction metrics only slightly compared
with the choice of propagation operator. This supports the interpretation that
the intrinsic imputation behavior is mostly operator-driven, while the downstream
accuracy effects depend additionally on label skew, training dynamics, and the
classifier backbone.

**Table 2. Intrinsic feature reconstruction quality, non-IID or low-beta partitions.**

| Dataset | Operator | beta | n | MSE (down) | CosSim (up) | Recovery (up) | Conv. | Iters | Wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | APPNP | 10 | 3 | 0.01299 +/- 0.00002 | 0.2192 +/- 0.0002 | -0.0165 +/- 0.0016 | 1.00 | 32.2 | 2.27 |
| Cora | Diffusion | 10 | 3 | 0.01335 +/- 0.00003 | 0.2199 +/- 0.0003 | -0.0442 +/- 0.0022 | 0.00 | 100.0 | 141.26 |
| Cora | Chebyshev diffusion | 10 | 3 | 0.01324 +/- 0.00003 | 0.2397 +/- 0.0006 | -0.0356 +/- 0.0025 | 0.00 | 100.0 | 345.31 |
| Cora | Adjacency | 10 | 3 | 0.01399 +/- 0.00004 | 0.2245 +/- 0.0002 | -0.0945 +/- 0.0029 | 0.97 | 90.7 | 119.22 |
| Cora | Asym. random walk | 10 | 3 | 0.01598 +/- 0.00007 | 0.2205 +/- 0.0003 | -0.2502 +/- 0.0047 | 1.00 | 77.0 | 104.55 |
| OGBN-Arxiv | APPNP | 1 | 3 | 0.02630 +/- 0.00029 | 0.8959 +/- 0.0004 | 0.5252 +/- 0.0050 | 1.00 | 61.6 | 33.69 |
| OGBN-Arxiv | Diffusion | 1 | 3 | 0.01968 +/- 0.00008 | 0.8982 +/- 0.0002 | 0.6446 +/- 0.0013 | 0.00 | 100.0 | 102.39 |
| OGBN-Arxiv | Chebyshev diffusion | 1 | 3 | 0.01968 +/- 0.00008 | 0.8982 +/- 0.0002 | 0.6446 +/- 0.0013 | 0.00 | 100.0 | 102.34 |
| OGBN-Arxiv | Adjacency | 1 | 3 | 0.01913 +/- 0.00007 | 0.8966 +/- 0.0003 | 0.6546 +/- 0.0012 | 0.00 | 100.0 | 2145.21 |
| OGBN-Arxiv | Asym. random walk | 1 | 3 | 0.01165 +/- 0.00003 | 0.8957 +/- 0.0002 | 0.7898 +/- 0.0006 | 0.00 | 100.0 | 2514.09 |

### Cora Ablations

Table 3 summarizes the Cora intrinsic ablations at \(\beta=10{,}000\). Increasing
the APPNP teleport probability improves MSE and makes the recovery ratio positive,
at the cost of slightly lower cosine similarity. Varying the diffusion tolerance
has no effect because the diffusion solver reaches the iteration cap before any
tolerance threshold. Increasing propagation depth from one hop to two hops
improves both MSE and recovery ratio for adjacency and diffusion, suggesting that
the one-hop boundary view is the main bottleneck for reconstructing sparse Cora
features.

**Table 3. Cora reconstruction ablations.**

| Ablation | n | MSE (down) | CosSim (up) | Recovery (up) | Iters | Conv. | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| APPNP alpha=0.05 | 3 | 0.01339 +/- 0.00002 | 0.2209 +/- 0.0007 | -0.0481 +/- 0.0007 | 38.3 | 1.00 | 1.08 |
| APPNP alpha=0.10 | 3 | 0.01299 +/- 0.00002 | 0.2183 +/- 0.0006 | -0.0169 +/- 0.0005 | 32.4 | 1.00 | 0.92 |
| APPNP alpha=0.20 | 3 | 0.01255 +/- 0.00002 | 0.2136 +/- 0.0006 | 0.0176 +/- 0.0003 | 24.3 | 1.00 | 0.71 |
| Diffusion tol=1e-02 | 3 | 0.01334 +/- 0.00002 | 0.2189 +/- 0.0006 | -0.0444 +/- 0.0002 | 100.0 | 0.00 | 3.70 |
| Diffusion tol=1e-03 | 3 | 0.01334 +/- 0.00002 | 0.2189 +/- 0.0006 | -0.0444 +/- 0.0002 | 100.0 | 0.00 | 3.69 |
| Diffusion tol=1e-04 | 3 | 0.01334 +/- 0.00002 | 0.2189 +/- 0.0006 | -0.0444 +/- 0.0002 | 100.0 | 0.00 | 3.69 |
| hop1 adjacency | 3 | 0.01400 +/- 0.00002 | 0.2237 +/- 0.0007 | -0.0962 +/- 0.0009 | 91.0 | 0.97 | 2.39 |
| hop1 diffusion | 3 | 0.01334 +/- 0.00002 | 0.2189 +/- 0.0006 | -0.0444 +/- 0.0002 | 100.0 | 0.00 | 3.70 |
| hop2 adjacency | 3 | 0.01290 +/- 0.00001 | 0.2423 +/- 0.0004 | -0.0095 +/- 0.0009 | 100.0 | 0.00 | 4.42 |
| hop2 diffusion | 3 | 0.01257 +/- 0.00001 | 0.2123 +/- 0.0003 | 0.0160 +/- 0.0005 | 100.0 | 0.00 | 11.55 |

### Interpretation

These reconstruction experiments provide direct evidence that FedProp is doing
more than adding an architectural regularizer. The propagated features are
measurably aligned with the withheld boundary-node features, especially on
OGBN-Arxiv where the recovery ratio is consistently positive and often large.
This supports the paper's main mechanism: local propagation partially restores
the feature information that is removed by federated graph partitioning.

At the same time, the Cora results show why reconstruction quality should not be
reduced to MSE alone. Cora's sparse binary features make the all-zero baseline
surprisingly competitive under squared error, so several useful propagation
operators have negative MSE recovery despite improving directional similarity and
downstream accuracy. This is not a contradiction. The reconstruction experiment
measures feature fidelity, whereas the downstream task uses those reconstructed
features through a learned classifier. For sparse text features, small nonzero
imputation errors can increase MSE while still placing nodes in a more useful
semantic direction for classification.

The operator comparison also separates accuracy from cost. APPNP gives the best
Cora MSE among approximate operators and converges quickly. On OGBN-Arxiv,
asymmetric random walk gives the strongest reconstruction but is much slower in
the current implementation. Diffusion and Chebyshev diffusion provide a practical
middle ground: they recover roughly 65% of zero-hop feature error on OGBN-Arxiv
with high cosine similarity and much lower runtime than the adjacency and random
walk implementations. This motivates reporting reconstruction as a supporting
mechanistic result rather than choosing the classification operator solely by
intrinsic MSE.

Finally, the hop-depth ablation suggests that the strict one-hop information model
is the limiting factor for Cora reconstruction. Moving from one to two hops
improves reconstruction for both adjacency and diffusion, with diffusion becoming
positive in recovery ratio. This supports the broader experimental story: FedProp
trades off information access, communication assumptions, reconstruction fidelity,
and downstream utility. The main text should therefore present L=1 as the strict
zero-additional-communication setting and reserve L=2 reconstruction gains for an
accessibility ablation or appendix.

### Suggested Placement

This section is best placed as an appendix subsection, for example
"Appendix H: Feature Reconstruction Quality", with a short pointer from the main
results section:

> Appendix H directly measures how well propagation reconstructs masked boundary
> features. The intrinsic results show positive feature recovery on OGBN-Arxiv and
> reveal that Cora's sparse bag-of-words features make MSE conservative; this
> explains why downstream accuracy can improve even when squared-error recovery is
> weak.

If we want a shorter main-text version, Table 1 can be reduced to four rows:
APPNP and Diffusion on Cora, and Diffusion and Asymmetric Random Walk on
OGBN-Arxiv. The full operator sweep should remain in the appendix.

### Open Editing Questions

1. Should the paper call this "feature reconstruction", "feature imputation", or
   "boundary-feature reconstruction"? The current draft uses all three lightly,
   but the final paper should standardize the term.
2. Should recovery ratio be reported as a signed value or as a percentage? Signed
   values make the Cora caveat clear; percentages may be easier for readers.
3. Should we include the APPNP alpha sweep? It is useful mechanistically, but it
   may distract if APPNP is not one of the primary operators in the main accuracy
   tables.
4. Should the OGBN-Arxiv random-walk row be framed as an accuracy-quality result
   or as an implementation-cost caution? It has the best reconstruction numbers
   but very high wall time.
