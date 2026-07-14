# Comprehensive Intrinsic Reconstruction Report

Status: complete report for the schema-v2 reconstruction study.

Primary artifacts:

- `experiments/results/reconstruction_v2/summary/reconstruction_seed_summary.csv`
- `experiments/results/reconstruction_v2/summary/reconstruction_long.csv`
- `experiments/results/reconstruction_v2/summary/main_table.md`

## 1. Scope and central question

This study asks whether local feature propagation reconstructs the hidden features
of remote boundary nodes and the cross-boundary messages those features would
contribute to a local GNN. It is an intrinsic evaluation: no GNN is trained, and
the propagation estimator never receives the held-out remote features.

For each client, let `V_k` be its owned nodes and `U_k` the remote placeholders in
the canonical one-hop client graph. The evaluator retains the true remote features
`X_U`, initializes them to zero for the estimator, runs propagation, and compares
the resulting `Xhat_U` with `X_U`.

The experiment covers Cora, Citeseer, Pubmed, and OGBN-Arxiv under approximately
IID (`beta_part=10000`) and non-IID (`beta_part=1`) label partitions. Cora,
Citeseer, and Pubmed use ten partition seeds; OGBN-Arxiv uses five. Every method
within one dataset, partition regime, and seed uses the same partition and
canonical client-edge hashes.

All table entries are seed means `+/-` standard deviations across partition
seeds. Final propagation rows use checkpoint 50; baseline rows use their single
`final` checkpoint. The trajectory tables report every saved propagation
checkpoint.

## 2. Metrics and interpretation

### 2.1 Literal feature reconstruction

The micro-aggregated normalized error is

\[
\mathrm{NRMSE} =
\sqrt{\frac{\sum_k \lVert \widehat X_{U_k}-X_{U_k}\rVert_F^2}
           {\sum_k \lVert X_{U_k}\rVert_F^2}}.
\]

Feature Recovery expresses the same quantity relative to zero imputation:

\[
\mathrm{FeatureRecovery}=100(1-\mathrm{NRMSE}^2).
\]

Zero therefore scores 0%, exact reconstruction scores 100%, and a negative score
means that the total coordinate-wise squared error exceeds the error of predicting
zero. This statement concerns literal fidelity, not classification utility.

### 2.2 Active signal and false-positive leakage

For sparse features, let `S = 1[X != 0]`. We decompose the normalized squared
error into

\[
E_{\mathrm{on}}=
\frac{\lVert(\widehat X-X)\odot S\rVert_F^2}{\lVert X\rVert_F^2},
\qquad
E_{\mathrm{off}}=
\frac{\lVert\widehat X\odot(1-S)\rVert_F^2}{\lVert X\rVert_F^2}.
\]

The report presents the derived quantities

\[
\mathrm{ActiveRecovery}=100(1-E_{\mathrm{on}}),
\qquad
\mathrm{FPLeakage}=100E_{\mathrm{off}}.
\]

They satisfy the exact identity

\[
\mathrm{FeatureRecovery}=\mathrm{ActiveRecovery}-\mathrm{FPLeakage}.
\]

Active Recovery measures how much squared error propagation removes on truly
active feature coordinates. FP Leakage measures the energy placed on coordinates
where the target is zero. This decomposition is the clearest way to describe
sparse Cora and Citeseer features: propagation can recover real signal and still
have negative net recovery if it introduces more off-support energy.

### 2.3 Direction and support ranking

Cosine is the mean nodewise cosine similarity over nonzero target rows. Shared
zero coordinates do not increase cosine; a zero prediction for a nonzero target
contributes zero.

Support AP ranks feature coordinates within each node using the reconstructed
values as scores and treats `X != 0` as the target support. An all-tied Zero
prediction has AP equal to feature prevalence. AP measures support ranking, not
feature magnitude or recall. It is reported for Cora and Citeseer, the sparse
bag-of-words datasets.

### 2.4 Cross-boundary message reconstruction

For boundary-owned nodes `B_k`, the true and reconstructed remote messages are

\[
M_k=P_k[B_k,U_k]X_{U_k},
\qquad
\widehat M_k=P_k[B_k,U_k]\widehat X_{U_k},
\]

where `P_k = D^(-1/2)(A+I)D^(-1/2)` is a fixed GCN-normalized operator. Aggregate
Recovery is

\[
\mathrm{AggRecovery}=100\left(
1-\frac{\sum_k\lVert\widehat M_k-M_k\rVert_F^2}
        {\sum_k\lVert M_k\rVert_F^2}\right).
\]

This metric compares the remote first-layer input aggregate before learned
weights or nonlinearities. It is not a comparison of trained hidden states,
logits, or downstream accuracy.

## 3. Dataset context

| Dataset | Nodes | Feature dim. | Nonzero coordinates | Mean row norm | Seeds |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 1.2683% | 4.1836 | 10 |
| Citeseer | 3,327 | 3,703 | 0.8536% | 5.5833 | 10 |
| Pubmed | 19,717 | 500 | 10.0221% | 0.3895 | 10 |
| OGBN-Arxiv | 169,343 | 128 | 99.9998% | 2.6382 | 5 |

Cora and Citeseer are extremely sparse. Pubmed is still sparse but has roughly
an order of magnitude more active coordinates. OGBN-Arxiv is effectively dense,
so support AP and on/off-support diagnostics are not meaningful for it.

## 4. Cora

Cora provides the clearest recovered-signal-versus-leakage result. Final
diffusion recovers approximately 12.5% of the active-coordinate error and ranks
the true support far above Zero, but nearly equal false-positive leakage cancels
the coordinate-wise gain. Adjacency recovers still more active signal but leaks
substantially more.

### 4.1 Approx. IID (`beta_part=10000`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.013 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.972 +/- 0.000 | 5.58 +/- 0.02 | 10.52 +/- 0.02 | 4.94 +/- 0.01 | 0.234 +/- 0.000 | 0.129 +/- 0.000 | 15.15 +/- 0.10 |
| KnownNeighborMean | 1.250 +/- 0.001 | -56.19 +/- 0.36 | 18.08 +/- 0.09 | 74.27 +/- 0.28 | 0.185 +/- 0.001 | 0.067 +/- 0.001 | -126.74 +/- 1.66 |
| Diffusion | 1.003 +/- 0.000 | -0.51 +/- 0.09 | 12.48 +/- 0.07 | 12.99 +/- 0.11 | 0.211 +/- 0.001 | 0.160 +/- 0.001 | 0.12 +/- 0.27 |
| Adjacency | 1.047 +/- 0.001 | -9.58 +/- 0.16 | 17.78 +/- 0.08 | 27.35 +/- 0.12 | 0.223 +/- 0.001 | 0.140 +/- 0.001 | -20.07 +/- 0.48 |

The support AP increase from 0.013 to 0.160 is a 12.5-fold enrichment over the
all-tied Zero baseline. This result means that diffusion ranks truly active Cora
coordinates much earlier; it does not mean 16% recall or a 12.5-fold accuracy
gain. Active Recovery gives the complementary magnitude statement: diffusion
removes 12.48% of the Zero error on truly active coordinates. Its 12.99% leakage
then leaves net Feature Recovery at -0.51%.

### 4.2 Non-IID (`beta_part=1`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.013 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.971 +/- 0.000 | 5.69 +/- 0.06 | 10.91 +/- 0.07 | 5.22 +/- 0.07 | 0.237 +/- 0.001 | 0.132 +/- 0.001 | 15.11 +/- 0.13 |
| KnownNeighborMean | 1.241 +/- 0.002 | -53.96 +/- 0.44 | 18.21 +/- 0.09 | 72.17 +/- 0.41 | 0.187 +/- 0.001 | 0.070 +/- 0.001 | -115.08 +/- 2.46 |
| Diffusion | 1.002 +/- 0.001 | -0.41 +/- 0.16 | 12.87 +/- 0.11 | 13.29 +/- 0.18 | 0.215 +/- 0.001 | 0.163 +/- 0.001 | 0.74 +/- 0.33 |
| Adjacency | 1.044 +/- 0.001 | -8.91 +/- 0.26 | 17.89 +/- 0.17 | 26.80 +/- 0.32 | 0.226 +/- 0.001 | 0.143 +/- 0.001 | -17.80 +/- 0.59 |

Partition skew changes Cora only modestly. Diffusion again recovers real active
signal and support structure, while off-support leakage almost exactly offsets
the active-coordinate improvement. Its final Aggregate Recovery remains slightly
positive despite negative literal Feature Recovery.

### 4.3 Propagation trajectory

| beta_part | Checkpoint | Diff. Feature Rec. | Diff. Agg. Rec. | Adj. Feature Rec. | Adj. Agg. Rec. |
|---:|---:|---:|---:|---:|---:|
| 10000 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 10000 | 1 | 0.56 +/- 0.00 | 1.53 +/- 0.01 | 2.88 +/- 0.02 | 8.17 +/- 0.07 |
| 10000 | 5 | 2.12 +/- 0.02 | 5.85 +/- 0.04 | 0.04 +/- 0.08 | 1.34 +/- 0.23 |
| 10000 | 10 | 3.00 +/- 0.02 | 8.35 +/- 0.07 | -4.94 +/- 0.12 | -10.49 +/- 0.37 |
| 10000 | 25 | 2.48 +/- 0.05 | 7.27 +/- 0.15 | -9.08 +/- 0.15 | -19.18 +/- 0.47 |
| 10000 | 50 | -0.51 +/- 0.09 | 0.12 +/- 0.27 | -9.58 +/- 0.16 | -20.07 +/- 0.48 |
| 1 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 1 | 1 | 0.59 +/- 0.01 | 1.58 +/- 0.01 | 3.02 +/- 0.03 | 8.49 +/- 0.07 |
| 1 | 5 | 2.22 +/- 0.02 | 6.03 +/- 0.05 | 0.10 +/- 0.14 | 1.90 +/- 0.29 |
| 1 | 10 | 3.15 +/- 0.04 | 8.64 +/- 0.08 | -4.74 +/- 0.21 | -9.31 +/- 0.45 |
| 1 | 25 | 2.60 +/- 0.09 | 7.69 +/- 0.19 | -8.50 +/- 0.26 | -17.07 +/- 0.57 |
| 1 | 50 | -0.41 +/- 0.16 | 0.74 +/- 0.33 | -8.91 +/- 0.26 | -17.80 +/- 0.59 |

Among saved checkpoints, diffusion peaks around iteration 10 rather than 50:
Feature Recovery reaches 3.00% and Aggregate Recovery reaches 8.35% in the IID
panel. Adjacency peaks at the first iteration and then rapidly accumulates error.
The final checkpoint alone therefore understates Cora's transient reconstruction
ability.

## 5. Citeseer

Citeseer is even sparser than Cora. Both propagation operators recover substantial
active-coordinate signal, but final leakage is larger than the recovered amount.
Diffusion remains preferable to adjacency because it controls leakage better.

### 5.1 Approx. IID (`beta_part=10000`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.009 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.978 +/- 0.000 | 4.39 +/- 0.01 | 8.56 +/- 0.01 | 4.17 +/- 0.00 | 0.209 +/- 0.000 | 0.089 +/- 0.000 | 8.89 +/- 0.03 |
| KnownNeighborMean | 1.237 +/- 0.001 | -52.98 +/- 0.32 | 20.80 +/- 0.09 | 73.78 +/- 0.27 | 0.207 +/- 0.001 | 0.073 +/- 0.000 | -96.44 +/- 0.81 |
| Diffusion | 1.024 +/- 0.001 | -4.94 +/- 0.10 | 15.94 +/- 0.07 | 20.88 +/- 0.10 | 0.225 +/- 0.001 | 0.131 +/- 0.001 | -10.21 +/- 0.21 |
| Adjacency | 1.079 +/- 0.001 | -16.34 +/- 0.19 | 20.66 +/- 0.07 | 37.00 +/- 0.15 | 0.233 +/- 0.001 | 0.114 +/- 0.001 | -31.92 +/- 0.44 |

Diffusion increases support AP from 0.009 to 0.131, approximately a 15-fold
enrichment over Zero. It also recovers 15.94% of active-coordinate error. The
20.88% leakage burden nevertheless produces -4.94% net Feature Recovery and
-10.21% Aggregate Recovery at iteration 50.

### 5.2 Non-IID (`beta_part=1`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.009 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.977 +/- 0.000 | 4.46 +/- 0.03 | 8.81 +/- 0.06 | 4.35 +/- 0.05 | 0.211 +/- 0.001 | 0.093 +/- 0.001 | 8.82 +/- 0.12 |
| KnownNeighborMean | 1.233 +/- 0.002 | -52.04 +/- 0.58 | 20.90 +/- 0.16 | 72.94 +/- 0.46 | 0.208 +/- 0.002 | 0.075 +/- 0.001 | -91.06 +/- 2.07 |
| Diffusion | 1.025 +/- 0.001 | -5.16 +/- 0.30 | 16.31 +/- 0.19 | 21.47 +/- 0.32 | 0.228 +/- 0.002 | 0.134 +/- 0.002 | -10.37 +/- 0.59 |
| Adjacency | 1.079 +/- 0.003 | -16.38 +/- 0.59 | 20.85 +/- 0.19 | 37.24 +/- 0.53 | 0.235 +/- 0.002 | 0.116 +/- 0.002 | -31.25 +/- 1.09 |

The non-IID panel closely matches IID. The method choice and propagation depth
matter more for intrinsic reconstruction than the tested partition skew.

### 5.3 Propagation trajectory

| beta_part | Checkpoint | Diff. Feature Rec. | Diff. Agg. Rec. | Adj. Feature Rec. | Adj. Agg. Rec. |
|---:|---:|---:|---:|---:|---:|
| 10000 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 10000 | 1 | 0.86 +/- 0.01 | 1.79 +/- 0.01 | 3.85 +/- 0.03 | 8.08 +/- 0.06 |
| 10000 | 5 | 3.05 +/- 0.02 | 6.35 +/- 0.04 | -2.55 +/- 0.09 | -5.76 +/- 0.20 |
| 10000 | 10 | 3.86 +/- 0.03 | 7.99 +/- 0.07 | -10.63 +/- 0.15 | -21.97 +/- 0.33 |
| 10000 | 25 | 1.13 +/- 0.06 | 2.17 +/- 0.14 | -15.85 +/- 0.19 | -31.22 +/- 0.43 |
| 10000 | 50 | -4.94 +/- 0.10 | -10.21 +/- 0.21 | -16.34 +/- 0.19 | -31.92 +/- 0.44 |
| 1 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 1 | 1 | 0.89 +/- 0.01 | 1.81 +/- 0.02 | 3.96 +/- 0.07 | 8.14 +/- 0.12 |
| 1 | 5 | 3.15 +/- 0.06 | 6.39 +/- 0.08 | -2.71 +/- 0.25 | -5.82 +/- 0.54 |
| 1 | 10 | 3.96 +/- 0.09 | 8.02 +/- 0.16 | -10.86 +/- 0.43 | -21.78 +/- 0.84 |
| 1 | 25 | 1.10 +/- 0.17 | 2.08 +/- 0.37 | -15.93 +/- 0.57 | -30.63 +/- 1.06 |
| 1 | 50 | -5.16 +/- 0.30 | -10.37 +/- 0.59 | -16.38 +/- 0.59 | -31.25 +/- 1.09 |

Diffusion again peaks at iteration 10, with approximately 4% Feature Recovery and
8% Aggregate Recovery. Continued propagation reverses both gains. Citeseer thus
strengthens the conclusion that fixed long propagation is poorly matched to
extremely sparse bag-of-words reconstruction.

## 6. Pubmed

Pubmed has a denser 500-dimensional feature space. Both propagation operators
retain a positive surplus after leakage, and message recovery is substantially
higher than literal feature recovery.

### 6.1 Approx. IID (`beta_part=10000`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | -- | 0.00 +/- 0.00 |
| ClientMean | 0.969 +/- 0.000 | 6.09 +/- 0.00 | 10.99 +/- 0.01 | 4.89 +/- 0.00 | 0.266 +/- 0.000 | -- | 16.60 +/- 0.02 |
| KnownNeighborMean | 1.144 +/- 0.001 | -30.98 +/- 0.16 | 20.87 +/- 0.06 | 51.85 +/- 0.11 | 0.304 +/- 0.000 | -- | -65.57 +/- 0.36 |
| Diffusion | 0.951 +/- 0.000 | 9.56 +/- 0.03 | 15.56 +/- 0.03 | 6.01 +/- 0.02 | 0.363 +/- 0.000 | -- | 24.01 +/- 0.14 |
| Adjacency | 0.937 +/- 0.000 | 12.29 +/- 0.04 | 24.87 +/- 0.03 | 12.58 +/- 0.03 | 0.384 +/- 0.000 | -- | 29.46 +/- 0.18 |

Adjacency gives the strongest Pubmed reconstruction. Its 24.87% active recovery
exceeds 12.58% leakage, yielding 12.29% net Feature Recovery and 29.46% Aggregate
Recovery. Diffusion is more conservative and also clearly positive. Unlike Cora
and Citeseer, Pubmed does not show late-stage collapse.

### 6.2 Non-IID (`beta_part=1`)

| Method | NRMSE | Feature Rec. | Active Rec. | FP Leakage | Cosine | Support AP | Agg. Rec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | -- | 0.00 +/- 0.00 |
| ClientMean | 0.969 +/- 0.000 | 6.19 +/- 0.05 | 11.52 +/- 0.10 | 5.32 +/- 0.10 | 0.268 +/- 0.001 | -- | 16.63 +/- 0.17 |
| KnownNeighborMean | 1.143 +/- 0.002 | -30.74 +/- 0.36 | 20.91 +/- 0.18 | 51.65 +/- 0.21 | 0.305 +/- 0.001 | -- | -61.16 +/- 0.87 |
| Diffusion | 0.951 +/- 0.001 | 9.49 +/- 0.12 | 16.27 +/- 0.11 | 6.78 +/- 0.18 | 0.358 +/- 0.002 | -- | 24.29 +/- 0.33 |
| Adjacency | 0.942 +/- 0.002 | 11.29 +/- 0.30 | 24.40 +/- 0.18 | 13.11 +/- 0.17 | 0.376 +/- 0.002 | -- | 27.79 +/- 0.70 |

Non-IID Pubmed preserves the same ordering. The small changes relative to IID are
well below the differences between methods.

### 6.3 Propagation trajectory

| beta_part | Checkpoint | Diff. Feature Rec. | Diff. Agg. Rec. | Adj. Feature Rec. | Adj. Agg. Rec. |
|---:|---:|---:|---:|---:|---:|
| 10000 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 10000 | 1 | 0.70 +/- 0.00 | 1.95 +/- 0.01 | 4.63 +/- 0.01 | 12.96 +/- 0.04 |
| 10000 | 5 | 2.96 +/- 0.01 | 8.20 +/- 0.03 | 9.92 +/- 0.03 | 25.05 +/- 0.12 |
| 10000 | 10 | 4.90 +/- 0.01 | 13.43 +/- 0.05 | 11.36 +/- 0.04 | 27.17 +/- 0.16 |
| 10000 | 25 | 7.80 +/- 0.02 | 20.58 +/- 0.09 | 12.23 +/- 0.04 | 29.04 +/- 0.18 |
| 10000 | 50 | 9.56 +/- 0.03 | 24.01 +/- 0.14 | 12.29 +/- 0.04 | 29.46 +/- 0.18 |
| 1 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 1 | 1 | 0.77 +/- 0.01 | 2.11 +/- 0.03 | 5.01 +/- 0.06 | 13.91 +/- 0.14 |
| 1 | 5 | 3.22 +/- 0.05 | 8.82 +/- 0.10 | 10.00 +/- 0.09 | 25.60 +/- 0.26 |
| 1 | 10 | 5.28 +/- 0.06 | 14.35 +/- 0.13 | 10.84 +/- 0.22 | 26.65 +/- 0.52 |
| 1 | 25 | 8.13 +/- 0.05 | 21.54 +/- 0.14 | 11.24 +/- 0.30 | 27.52 +/- 0.68 |
| 1 | 50 | 9.49 +/- 0.12 | 24.29 +/- 0.33 | 11.29 +/- 0.30 | 27.79 +/- 0.70 |

Diffusion improves throughout the saved trajectory. Adjacency gains quickly and
then saturates near iteration 25. Pubmed therefore favors longer propagation than
the sparse bag-of-words datasets.

## 7. OGBN-Arxiv

OGBN-Arxiv features are effectively dense, so active-support recovery, leakage,
and AP are deliberately omitted. Literal and aggregate reconstruction are both
strong, but the simple ClientMean baseline is stronger than either propagation
method under squared error.

Requested diffusion is recorded as effective Chebyshev diffusion on this large
graph to avoid dense Taylor-series intermediates. The result should therefore be
described as the configured large-graph diffusion implementation rather than a
direct execution of the small-graph Taylor operator.

### 7.1 Approx. IID (`beta_part=10000`)

| Method | NRMSE | Feature Rec. | Cosine | Agg. Rec. |
|---|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.487 +/- 0.000 | 76.31 +/- 0.00 | 0.880 +/- 0.000 | 90.59 +/- 0.00 |
| KnownNeighborMean | 0.541 +/- 0.000 | 70.77 +/- 0.02 | 0.860 +/- 0.000 | 88.21 +/- 0.02 |
| Diffusion | 0.799 +/- 0.000 | 36.12 +/- 0.04 | 0.893 +/- 0.000 | 51.26 +/- 0.03 |
| Adjacency | 0.593 +/- 0.000 | 64.84 +/- 0.02 | 0.898 +/- 0.000 | 86.85 +/- 0.05 |

Adjacency reconstructs substantially more feature energy than diffusion and
nearly matches KnownNeighborMean aggregate recovery. Diffusion has slightly lower
cosine than adjacency but remains strongly aligned. ClientMean's dominant NRMSE
and aggregate scores show that Arxiv contains a large shared mean component; a
method must beat this baseline before its reconstruction gains can be attributed
to detailed graph-conditioned recovery.

### 7.2 Non-IID (`beta_part=1`)

| Method | NRMSE | Feature Rec. | Cosine | Agg. Rec. |
|---|---:|---:|---:|---:|
| Zero | 1.000 +/- 0.000 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.00 +/- 0.00 |
| ClientMean | 0.487 +/- 0.000 | 76.31 +/- 0.03 | 0.880 +/- 0.000 | 90.67 +/- 0.01 |
| KnownNeighborMean | 0.541 +/- 0.001 | 70.75 +/- 0.05 | 0.859 +/- 0.000 | 88.50 +/- 0.08 |
| Diffusion | 0.793 +/- 0.004 | 37.13 +/- 0.58 | 0.893 +/- 0.000 | 54.14 +/- 0.72 |
| Adjacency | 0.597 +/- 0.001 | 64.34 +/- 0.10 | 0.897 +/- 0.000 | 86.38 +/- 0.16 |

The dense-feature conclusion remains unchanged under non-IID partitioning.

### 7.3 Propagation trajectory

| beta_part | Checkpoint | Diff. Feature Rec. | Diff. Agg. Rec. | Adj. Feature Rec. | Adj. Agg. Rec. |
|---:|---:|---:|---:|---:|---:|
| 10000 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 10000 | 1 | 1.27 +/- 0.00 | 2.06 +/- 0.00 | 10.56 +/- 0.02 | 16.88 +/- 0.02 |
| 10000 | 5 | 5.93 +/- 0.01 | 9.52 +/- 0.01 | 36.21 +/- 0.04 | 51.41 +/- 0.03 |
| 10000 | 10 | 11.02 +/- 0.02 | 17.34 +/- 0.02 | 51.17 +/- 0.04 | 69.11 +/- 0.02 |
| 10000 | 25 | 22.91 +/- 0.03 | 34.30 +/- 0.03 | 63.44 +/- 0.01 | 84.05 +/- 0.02 |
| 10000 | 50 | 36.12 +/- 0.04 | 51.26 +/- 0.03 | 64.84 +/- 0.02 | 86.85 +/- 0.05 |
| 1 | 0 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 |
| 1 | 1 | 1.36 +/- 0.03 | 2.27 +/- 0.04 | 11.29 +/- 0.24 | 18.60 +/- 0.31 |
| 1 | 5 | 6.36 +/- 0.14 | 10.44 +/- 0.17 | 37.28 +/- 0.58 | 54.43 +/- 0.73 |
| 1 | 10 | 11.74 +/- 0.25 | 18.94 +/- 0.30 | 51.46 +/- 0.52 | 70.99 +/- 0.67 |
| 1 | 25 | 24.03 +/- 0.45 | 36.96 +/- 0.56 | 62.84 +/- 0.23 | 83.86 +/- 0.31 |
| 1 | 50 | 37.13 +/- 0.58 | 54.14 +/- 0.72 | 64.34 +/- 0.10 | 86.38 +/- 0.16 |

Both methods improve monotonically across the saved checkpoints. Adjacency gains
most of its final reconstruction by iteration 25, whereas diffusion continues to
improve through iteration 50.

## 8. Cross-dataset findings

### 8.1 Sparsity determines whether leakage dominates

The active-versus-leakage decomposition explains the apparent contradiction in
the net metric:

- Cora diffusion: 12.48% active recovery minus 12.99% leakage gives -0.51% net.
- Citeseer diffusion: 15.94% active recovery minus 20.88% leakage gives -4.94% net.
- Pubmed diffusion: 15.56% active recovery minus 6.01% leakage gives 9.56% net.

Propagation recovers active signal on all three datasets. Net reconstruction
becomes positive when the feature representation is dense enough, or the operator
is conservative enough, that leakage remains below the recovered amount.

### 8.2 Support ranking reveals signal hidden by NRMSE

On Cora, diffusion increases support AP from 0.013 to 0.160. On Citeseer it
increases AP from 0.009 to 0.131. These absolute and relative improvements show
that propagation identifies true active coordinates far better than Zero, even
when final coordinate-wise recovery is negative. AP must nevertheless be paired
with Active Recovery and FP Leakage because it does not assess reconstructed
magnitudes.

### 8.3 Message recovery can differ from feature recovery

On Pubmed and OGBN-Arxiv, Aggregate Recovery substantially exceeds Feature
Recovery, indicating that neighborhood aggregation preserves or combines useful
reconstructed signal. On final Cora diffusion, aggregation shifts the result only
from -0.51% feature recovery to 0.12% message recovery. The earlier Cora checkpoint
is more favorable: iteration 10 gives 3.00% feature recovery and 8.35% aggregate
recovery. Citeseer final messages remain worse than Zero despite positive support
and active-coordinate diagnostics.

### 8.4 Propagation depth is dataset dependent

Cora and Citeseer diffusion peak around iteration 10 and then decline. Pubmed and
OGBN-Arxiv continue improving through later checkpoints, while adjacency usually
converges or deteriorates earlier than diffusion. A single final checkpoint is
therefore not a neutral summary of reconstruction ability across datasets.

### 8.5 Partition skew has limited intrinsic effect

IID and non-IID panels preserve nearly identical method orderings and similar
means. Under the tested setup, feature sparsity and propagation operator dominate
intrinsic reconstruction more strongly than label-partition skew.

## 9. Claims supported by the completed experiment

The completed data support the following statements:

1. Feature propagation recovers real active-coordinate signal on Cora, Citeseer,
   and Pubmed.
2. Cora and Citeseer final NRMSE is dominated by off-support leakage rather than
   an absence of recovered support.
3. Diffusion ranks sparse active coordinates much better than Zero on Cora and
   Citeseer.
4. Cora and Citeseer have positive reconstruction windows at earlier diffusion
   checkpoints, despite weak or negative final recovery.
5. Pubmed and OGBN-Arxiv show positive literal and aggregate recovery at the final
   checkpoint.
6. OGBN-Arxiv's simple mean baselines outperform propagation under squared-error
   reconstruction and must remain in the comparison.

The completed data do not yet support the following stronger statements:

1. They do not decompose aggregate messages into active-support recovery,
   off-support message leakage, and their interaction.
2. They do not compare trained hidden states `h_full`, `h_zero`, and `h_prop`.
3. They do not compare logits or prediction distributions under one frozen model.
4. They do not provide a same-topology downstream comparison between propagation
   and zero-filled remote features. The legacy downstream `zero_hop` condition
   removes the expanded boundary graph and is not the same intervention.

## 10. Recommended paper presentation

For the main text, report a compact table with Active Recovery, FP Leakage,
Support AP where applicable, and Aggregate Recovery. Move NRMSE and the full
trajectory to the appendix. The key Cora statement can read:

> On Cora, diffusion removes 12.5% of the Zero error on truly active feature
> coordinates and increases support AP from 0.013 to 0.160. This recovered signal
> is offset by 13.0% false-positive energy on inactive coordinates, yielding
> -0.5% final coordinate recovery. The cross-boundary aggregate is approximately
> tied with Zero at iteration 50 but recovers 8.4% of Zero message error at
> iteration 10. Thus propagation identifies and partially reconstructs genuine
> sparse feature signal, while prolonged propagation introduces diffuse
> off-support leakage.

This wording establishes the positive reconstruction result without hiding its
failure mode or claiming that the current intrinsic metrics explain downstream
accuracy. A subsequent message-decomposition and frozen-hidden-state experiment
can extend the evidence from feature support to task-relevant representations.
