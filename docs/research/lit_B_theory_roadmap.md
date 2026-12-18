# Lit-B: Theory roadmap for FedProp

*When and why does boundary feature imputation help subgraph federated learning?*

Status: research note, 2026-12-18. Evidence tags:

- **[V]** means verified in the primary source text (I read the PDF text), or verified by exact algebra plus a numerical check, which is stated where used.
- **[I]** means inferred, derived here but not yet checked line by line, or recalled from memory.
- **[D]** is a derivation of mine. It has a proof sketch and is numerically sanity-checked where noted. It still needs a careful write-up.

---

## 0. Bottom line

1. **The convergence and fixed-point result is not novel.** Rossi et al. (LoG 2022, arXiv 2111.12128) prove convergence and the closed-form steady state for the reset-propagation iteration (their Proposition 3.2) [V].
   - Their setting is $\tilde A = D^{-1/2}AD^{-1/2}$ with no self-loops.
   - Their Proposition 3.1 also proves that principal sub-matrices of the normalised Laplacian are invertible [V].
   - Zhu, Ghahramani and Lafferty (ICML 2003) give the harmonic, random-walk and maximum-principle view [V for the harmonic, random-walk and maximum-principle wording; I for the exact formula, whose glyphs were garbled in extraction].
   - The paper should cite these results and claim only the unification across $P$. That unification is small.
2. **The significant contribution is a "when does it help" theorem.** I propose a CSBM boundary-node theorem (T1).
   - It gives exact mean-mass, signal and noise for zero-fill, FedProp and true aggregation at a client-boundary node.
   - It predicts clean phase boundaries:
     - FedProp beats zero-fill iff $|1+(K-1)\Gamma|>1$ in the large-degree random-partition limit, where $\Gamma=(p-q)/(p+q)$;
     - FedProp hurts under mild heterophily;
     - zero-fill suffers a degree-independent mean shift whenever features are not centred, as with bag-of-words features.
   - I found no prior CSBM analysis of missing cross-client neighbours or features (searches in §7). A small simulation matches the finite-degree formula to within about 20% (§2.5).
3. **There are two supporting results with clean proofs.**
   - (T2) A two-sided imputation-error bound via *excess energy* divided by boundary anchoring. It is exact for any PSD energy, including the heat kernel.
   - (T4) A FedAvg error-floor theorem that makes FedGCN's heuristic "$\lesssim$" floor rigorous in the LLCG $\kappa^2$ form. It plugs in T2 through a feature-Lipschitz lemma (T3).
4. **There is a code-level finding the theory exposes.** The repo builds $P=D^{-1/2}(A+I)D^{-1/2}$ with *client-subgraph degrees* (`gcn_normalized_operator`, `get_propagation_matrix`) [V in code].
   - The symmetric fixed point equals $D_U^{1/2}\,H(D_V^{-1/2}x_V)$, where $H$ is the random-walk harmonic extension [V algebra plus numeric check, error $10^{-16}$].
   - So the imputed remote features are shrunk by about $\sqrt{d_u^{\text{loc}}/d_i}$. That is about $1/\sqrt K$ under a random partition; the simulation measured 0.50 at $K=4$.
   - Fix this, or state the theory for $D^{1/2}$-conjugated signals.

---

## 1. Setup and notation

- **Global graph.** $G=(\mathcal V,E)$ with adjacency $A$ and features $X\in\mathbb R^{n\times d}$.
- **Client $k$.**
  - Owns $V=V_k$, with $X_V$ known.
  - Knows its 1-hop remote set $U=N(V)\setminus V$ and the edges $E_{VV}\cup E_{VU}$.
  - In the **leaf model**, there are no $U$–$U$ edges.
- **Client-visible graph.** $G_k$, with Laplacian $L$ (combinatorial) or $Q=I-P$ for a propagation operator $P$.
- **Reset iteration.** $X^{t+1}=PX^t$, then $X^{t+1}_V\leftarrow X_V$. Its fixed point is $X_U^\*=(I-P_{UU})^{-1}P_{UV}X_V$.
- **Operators.**
  - $P_{\text{sym}}=\hat A=D^{-1/2}\tilde AD^{-1/2}$ with $\tilde A=A+I$.
  - $P_{\text{rw}}=D^{-1}\tilde A$.
  - $P_h=I-hL_{\text{sym}}$.
  - $P_\tau=e^{-\tau L_{\text{sym}}}$.
- **Energies.**
  - $\mathcal E_Q(X)=\tfrac12\operatorname{tr}(X^\top QX)$ with $Q=I-P$.
  - For $P_{\text{rw}}$, the fixed point is the combinatorial harmonic extension, because self-loops cancel: $D-\tilde A=D_A-A$ [V algebra].
- **Error.** $E=X^{\text{true}}-X^\*$, supported on $U$.

---

## 2. Candidate theorems, ranked by impact × feasibility

| Rank | Theorem | Impact | Feasibility | Novelty margin |
|---|---|---|---|---|
| 1 | **T1: CSBM boundary-node theorem** (zero-fill vs FedProp vs truth) | High: the headline "when and why" | Medium. The exact conditional form is easy; concentration needs Baranwal-style arguments | Large: no prior CSBM analysis of missing cross-client features found |
| 2 | **T2: Two-sided excess-energy bound**, plus the normalisation lemma | Medium | High (done, numerically checked) | Moderate: localises and sharpens known sampling bounds; the normalisation lemma is useful to practitioners |
| 3 | **T4: FedAvg floor with imputed boundaries** (uses T3) | Medium–high (connects to FedGCN and LLCG) | Medium | Moderate: a rigorous version of FedGCN's heuristic floor, plus an explicit FedProp vs zero-fill comparison |
| 4 | **T5: Privacy proposition** (no extra channel; node-level DP caveat) | Low–medium | High | Small, but pre-empts reviewer questions |
| 5 | **T6 (stretch): Linear-GCN separation** (two-sided least-squares perturbation) | Medium | Medium | Turns T4's upper-bound comparison into a genuine separation |
| 6 | **T3: Feature-perturbation Lipschitz lemma** (supporting) | Low (technical) | High | Low: same algebra as PipeGCN Lemmas A.6–A.8 |

### 2.1 T1 (headline): Boundary-node signal-to-noise under CSBM

**Model** (Baranwal, Fountoulakis and Jagannath, ICML 2021, arXiv 2102.06966; their definitions [V]):

- $n$ nodes, balanced classes $y_i\in\{0,1\}$.
- Edges are independent, with probability $p$ within a class and $q$ across classes.
- $X_i\sim\mathcal N(m_{y_i},\tfrac1d I)$, with $m_0=\mu$ and $m_1=\nu$.
- Graph convolution: $\tilde X=D^{-1}\tilde AX$ with $\tilde A=A+I$.
- Their density condition (Assumption 2): $p,q=\omega(\log^2 n/n)$ and $\Gamma(p,q)=\frac{p-q}{p+q}=\Omega(1)$ [V].

Write $c=(\mu+\nu)/2$ (the "centre") and $\delta=\mu-\nu$. Let $s_i=+1$ if $y_i=0$ and $-1$ otherwise. Then $m_{y_i}=c+s_i\delta/2$.

**Partition and imputation.**

- Nodes are assigned to $K$ clients independently and uniformly. This is the "random partition"; label-skew is handled in a remark.
- Client $k$ sees every edge with at least one endpoint in $V_k$ (the leaf model).
- Under $P_{\text{rw}}$ the FedProp fixed point is $\hat x_u=\frac1{m_u}\sum_{i\in N(u)\cap V_k}x_i$, with $m_u=|N(u)\cap V_k|$ [V algebra: self-loop cancels].
- Aggregation at $v\in V_k$ is the closed-neighbourhood mean with global degree $D_v=1+\deg v$. The client knows all edges of its own nodes.

The three aggregates are:

- **Truth:** $h^{T}_v=\frac1{D_v}\sum_{j\in N[v]}x_j$.
- **Zero-fill:** $h^{0}_v=\frac1{D_v}\sum_{j\in N[v]\cap V_k}x_j$.
- **FedProp:** $h^{FP}_v=\frac1{D_v}\big[\sum_{j\in N[v]\cap V_k}x_j+\sum_{u\in R_v}\hat x_u\big]$, where $R_v=N(v)\setminus V_k$.

**Lemma 1.1 (exact linear-Gaussian form) [D, V algebra].** Condition on $(A,y,\pi)$. Each scheme is $h_v^\bullet=\sum_j\alpha^\bullet_{vj}x_j$, so

$$h_v^\bullet\sim\mathcal N\Big(M_v\,c+s_vS_v\,\tfrac{\delta}{2},\ \tfrac{N_v}{d}I\Big),\quad M_v=\textstyle\sum_j\alpha_{vj},\ S_v=s_v\sum_j\alpha_{vj}s_j,\ N_v=\|\alpha_{v\cdot}\|_2^2 .$$

The FedProp weights are:

$$\alpha^{FP}_{vi}=\tfrac1{D_v}\Big[\mathbf 1\{i\in N[v]\cap V_k\}+\sum_{u\in R_v}\tfrac{\mathbf 1\{i\in N(u)\cap V_k\}}{m_u}\Big].$$

Node $v$ itself receives the extra weight $\frac1{D_v}\sum_{u\in R_v}1/m_u$. Call this the **self-reinforcement term**: $v$'s own feature leaks back through its remote neighbours' imputations.

**Proposition 1.2 (finite degree; tree-like neighbourhoods) [D].** Let $v$ have $n_K$ known neighbours and $n_R$ remote neighbours, and let every remote neighbour have $m$ known neighbours. Assume locally tree-like neighbourhoods: the imputation pools overlap only in $v$, and neighbour labels are conditionally independent given the parent, with $\mathbb E[s_as_b]=\Gamma$ per edge. Taking expectation over the neighbour labels gives the following.

| Scheme | $D_v\,\mathbb E S_v$ | $D_v^2 N_v$ | $\mathbb E M_v$ |
|---|---|---|---|
| Truth | $1+(n_K+n_R)\Gamma$ | $D_v$ | $1$ |
| Zero-fill | $1+n_K\Gamma$ | $1+n_K$ | $(1+n_K)/D_v$ |
| FedProp (rw) | $1+\tfrac{n_R}{m}+n_K\Gamma+n_R(1-\tfrac1m)\Gamma^2$ | $(1+\tfrac{n_R}{m})^2+n_K+n_R\tfrac{m-1}{m^2}\ (+\text{overlap})$ | $1$ |

- The overlap term for dense pools is about $n_R/m+n_R^2K/n$. I used this in the simulation's prediction.
- The $\Gamma^2$ is two-hop signal: $\mathbb E[s_vs_i]=\mathbb E[s_vs_u]\,\mathbb E[s_us_i]$.
- FedProp's $M_v\equiv1$ because $P_{\text{rw}}$ is row-stochastic: $(I-P_{UU})^{-1}P_{UV}\mathbf 1=\mathbf 1$. This is **affine equivariance** [V algebra].

**Theorem 1.3 (large-degree random-partition limit) [D].** Assume:

- $K$ is fixed;
- the CSBM density condition holds, so degrees concentrate at $\bar D\approx n(p+q)/2\to\infty$;
- $K^2(p+q)\to0$, so imputation pools overlap negligibly.

Then w.h.p., uniformly over nodes, with remote fraction $r=(K-1)/K$:

$$S^T\to\Gamma,\quad S^0\to\tfrac{\Gamma}{K},\quad S^{FP}\to\tfrac{\Gamma\,(1+(K-1)\Gamma)}{K};\qquad \bar DN^T\to1,\ \bar DN^0\to\tfrac1K,\ \bar DN^{FP}\to\tfrac1K;\qquad M^0\to\tfrac1K,\ M^{FP}=M^T=1.$$

Define the per-node SNR $\rho=S^2/(\bar DN)$. Then:

$$\rho^T=\Gamma^2,\qquad \rho^0=\frac{\Gamma^2}{K},\qquad \rho^{FP}=\frac{\Gamma^2(1+(K-1)\Gamma)^2}{K},\qquad \frac{\rho^{FP}}{\rho^0}=(1+(K-1)\Gamma)^2 .$$

For a general remote fraction $r$, replace $1/K$ by $1-r$:

$$\frac{\rho^{FP}}{\rho^0}=\Big(1+\frac{r\Gamma}{1-r}\Big)^2,\qquad \frac{\rho^{FP}}{\rho^T}=\frac{((1-r)+r\Gamma)^2}{1-r}.$$

**Corollary 1.4 (phase diagram) [D].**

- (a) **FedProp beats zero-fill in SNR iff $|1+(K-1)\Gamma|>1$.** That is, iff $\Gamma>0$ or $\Gamma<-2/(K-1)$.
  - For $-2/(K-1)<\Gamma<0$, FedProp is strictly worse. Mild heterophily is the failure regime.
  - For $\Gamma<-2/(K-1)$, the FedProp signal flips sign relative to the truth. Under FedAvg, with interior and boundary nodes mixed, a single classifier cannot serve both. Treat this as failure too.
- (b) **FedProp can exceed 1-hop truth.** This happens iff $(1-r)+r\Gamma>\sqrt{1-r}$; for small $r$, roughly when $\Gamma>1/2$. The reason is that the imputed neighbours are denoised two-hop averages: noise $1/m$ instead of $1$.
  - So the fair oracle has the same receptive field, for example true two-hop SGC.
  - Report this honestly. It is a strength of the theory, not a bug.
- (c) **Mean shift (centre mass).** Take the projected statistic $t_v=\langle\hat\delta,h_v-c\rangle$ with $\hat\delta=\delta/\|\delta\|$, and threshold at $0$. The class-$s$ error is
  $$\Phi\!\Big(-\frac{S_v\|\delta\|/2+s\,(M_v-1)\langle\hat\delta,c\rangle}{\sqrt{N_v/d}}\Big).$$
  - **Zero-fill** has $M_v=1-r_v$. Its offset $(1-M_v)\langle\hat\delta,c\rangle$ does not shrink with degree.
  - If $|\langle\hat\delta,c\rangle|\,r_v>S_v\|\delta\|/2$, one class is misclassified with probability $\to1$ as $d\bar D\to\infty$.
  - With a random partition, the shared bias $b$ can absorb a common $M$. Under community or METIS/Louvain partitions, though, interior nodes ($M=1$) and boundary nodes ($M\approx 1-r$) coexist, and no single $b$ works.
  - **FedProp (rw)** has $M\equiv1$ and is immune.
  - This is directly relevant to Planetoid datasets, whose features are non-negative bag-of-words, so $c\neq0$ [I: the features are non-negative; the magnitude of $\langle\hat\delta,c\rangle$ should be measured].
- (d) **Separability thresholds** [I, following Baranwal et al.'s Part 2 argument: a union bound over nodes with Gaussian tails, which does not need independence across nodes]. Linear separability w.h.p. when $\|\delta\|=\omega\big(\sqrt{\log n/(d\bar D)}\,/\sqrt{\rho^\bullet}\big)$. The threshold therefore scales as:
  - $\sqrt K/\Gamma$ for zero-fill;
  - $\sqrt K/(\Gamma|1+(K-1)\Gamma|)$ for FedProp;
  - $1/\Gamma$ for truth.
  Baranwal et al.'s threshold for $\tilde X$ is $\|\delta\|=\omega(\log n/\sqrt{dn(p+q)/2})$ [V].

**Remarks.**

- **Self-reinforcement at $\Gamma=0$.** FedProp still gains, because $v$'s own feature gets about $K$ times the weight. With $n_R/m\approx K-1$ and $n_K\approx\bar D/K$, $\rho^{FP}/\rho^T\approx K^3\bar D/(K^3+\bar D)$, which is about 36 at $K=4$, $\bar D=80$ (simulation: about 23×). The ratio is bounded by $K^3$, but the absolute SNR at $\Gamma=0$ vanishes as $\bar D$ grows, so the gain is a finite-degree effect.
  - Part of FedProp's empirical gain may therefore be an implicit self-loop reweighting.
  - **Required ablation:** a GCN with self-loop weight $\lambda_{\text{self}}\in\{1,K\}$, and an "anonymous stub" variant (below).
- **Anonymous stubs.** Suppose a client knows only that $v$ has $n_R$ external edges, without remote identities. Then every stub is its own leaf, $m_u=1$ and $\hat x_u=x_v$, so FedProp collapses to pure self-loop reweighting.
  - The *only* information FedProp adds beyond that is which local nodes share a remote neighbour: the pools with $m_u>1$, which carry the $\Gamma^2$ term.
  - This is a clean, publishable ablation, and it sharpens the privacy discussion (T5).
- **Label-skew partitions** [D, unverified]. Let client $k$ have class proportions $\pi_k$. Then
  $$\mathbb E[\hat x_u\mid y_u]=c+\delta/2\cdot\frac{\pi_k(y_u)p-\pi_k(1-y_u)q}{\pi_k(y_u)p+\pi_k(1-y_u)q}\cdot s_u .$$
  - This is asymmetric between the classes, so imputations are biased toward the client's majority class.
  - $\Gamma^2$ becomes $\Gamma\cdot\Gamma_k^{\text{eff}}$, and the centre mass also shifts.
  - Prediction: FedProp gains shrink under strong Dirichlet label skew.
- **Symmetric normalisation (the code's choice).** Lemma 2.3 gives $\hat x_u^{\text{sym}}\approx\sqrt{m_u/d_i}\cdot\hat x^{\text{rw}}_u$. So $M^{FP}_{\text{sym}}\approx(1-r)+r/\sqrt K$, and FedProp-sym inherits a smaller version of zero-fill's mean shift.

**Closest prior.**

- Baranwal et al. 2021 [V]: separability with full features and graph.
- Baranwal et al. ICLR 2023 (arXiv 2204.09297): multi-layer, number of convolutions [V abstract-level only].
- Wu et al. ICLR 2023 (arXiv 2212.10701): mixing vs denoising mean/variance tracking under CSBM [V abstract-level]. This is the closest *technique*: the mean/variance bookkeeping per convolution.
- FedGCN (NeurIPS 2023): an SBM table of $\|I_{\text{local}}-I_{\text{glob}}\|$ for 0, 1 and 2-hop *communication* [V]. It has no imputation, no separability and no heterophily sign analysis.

**Novelty margin.** Large. It is the first CSBM statement about *imputed* boundary neighbours, with:

- a sign-sensitive phase boundary;
- a mean-shift term for zero-fill;
- the self-reinforcement and anonymous-stub decomposition.

**Proof plan.**

1. Lemma 1.1 is exact.
2. Concentration of $n_K,n_R,m_u$ comes from binomial tails and a union bound under $p,q=\omega(\log^2n/n)$.
3. Concentration of $\sum_j\alpha_{vj}s_j$ comes from Hoeffding, conditioned on the tree-like event. Bound the overlap contributions by $O(K^2(p+q))$.
4. The Gaussian tail and union bound for separability follow Baranwal et al. Part 2.

Writing time is an estimate of about 1–2 weeks for a careful appendix.

### 2.2 T2: Excess-energy bound on imputation error (two-sided, operator-agnostic)

**Theorem 2.1 [D; V algebra and numeric check].** Let $Q=I-P\succeq0$ be any PSD energy on the client graph with $Q_{UU}\succ0$, for example $P$ symmetric with $\rho(P_{UU})<1$. Let $X^\*$ be the $\mathcal E_Q$-minimiser with $X_V$ fixed, and $E=X^{\text{true}}-X^\*$. Then

$$\operatorname{tr}(E_U^\top Q_{UU}E_U)=\Delta_Q(X):=\operatorname{tr}(X^\top QX)-\operatorname{tr}\big(X_V^\top (Q/Q_{UU})X_V\big),$$

where $Q/Q_{UU}=Q_{VV}-Q_{VU}Q_{UU}^{-1}Q_{UV}$ is the Schur complement. Hence

$$\frac{\Delta_Q(X)}{\lambda_{\max}(Q_{UU})}\ \le\ \|E\|_F^2\ \le\ \frac{\Delta_Q(X)}{\lambda_{\min}(Q_{UU})}=\frac{\Delta_Q(X)}{1-\rho(P_{UU})}.$$

The numeric check on a random graph with $P_{\text{sym}}$ gave $10.08\le13.45\le21.93$. The identity held to machine precision.

**Proof.** $X^\*$ minimises the convex quadratic over the affine set, so the cross term vanishes: $(QX^\*)_U=0$ and $E_V=0$. This gives the Pythagorean split $\mathcal E(X)=\mathcal E(X^\*)+\mathcal E(E)$. The value $\mathcal E(X^\*)$ is the Schur-complement form. Rayleigh bounds finish the proof.

**Corollaries.**

- (a) **Local (combinatorial) $L$.** $\Delta_L(X)\le\mathcal E_\partial(X):=\sum_{(i,j)\in E_k,\ \{i,j\}\cap U\ne\emptyset}\|x_i-x_j\|^2$. Edges inside $V$ are unchanged by imputation. So
  $$\|E\|_F^2\le\frac{\mathcal E_\partial(X)}{\lambda_{\min}(L_{UU})}.$$
  This reads as **boundary roughness over anchoring**. The numeric check gave $28.6\le126.5$.
- (b) **Leaf model.** $L_{UU}=\operatorname{diag}(m_u)$, so $\lambda_{\min}=\min_um_u$, and the error is exact per node: $e_u=x_u-\bar x_{N(u)\cap V}$.
- (c) **Bandlimited signals.** If $x\in PW_\omega$ (spectrum at most $\omega$), then $\|E\|\le\sqrt{\omega/\lambda_{\min}(L_{UU})}\,\|x\|$.
  - This is the "$m=1/2$" analogue of Anis, Gadde and Ortega (IEEE TSP 2016, arXiv 1510.00297), Theorem 2: $\|\hat f_m-f\|\le2(\omega/\Omega_k(S))^m\|f\|$ for $\hat f_m=\arg\min\|L^my\|$ subject to $y_S=f_S$ [V].
  - Their $\Omega_1(S)\ge\lambda_{\min}(L_{S^cS^c})$, and $\lambda_{\min}(L_{UU})$ is the Dirichlet eigenvalue of $U$.
  - Pesenson's $\Lambda$-removable sets are the same constant: $\|\varphi\|\le\Lambda\|L\varphi\|$ for $\varphi$ supported on $U$ [I: definition from a secondary snippet; the 2008 Trans. AMS text was not read].
- (d) **CSBM leaf model.** $\mathbb E\|e_u\|^2=\frac{(1-\Gamma)^2\|\delta\|^2}{4}+1+\frac1{m_u}$. Zero-fill has $\mathbb E\|x_u\|^2=\|c\|^2+\frac{\|\delta\|^2}{4}+1$. FedProp wins in mean-squared error iff $\|c\|^2+\Gamma(2-\Gamma)\|\delta\|^2/4>1/m$ [D]. The irreducible noise "1" cancels.

**Lemma 2.3 (normalisation) [V algebra plus numeric check].** For $P=D^{-1/2}\tilde AD^{-1/2}$,
$$X_U^\*=D_U^{1/2}\,H\big(D_V^{-1/2}X_V\big),$$
where $H$ is the combinatorial harmonic extension on the client graph.

- With client-subgraph degrees, $d_u=m_u+1$ while $d_i$ is large. Imputed magnitudes are therefore scaled by about $\sqrt{m_u/d_i}$.
- $P_{\text{sym}}$ does not preserve constants: its null energy direction is $D^{1/2}\mathbf 1$.
- $P_{\text{rw}}$ is affine-equivariant.

**Remark on the heat kernel.** For $P=e^{-\tau L}$, Theorem 2.1 still applies with $Q=I-e^{-\tau L}=g(L)$, where $g(\lambda)=1-e^{-\tau\lambda}$.

- This is a monotone spectral transform, so the fixed point is the minimiser of a *different*, non-local energy, not of $\operatorname{tr}X^\top LX$. This agrees with the established notes.
- $Q$ is dense, so Corollary (a) does not localise.

**Degeneracy literature (relevance check).**

- Nadler, Srebro and Zhou (NeurIPS 2009): Laplacian SSL degenerates in $d\ge2$ as unlabelled data $\to\infty$ with labelled data fixed [V abstract-level].
- El Alaoui et al. (COLT 2016, arXiv 1603.00564): $\ell_p$ Laplacian is degenerate and "spiky" for $p\le d$, and smooth for $p\ge d+1$ [V abstract-level].
- Slepčev and Thorpe (arXiv 1707.06213) refine this to $p>d$, with caveats [V snippet].
- Calder et al., Poisson learning (ICML 2020, arXiv 2006.11184): low-label-rate degeneracy [V abstract-level].
- **These do not apply in FedProp's regime.**
  - Every $u\in U$ is adjacent to a known node.
  - The known fraction is large.
  - The leaf-model solution is a convex combination of known neighbours: maximum principle, no spikes.
- **They become relevant** if one extends to $L\ge2$ hops of remote chains with few anchors, or to tiny clients. State that scope explicitly.

**Novelty margin.** Moderate. The two-sided Schur form and the boundary-energy localisation are clean and easy to verify. Their main value is making the downstream theorems quantitative. Present the lemma as *ours*, but credit Anis et al., Pesenson and ZGL.

### 2.3 T3 (supporting lemma): Feature-perturbation Lipschitzness of a two-layer GCN

**Statement [I/D].** Let $f(X;W)=\hat A\,\sigma(\hat AXW_1)W_2$ with $E$ supported on rows $U$. Then

$$\|[f(X+E)-f(X)]_{\mathcal T}\|_F\le C_\sigma\|W_1\|_2\|W_2\|_2\,\|\hat A_{\mathcal T,:}\|_2\,\|\hat A_{:,U}\|_2\,\|E_U\|_F .$$

Assume, in the style of PipeGCN Assumptions A.1–A.3 [V]:

- the loss is $C_{\text{loss}}$-Lipschitz and $L_{\text{loss}}$-smooth;
- $\sigma$ is $C_\sigma$-Lipschitz and $L_\sigma$-smooth;
- $\|W\|_F\le B_W$, $\|P\|_F\le B_P$ and $\|X\|_F\le B_X$.

Then the gradient satisfies

$$\|\nabla_W\ell(X+E)-\nabla_W\ell(X)\|\le L_X\|E_U\|_F,\qquad L_X=\mathrm{poly}(B_W,B_X,C_\sigma,L_\sigma,C_{\text{loss}},L_{\text{loss}})\cdot\|\hat A_{:,U}\|_2 .$$

**Proof.** Chain rule plus telescoping. The algebra is identical to PipeGCN Lemmas A.6–A.8 (arXiv 2203.10428), with "staleness error" replaced by "imputation error". The Lipschitz-smoothness of the GCN loss is Cong et al. 2021, Lemma 1, as cited in PipeGCN Lemma A.11 [V citation; the content of Cong et al. was not read].

**Pitfall.** ReLU is not $L_\sigma$-smooth. Either state the theory for smooth activations (softplus or GELU), or restrict to the output bound and use an a.e. argument.

Locality: only training nodes within 2 hops of $U$ are affected, and $\|\hat A_{:,U}\|$ is small when the boundary is small.

### 2.4 T4: FedAvg error floor with imputed boundaries

**Prior results.**

- **FedGCN, Theorem 5.6 [V].** Under Assumptions 5.3–5.5:
  - λ-smoothness;
  - bounded global variability $\|\nabla f_k-\nabla f\|\le\sigma_G$;
  - bounded gradients $G$.

  With $\eta\le1/\lambda$, the bound is
  $$\frac1T\sum_t\mathbb E\|\nabla f(w_{t-1})\|^2\le\frac{2}{\eta T}(f(w_0)-f^\*)+\frac{\lambda}{K}\eta\|I_{\text{local}}-I_{\text{glob}}\|^2+4\eta^2E^2G^2\lambda^2,$$
  with $I_{\text{local}}=KX_k^\top A_k^\top A_k^\top A_kA_kX_k$ and $I_{\text{glob}}=X^\top A^\top A^\top AAX$.
  - The analysed model is a 2-layer GCN with ReLU and softmax.
  - **What the floor term is.** It is built on Yu et al. (AAAI 2019, arXiv 1807.06629), Theorem 1. That bound is $\frac{2}{\gamma T}(f_0-f^\*)+4\gamma^2I^2G^2L^2+\frac{L}{N}\gamma\sigma^2$, where $\sigma^2$ is the *stochastic-gradient variance* [V].
  - FedGCN places $\|I_{\text{local}}-I_{\text{glob}}\|^2$ in the slot of the variance term [V form; I interpretation]. It therefore vanishes as $\eta\to0$.
  - The link $\|\nabla f_k-\nabla f\|\lesssim\|I_{\text{local}}-I_{\text{glob}}\|$ (Appendix G, eqs. 22–27, 40–41) uses "$\lesssim$". It assumes "$X^\top A^\top\phi(AXW)$ is λ-smooth w.r.t. $X^\top A^\top AX$". It also upper-bounds the label term by the prediction term on the grounds that "training makes $\phi(AXW)$ close to $Y$" (eq. 23) [V].
  - **Conclusion: this floor is heuristic.**
- **LLCG, Theorem 1 [V].**
  - Local-global gradient discrepancy: $\kappa^2=\kappa_A^2+\kappa_X^2$.
  - $\kappa_A^2=\max_p\|\nabla L^{\text{local}}_p(\theta)-\nabla L^{\text{full}}_p(\theta)\|^2$ is the "oblivious to the full graph" part.
  - $\kappa_X^2$ is node-feature heterogeneity; it is 0 for i.i.d. node assignment.
  - Parameter averaging gives $\frac1T\sum\mathbb E\|\nabla L(\bar\theta_t)\|^2=O(1/\sqrt{PT})+O(\kappa^2+\sigma_{\text{bias}}^2)$. The second term is an irreducible residual, removed by server correction (Theorem 2).
- **PipeGCN, Theorem 3.1 / A.12 [V].** Stale boundary features and gradients still give $O(T^{-2/3})$. The staleness error is $O(\eta)$, so it vanishes. This is a different mechanism from a fixed bias.

**Theorem 4.1 (proposed) [D].** Notation:

- $F^\star(w)=\sum_k\omega_kf_k(w;X^{\text{true}}_{U_k})$ is the *oracle-boundary* objective, i.e. what FedGCN-1-hop-style exact communication would give.
- FedAvg runs on $f_k^\phi(w)=f_k(w;\hat X^\phi_{U_k})$, with $\phi\in\{0,\mathrm{FP}\}$.

Assume:

- each $f_k^\phi$ is $L$-smooth;
- local stochastic-gradient variance is at most $\sigma^2$;
- dissimilarity is at most $\zeta^2$;
- T3 holds on the iterate domain.

Then for $\eta\lesssim1/(LE)$, the standard local-SGD analysis applies (e.g. Koloskova et al. 2020's unified theory [I]; any FedAvg bound with heterogeneity works):

$$\frac1T\sum_t\mathbb E\|\nabla F^\star(\bar w_t)\|^2\le 2\,\mathrm{Rate}_{\text{FedAvg}}(F^\phi;\eta,E,T,\sigma,\zeta)+2\kappa_\phi^2,\qquad \kappa_\phi^2:=\Big(\sum_k\omega_kL_X\|E_k^\phi\|_F\Big)^2 .$$

**Proof.**

1. $\|\nabla F^\star\|^2\le2\|\nabla F^\phi\|^2+2\|\nabla F^\star-\nabla F^\phi\|^2$.
2. Apply T3 per client.

The biased-gradient view is in Ajalloeian and Stich (arXiv 2008.00051) [V abstract-level].

**Corollary 4.2 [D].** Plugging in:

- $\|E_k^{0}\|_F=\|X_{U_k}\|_F$ exactly;
- $\|E_k^{FP}\|_F^2\le\Delta_{Q,k}/\lambda_{\min}(Q^{(k)}_{UU})$ from T2.

FedProp's guaranteed floor is lower than zero-fill's whenever

$$\sum_k\omega_k\sqrt{\Delta_{Q,k}/\lambda_{\min}(Q^{(k)}_{UU})}<\sum_k\omega_k\|X_{U_k}\|_F .$$

The per-client sufficient condition reads: excess boundary energy is less than anchoring × boundary feature mass. Under CSBM, T2(d) turns this into $\|c\|^2+\Gamma(2-\Gamma)\|\delta\|^2/4>1/m$.

**Caveats.**

- (i) This compares *upper bounds*. It is not a proof that FedProp trains better. T1 and T6 supply the separation.
- (ii) Even the oracle $F^\star$ differs from the centralised loss, because $U$–$U$ edges and remote degrees are missing. A **structural floor** $\kappa_{\text{struct}}$ is shared by all fill methods, and FedProp cannot remove it. State the total floor as $2(\kappa_\phi+\kappa_{\text{struct}})^2$.
- (iii) Present the floor as an LLCG-type $O(\kappa^2)$ that does *not* vanish with $\eta$, and explicitly contrast it with FedGCN's $\eta$-scaled heuristic.

**Novelty margin.** Moderate. It gives a rigorous, imputation-specific instance of LLCG's $\kappa_A$, with a computable bound from T2. The paper can report the measured $\Delta_{Q,k}/\lambda_{\min}$ per dataset and client as a diagnostic that predicts gain.

### 2.5 Numerical sanity check of T1 (tiny; not a result)

Setup: n=3000, average degree 80, K=4 random partition, scalar projected features with class means ±0.3 and unit noise, 4 repetitions. Script: `/tmp/claude-2705595/-home-bkipkiru-projects/97d2663f-6d8a-566a-a62c-6fedd1b33ceb/scratchpad/sim/csbm_sanity_check.py` (scratch, not durable). The SNR is computed over the client-0 boundary nodes.

| Γ | SNR₀/SNR_T (sim / pred) | SNR_FP/SNR_T (sim / pred) | SNR_FP/SNR₀ (sim / pred) |
|---|---|---|---|
| +0.8 | 0.26 / 0.26 | 1.64 / 1.39 | 6.23 / 5.39 |
| +0.5 | 0.29 / 0.28 | 1.14 / 0.88 | 3.91 / 3.17 |
| +0.2 | 0.27 / 0.33 | 0.71 / 0.67 | 2.61 / 2.04 |
| 0.0 | (SNR_T ≈ 0) | 23 / 29 (self-reinforcement) | 9.6 / 7.6 |
| −0.3 | 0.18 / 0.19 | 0.03 / 0.03 | **0.16 / 0.15** (FedProp loses) |

- The predictions use the finite-degree formula from Proposition 1.2, including overlap terms. Residual gaps of about 20% come from common-neighbour correlations that the formula ignores.
- The large-degree limits converge slowly; for example, $(1+3\cdot0.8)^2=11.6$ vs 6.2 at degree 80. **State Proposition 1.2 as the main finite-degree theorem.**
- The same run confirmed Lemma 2.3 to $2\times10^{-16}$ and measured the sym/rw imputation ratio at 0.50, equal to $1/\sqrt K$.

### 2.6 T5: Privacy proposition

**Proposition 5.1 [D; elementary].** In FedProp, client $k$'s update is $\Delta_k^t=\mathcal U(w_t;\mathcal D_k')$ with $\mathcal D_k'=(X_{V_k},Y_{V_k},A^{\text{vis}}_k,\Phi(X_{V_k},A^{\text{vis}}_k))$, a deterministic function of local data.

- (a) The transcript seen by the server or other clients has the same *form* as FedAvg on the client-visible graph. No message carries features, embeddings or aggregates of any node, and no cross-client message exists.
- (b) Any **client-level** DP mechanism that is agnostic to the update function carries over unchanged, for example DP-FedAvg with clipping and Gaussian noise [I: McMahan et al. 2018, not re-read].
- (c) **Caveat for node-level (record-level) DP.** One node's features now influence more of the local update.
  - $x_i$ enters $\hat x_u$ for every $u\in N(i)\cap U$, with weight $1/m_u$ under rw.
  - In the leaf model, the influence radius of $x_i$ on 2-layer GCN outputs grows from 2 to 3 hops.
  - With $U$–$U$ edges, $(I-P_{UU})^{-1}$ is dense on each $U$-component.
  - Node-level DP-GNN accounting that bounds influence by degree must be redone [I: e.g. Daigavane et al. 2021, not read].

**Cross-client edge knowledge.** FedProp assumes client $k$ knows each edge $(v,u)$ with $u\notin V_k$, and can link edges sharing the same remote $u$, which is needed for $m_u>1$.

- FedGCN makes the same assumption: "the client also naturally knows $\{A_{ij}\}_{\forall j\in N_i}$" [V]. It additionally sends neighbour-feature aggregates, using homomorphic encryption to secure the aggregation. For a node with a single cross-client neighbour, it suggests dropping that neighbour or adding DP [V].
- FedStruct (ICLR 2025 "Decoupled Subgraph FL", arXiv 2402.19163) [V via HTML]:
  - It considers "the prevalent scenario where cross-subgraph interconnections are known", with each client holding its in- and out-blocks.
  - It shares structural features ("Share $\mathcal S_i$ with all the clients").
  - It argues privacy only informally (pruning; optional HE).
  - Its text is internally inconsistent about who knows global connections.
- FedSage+ assumes cross-client links are *missing* and generates neighbours [I].

**Framing.**

- FedProp's disclosure is a subset of FedGCN's and FedStruct's: knowledge of incident cross edges, already held by both endpoint clients, plus FedAvg parameters.
- The anonymous-stub ablation (T1 remark) quantifies the utility value of remote-identity linkage. That is a privacy–utility knob the paper can expose.

**Do not claim** "no leakage". Claim "no leakage beyond FedAvg on the client-visible graph", and add the node-level DP caveat.

### 2.7 T6 (stretch): Separation for a linear GCN

Take SGC-type $f=\hat A^2XW$ with squared loss on training nodes. The FedAvg stationary point with $\hat X^\phi$ is a least-squares solution with design perturbation $\hat A^2_{\mathcal T,U}E^\phi_U$.

- Use two-sided least-squares perturbation bounds: the first-order term plus a remainder, with singular-value bounds on the design.
- Combine them with T2's *lower* bound $\|E\|^2\ge\Delta_Q/\lambda_{\max}(Q_{UU})$.
- The result is an *excess-risk* comparison with matching upper and lower bounds. This is a genuine separation between zero-fill and FedProp, rather than upper bounds only.

Feasibility is medium. I have not derived this beyond the outline [I].

---

## 3. Beyond node classification (theory portability)

- **T2 and T3 are task-agnostic.** They bound the encoder's input and output perturbation.
- **Link prediction is the natural next task.** Cross-client edges $(v,u)$ are exactly the links whose $u$-side embedding FedProp imputes.
  - A CSBM analogue of T1 would compare inner-product scores $\langle h_v,h_u\rangle$ under true, zero and imputed $h_u$.
  - Zero-fill gives $\langle h_v,0\rangle$-type collapse for cross-client pairs. FedProp keeps the $\Gamma^2$ signal.
  - [I] Not derived.
- **Graph-level tasks** do not naturally have a cross-client boundary unless graphs are split across clients. Lower priority.

---

## 4. Pitfalls

1. **Do not claim the convergence or fixed point as new.**
   - Rossi et al., Proposition 3.2 [V] covers $\tilde A=D^{-1/2}AD^{-1/2}$.
   - Their displayed steady state contains an index typo ($-\Delta^{-1}_{kk}$ where $\Delta^{-1}_{uu}$ is meant) [V]. Do not copy it.
2. **Normalisation mismatch.** The code uses symmetric $\hat A$ with client-subgraph degrees [V code]. By Lemma 2.3, this shrinks imputations by about $\sqrt{m_u/d_i}$ and breaks affine equivariance, which is the property that kills zero-fill's mean shift. Either:
   - switch imputation to $P_{\text{rw}}$, or to symmetric normalisation with true global degrees (one scalar per remote node; communication is trivial but not free); or
   - state theorems for the conjugated signal.
3. **Upper-bound comparisons are not separations.** T4 alone cannot say "FedProp is better". Pair it with T1 and/or T6.
4. **"FedProp beats full features" is expected and explainable** (Corollary 1.4b, self-reinforcement). Reviewers will ask. Compare against oracles with equal receptive field (true 2-hop SGC, or full-graph GCN) and against self-loop reweighting.
5. **Heterophily.** The theory predicts that FedProp hurts for $-2/(K-1)<\Gamma<0$. Include heterophilous datasets and *report the predicted failure*. Matching theory to a negative result increases credibility.
6. **Label-skew partitions** bias imputations toward the client majority class. Test with Dirichlet α sweeps.
7. **Imputation MSE is not utility.** Zero-fill's error can be pure rescaling, which is harmless when features are centred and a random partition is used. Utility hinges on $S$, $N$ and $M$ (T1), not on $\|E\|$ alone.
8. **Feature centring matters.** The zero-fill mean-shift term scales with $\langle\hat\delta,c\rangle$. Bag-of-words features are non-negative, so $c\neq0$. Report results with and without centring, since standardised features would shrink the zero-fill penalty.
9. **ReLU vs smoothness** in T3 and T4 (see §2.3).
10. **FedGCN's floor is heuristic and $\eta$-scaled** [V form]. Do not adopt it as a rigorous baseline bound. LLCG's $\kappa^2$ is the right comparator.
11. **The degeneracy results** (Nadler et al.; El Alaoui et al.; Calder) are out of scope in the leaf regime. Say so, and flag multi-hop remote chains as the regime where they could bite.
12. **The heat kernel** is non-local: dense $P$ on the client graph. Its fixed point minimises $\operatorname{tr}X^\top(I-e^{-\tau L})X$. T2 still holds; the localisation corollary does not.
13. **Privacy wording.** Use "no channel beyond FedAvg on the client-visible graph", plus the node-level DP caveat and the explicit cross-edge-knowledge assumption.

---

## 5. Experiments the theory calls for (hooks for `experiment_plan_v2.md`)

1. **CSBM sweeps.**
   - Parameters: $\Gamma\in[-1,1]$, $K\in\{2,4,8,16\}$, degree in $\{20,80,320\}$.
   - Partitions: random vs Dirichlet label-skew vs METIS.
   - Features: $c=0$ vs $c\neq0$.
   - Measure: boundary-node $S$, $N$, $M$, SNR, and the accuracy of a 1-layer linear model and a 2-layer GCN.
   - Overlay the curves from Proposition 1.2 and Corollary 1.4. This plot is the headline figure.
2. **Ablations.**
   - Normalisation: sym with local degree (current) vs sym with global degree vs rw.
   - Self-loop weight $\lambda_{\text{self}}\in\{1,K\}$ with zero-fill.
   - Anonymous stubs ($m_u\equiv1$).
   - Feature centring.
3. **Real-data diagnostics.**
   - Per client $k$: $\lambda_{\min}(Q_{UU}^{(k)})$, $\Delta_{Q,k}$, $\|X_{U_k}\|$, and the empirical homophily $\Gamma$ of the boundary edges.
   - Regress FedProp's gain over zero-fill on $\log\big(\|X_{U_k}\|^2\lambda_{\min}/\Delta_{Q,k}\big)$ and on $(1+r\Gamma/(1-r))^2$.
4. **Floor measurement.** Estimate $\kappa_\phi=\|\nabla F^\star-\nabla F^\phi\|$ along training, using oracle $X_U$ available in simulation, and compare with the T4 bound.
5. **Heterophilous datasets.** Chameleon, Squirrel, Roman-empire and similar, to test the predicted failure.

---

## 6. References (with verification status)

- Rossi, Kenlay, Gorinova, Chamberlain, Dong, Bronstein. *On the unreasonable effectiveness of feature propagation in learning on graphs with missing node features.* LoG 2022, arXiv 2111.12128. Propositions 3.1 and 3.2 and Algorithm 1 [V].
- Zhu, Ghahramani, Lafferty. *Semi-supervised learning using Gaussian fields and harmonic functions.* ICML 2003. Harmonic, random-walk and maximum-principle discussion [V wording; closed form I].
- Anis, Gadde, Ortega. *Efficient sampling set selection for bandlimited graph signals using graph spectral proxies.* IEEE TSP 64(14), 2016, arXiv 1510.00297. Theorem 1, eq. (25) $\Omega_k(S)$, Proposition 2, Theorem 2 [V].
- Pesenson. *Sampling in Paley–Wiener spaces on combinatorial graphs.* Trans. AMS 360(10), 2008. Uniqueness sets via Poincaré-type inequalities [V abstract; Λ-removable definition I].
- Chen, Varma, Sandryhaila, Kovačević. *Discrete signal processing on graphs: sampling theory.* IEEE TSP 2015 [I, not read].
- Nadler, Srebro, Zhou. *Statistical analysis of semi-supervised learning: the limit of infinite unlabelled data.* NeurIPS 2009 [V abstract].
- El Alaoui, Cheng, Ramdas, Wainwright, Jordan. *Asymptotic behavior of ℓp-based Laplacian regularization in semi-supervised learning.* COLT 2016, arXiv 1603.00564 [V abstract]. Slepčev and Thorpe, arXiv 1707.06213 [V snippet].
- Calder, Cook, Thorpe, Slepčev. *Poisson learning.* ICML 2020, arXiv 2006.11184 [V abstract]. Calder and Slepčev. *Properly-weighted graph Laplacian.* arXiv 1810.04351 [V snippet].
- Baranwal, Fountoulakis, Jagannath. *Graph convolution for semi-supervised classification: improved linear separability and out-of-distribution generalization.* ICML 2021, arXiv 2102.06966. CSBM definition, Assumptions 1–2, Theorems 1–2, proof sketch [V].
- Baranwal, Fountoulakis, Jagannath. *Effects of graph convolutions in multi-layer networks.* ICLR 2023, arXiv 2204.09297 [V abstract-level].
- Wu, Chen, Wang, Jadbabaie. *A non-asymptotic analysis of oversmoothing in GNNs.* ICLR 2023, arXiv 2212.10701 [V abstract-level].
- Yao et al. *FedGCN: Convergence-communication tradeoffs in federated training of GCNs.* NeurIPS 2023, arXiv 2201.12433. Assumptions 5.3–5.5, Theorem 5.6, Appendix G eqs. 21–41, privacy text [V].
- Ramezani et al. *Learn locally, correct globally (LLCG).* ICLR 2022, arXiv 2111.08202. κ definitions, Assumptions 1–2, Theorem 1 [V].
- Yu, Yang, Zhu. *Parallel restarted SGD.* AAAI 2019, arXiv 1807.06629. Assumption 1, Theorem 1 [V].
- Wan et al. *PipeGCN.* ICLR 2022, arXiv 2203.10428. Theorem 3.1 and A.12, Assumptions A.1–A.3 [V]. BNS-GCN (arXiv 2203.10983) and SANCUS (VLDB 2022) [I, not read].
- Ajalloeian, Stich. *On the convergence of SGD with biased gradients.* arXiv 2008.00051 [V abstract-level].
- Gama, Bruna, Ribeiro. *Stability properties of GNNs.* IEEE TSP 2020, arXiv 1905.04497. Kenlay, Thanou, Dong. *Interpretable stability bounds for spectral graph filters.* ICML 2021, arXiv 2102.09587. Both concern **topology** perturbation, not feature perturbation; T3 needs only elementary Lipschitz algebra [V abstract-level].
- FedStruct / *Decoupled subgraph federated learning.* ICLR 2025, arXiv 2402.19163 [V threat-model text via HTML].
- FedLap. *Subgraph federated learning via spectral methods.* arXiv 2510.25657. Laplacian smoothing with a formal privacy analysis claimed [V abstract only]. **Check before submission**: it is the closest recent "Laplacian + SFL" competitor.
- *Rethinking GNNs and missing features.* arXiv 2601.04855 (information-theoretic missing-feature analysis) [V search snippet only].

## 7. Search log (for novelty claims)

- "contextual stochastic block model … missing node features … imputation" (standard): no CSBM missing-feature theorem found.
- "contextual stochastic block model analysis GCN missing neighbors cross-client edges federated subgraph learning theory separability" (extended): nothing beyond FedGCN's SBM table, and FedLap (abstract does not mention SBM).
- Conclusion: T1's novelty claim is supported as of 2026-12-18, but re-run the search before submission. 2026 preprints on missing features (2601.04855, 2601.18938) were seen only at snippet level.
