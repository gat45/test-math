# Consolidated spectral framework — equations, definitions and falsification plan

**Status:** hypothesis specification and synthetic test protocol. This document does not claim that the proposed law is empirically validated.

## 1. Central hypothesis

For a declared matrix family and target metric:

\[
m(W) \approx g_m(\rho(W),r_{\mathrm{eff}}(W)).
\]

This reduced hypothesis states that the target contains no useful predictive information beyond spectral radius and effective rank. It is falsifiable: test whether independent descriptors improve held-out prediction.

The extended hypothesis is:

\[
m(W) \approx \widetilde g_m(\rho(W),H(W),r_{\mathrm{eff}}(W)).
\]

Neither relation is a theorem or a universal law.

## 2. State vector and descriptors

\[
\boxed{\mathbf S(W)=[\rho(W),H(W),\log r_{\mathrm{eff}}(W)]}.
\]

### 2.1 Spectral radius

\[
\rho(W)=\max_{\lambda\in\sigma(W)}|\lambda|.
\]

For the discrete map \(x_{t+1}=\tanh(gWx_t)\), the Jacobian at the origin is \(J_0=gW\). The local linear stability boundary is:

\[
g_c=\frac{1}{\rho(W)},\qquad \rho(W)>0.
\]

This is a local statement. It does not identify a global transition or a chaotic threshold.

### 2.2 Henrici departure from normality

For a real matrix:

\[
H(W)=\frac{\|W^\top W-WW^\top\|_F}{\|W\|_F^2},\qquad W\ne0.
\]

For complex matrices, use conjugate transpose. The implementation assigns H=0 to the zero matrix by convention. H is scale invariant. It is a departure-from-normality descriptor. It is not a direct transient-gain value and does not prove causality.

### 2.3 Effective rank

The default is the participation ratio of squared singular values:

\[
q_i=s_i(W)^2,\qquad
r_{\mathrm{eff}}^{(PR)}(W)=
\frac{(\sum_i q_i)^2}{\sum_i q_i^2}.
\]

An alternative entropy rank is:

\[
p_i=\frac{s_i}{\sum_j s_j},\qquad
r_{\mathrm{eff}}^{(H)}(W)=
\exp\left(-\sum_{i:p_i>0}p_i\log p_i\right).
\]

These definitions are not interchangeable. The script uses participation rank as r_eff and exports entropy rank separately as r_entropy.

## 3. Compact metric model

The proposed extended power law is:

\[
\boxed{\mathcal M(W)=A\,\rho(W)^{\gamma_1}
H(W)^{\gamma_2}r_{\mathrm{eff}}(W)^{-\gamma_3}}.
\]

Its log-linear form is:

\[
\boxed{\log\mathcal M=\log A+\gamma_1\log\rho+
\gamma_2\log H-\gamma_3\log r_{\mathrm{eff}}}.
\]

The strict log form requires A>0, rho>0, H>0 and r_eff>0. Normal matrices have H=0. To include them, a regularized model may be tested:

\[
\log\mathcal M_\varepsilon=
\log A+\gamma_1\log\rho+
\gamma_2\log(H+\varepsilon)-\gamma_3\log r_{\mathrm{eff}},
\quad \varepsilon>0.
\]

Declare epsilon and its selection rule before evaluation. Do not tune it on the test fold. Also test a model that handles H=0 without a logarithm.

### 3.1 Nested comparisons

Reduced model:

\[
M_0:\quad
\log\mathcal M=\beta_0+\beta_1\log\rho-
\beta_3\log r_{\mathrm{eff}}.
\]

Extended model:

\[
M_1:\quad
\log\mathcal M=\beta_0+\beta_1\log\rho+
\beta_2\log(H+\varepsilon)-\beta_3\log r_{\mathrm{eff}}.
\]

Retain the extended model only if it improves held-out performance with uncertainty estimates and no leakage. Compare the same matrices, targets, splits and preprocessing.

## 4. Collapse and non-collapse

Build the descriptor matrix:

\[
X_{i,:}=[\rho(W_i),H(W_i),\log r_{\mathrm{eff}}(W_i)].
\]

Standardize columns using training-fold means and standard deviations only:

\[
Z_{ij}=\frac{X_{ij}-\mu_j^{(train)}}{s_j^{(train)}}.
\]

Then compute:

\[
Z=U\Sigma V^\top,\qquad
\operatorname{rank}_\tau(Z)=
\#\{k:\sigma_k>\tau\sigma_1\}.
\]

A numerical rank near one indicates that sampled descriptors are nearly collinear under the declared scaling and tolerance. It does not prove predictive collapse of a target metric.

The covariance condition rank(Cov(X)) approximately one is a related diagnostic. It depends on sample composition and finite precision. Rank two or three is not, by itself, proof of predictive non-collapse. Test predictive collapse by comparing out-of-sample residuals for nested models.

## 5. Secondary diagnostics

### 5.1 Transient gain

\[
G_{\max}(K)=\max_{0\le k\le K}\|W^k\|_2.
\]

The identity term implies G_max(K) >= 1. This is a finite-horizon operator diagnostic. Do not replace it with H.

### 5.2 Resolvent and pseudospectral diagnostic

\[
R(z,W)=(zI-W)^{-1},\qquad
\|R(z,W)\|_2=\frac{1}{\sigma_{\min}(zI-W)}.
\]

A finite contour-grid maximum is only a numerical diagnostic:

\[
R_{\mathrm{grid}}(W)=\max_{z\in\Gamma_{\mathrm{grid}}}
\frac{1}{\sigma_{\min}(zI-W)}.
\]

Record the contour, radius, grid density, norm and singularity tolerance. A grid maximum is not an exact Kreiss constant or a complete pseudospectrum.

### 5.3 Tangent Lyapunov exponent for the discrete tanh map

For:

\[
x_{t+1}=\tanh(gWx_t),
\]

the tangent Jacobian is:

\[
J_t=\operatorname{diag}(1-x_{t+1}^2)\,gW.
\]

The one-vector Benettin update is:

\[
\tilde v_{t+1}=J_tv_t,\quad
a_t=\|\tilde v_{t+1}\|_2,\quad
v_{t+1}=\tilde v_{t+1}/a_t.
\]

After burn-in T_b:

\[
\hat\lambda_{\max}=
\frac{1}{T-T_b}\sum_{t=T_b}^{T-1}\log a_t.
\]

This is a finite-time, trajectory-dependent estimate. It is not the continuous-time Sompolinsky-Crisanti-Sommers DMFT model.

## 6. Interpretation of H, BBP, Phi and failure_score

- H: secondary non-normality descriptor. It can correlate with transient behavior but does not replace G_max.
- Pseudospectrum: secondary diagnostic of resolvent sensitivity. It is not automatically a model feature.
- BBP: a transition framework for specified random-matrix ensembles and finite-rank perturbations. Specify the observable, null model, spike and asymptotic regime before testing.
- Phi: a proposed transformed feature. A threshold is a classifier parameter, not automatically a physical critical point.
- failure_score: an operational target. Specify its label definition, direction, time horizon and ground truth.

These are reparameterizations only if the transformation is explicit and information-preserving for the stated task. Thresholding and classification generally discard information.

## 7. Required experiments

| ID | Test | Acceptance condition |
|---|---|---|
| EXP-01 | Reduced (rho, r_eff) model | Report held-out error and residuals by matrix family. |
| EXP-02 | Add H | Retain only if paired held-out gain is stable and uncertainty excludes no gain. |
| EXP-03 | Add resolvent diagnostic | Test incremental predictive value separately from H. |
| EXP-04 | Descriptor rank | Publish standardization, singular values, tolerance and family-wise results. |
| EXP-05 | BBP / Phi comparison | Require explicit observables, nulls, thresholds and train-only fitting. |
| EXP-06 | LOFO / LODO | Hold out entire generator families and dimensions. |
| EXP-07 | Matrix controls | Include normal, Jordan, Gaussian, sparse and low-rank-plus-noise matrices. |
| EXP-08 | Dynamic controls | Vary initial conditions, burn-in, trajectory length and gain near transitions. |

All rows from the same matrix must remain in the same data partition. Bootstrap by matrix_id. Do not treat repeated gains, alpha settings or trajectories from one matrix as independent matrices.

## 8. Evidence limits and historical claims

The following values remain unverified until original observations, code, seeds, split manifest and target definitions are available:

- R² approximately 0.997
- classification accuracy approximately 99.2%
- A=2.099, gamma=0.650, beta=0.800
- Phi_c approximately 0.773

The synthetic script scripts/spectral_framework.py measures descriptors and creates a controlled matrix-family sweep. It does not fit or validate these historical values. Tests check mathematical identities and edge cases, not scientific universality.

## 9. Reproduction

~~~bash
python -m pip install -r requirements.txt
python -m py_compile scripts/spectral_framework.py
python -m unittest discover -s tests -v
python scripts/spectral_framework.py --out results/spectral_framework --n 16 32 --seeds 0 1 2
~~~

Expected outputs: spectral_metrics.csv and spectral_summary.json.

## 10. References

- Henrici, measure of non-normality: https://doi.org/10.1007/BF01386266
- Trefethen & Embree, Spectra and Pseudospectra: https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- Sompolinsky, Crisanti & Sommers (1988): https://doi.org/10.1103/PhysRevLett.61.259
- Baik, Ben Arous & Péché (2005): https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011): https://arxiv.org/abs/0910.2120

**Final status:** equations formalized; synthetic descriptor tests added; predictive collapse, universality, BBP/Phi equivalence and historical scores remain hypotheses or unverified claims.
