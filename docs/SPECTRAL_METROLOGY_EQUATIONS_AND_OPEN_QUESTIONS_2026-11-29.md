# Spectral metrology — equations, conclusions and open questions

**Date:** 2026-11-29  
**Status:** consolidated mathematical specification; hypotheses are not empirical findings.  
**Scope:** RMT, non-normal operators, pseudospectra, transient dynamics and metric selection.

This document supplements [SPECTRAL_FRAMEWORK_CONSOLIDATED.md](SPECTRAL_FRAMEWORK_CONSOLIDATED.md). It records the additional equations, the corrections identified during review, and the questions that must be answered before claiming predictive or universal behavior.

## 1. Fundamental spectral quantities

### 1.1 Spectral radius

\[
\rho(W)=\max_i|\lambda_i(W)|=\max_{\lambda\in\sigma(W)}|\lambda|.
\]

For the discrete linear system \(x_{t+1}=Wx_t\), asymptotic stability is equivalent to \(\rho(W)<1\).

For an isotropic Ginibre ensemble with independent entries \(W_{ij}\sim\mathcal N(0,1/n)\), the spectral radius converges to 1 in the large-dimension limit under the usual circular-law assumptions. This is an asymptotic ensemble statement, not an exact finite-\(n\) identity.

### 1.2 Operator normalization

\[
\widetilde W=\frac{W}{\|W\|_2+\varepsilon},\qquad \varepsilon>0.
\]

This normalization bounds \(\|\widetilde W\|_2\), but changes the scale of the eigenvalues and therefore changes \(\rho(W)\). It must not be silently applied when comparing absolute stability thresholds. Record the original norm and epsilon.

### 1.3 Henrici departure from normality

For real \(W\ne0\):

\[
H(W)=\frac{\|W^\top W-WW^\top\|_F}{\|W\|_F^2}.
\]

For complex matrices, replace transpose by conjugate transpose. Set \(H(0)=0\) by explicit convention.

- \(H(W)=0\) iff \(W\) is normal.
- \(H(W)>0\) indicates departure from normality.
- \(H(cW)=H(W)\) for \(c\ne0\).
- \(H\) is not a direct measure of transient amplification.

### 1.4 Effective rank: participation ratio

Let \(s_i\) be singular values and \(q_i=s_i^2\):

\[
r_{\mathrm{eff}}^{(PR)}(W)=
\frac{\left(\sum_i s_i^2\right)^2}{\sum_i s_i^4}.
\]

This is the participation ratio of squared singular values. It lies between 1 and the number of nonzero singular values. It is invariant under nonzero scalar multiplication.

An entropy-based rank is a different descriptor:

\[
p_i=\frac{s_i}{\sum_j s_j},\qquad
r_{\mathrm{entropy}}(W)=
\exp\left(-\sum_{i:p_i>0}p_i\log p_i\right).
\]

Do not use the two definitions interchangeably. State which one is used in each model.

## 2. Pseudospectrum and resolvent

### 2.1 Resolvent definition

\[
R(z,W)=(zI-W)^{-1}.
\]

For nonsingular \(zI-W\):

\[
\|R(z,W)\|_2=\frac{1}{\sigma_{\min}(zI-W)}.
\]

### 2.2 Epsilon-pseudospectrum

\[
\Lambda_\varepsilon(W)=
\left\{z\in\mathbb C:
\|(zI-W)^{-1}\|_2\ge\varepsilon^{-1}\right\}.
\]

For the operator 2-norm and complex perturbations, the equivalent perturbation definition is:

\[
\Lambda_\varepsilon(W)=
\left\{z\in\mathbb C:
\exists E,\ \|E\|_2\le\varepsilon,\ z\in\sigma(W+E)\right\}.
\]

The spectrum is included in the pseudospectrum. State the scalar field and norm when reporting results.

### 2.3 Neumann expansion and sign

For \(|z|>\rho(W)\):

\[
(zI-W)^{-1}=
\sum_{k=0}^{\infty}\frac{W^k}{z^{k+1}}.
\]

Therefore:

\[
(W-zI)^{-1}=
-\sum_{k=0}^{\infty}\frac{W^k}{z^{k+1}}.
\]

The sign depends on the order of subtraction. Do not mix the two conventions.

### 2.4 Kreiss constant

For a discrete-time operator:

\[
K(W)=\sup_{|z|>1}(|z|-1)\|(zI-W)^{-1}\|_2.
\]

The Kreiss constant is a resolvent-based quantity related to transient growth through Kreiss-type bounds. It is not equal to \(G_{\max}\), and a finite contour-grid maximum is not an exact Kreiss constant.

## 3. Transient and nonlinear dynamics

### 3.1 Transient gain

\[
G(t)=\max_{\|x_0\|_2=1}\|W^t x_0\|_2=\|W^t\|_2,
\]

\[
G_{\max}=\sup_{t\ge0}G(t).
\]

For a finite horizon \(T\):

\[
G_{\max}(T)=\max_{0\le t\le T}\|W^t\|_2.
\]

Including \(t=0\) gives \(G_{\max}(T)\ge1\). Report the horizon. For stable finite-dimensional matrices, the infinite-horizon supremum is finite, although it can be much larger than one.

### 3.2 Nonlinear fluctuation indicator

For:

\[
x_{t+1}=Wx_t+\phi(x_t),
\]

one possible trajectory statistic is:

\[
\kappa_{nl}=\operatorname{Var}_{t\in\mathcal T}(\|x_t\|_2).
\]

This is an empirical fluctuation indicator, not a stability criterion. Specify the initial condition, burn-in, observation window \(\mathcal T\), norm, nonlinear function and random seed.

For a fixed point \(x^\star\), local stability is governed by:

\[
J(x^\star)=W+D\phi(x^\star),\qquad
\rho(J(x^\star))<1.
\]

The spectral radius of \(W\) alone does not determine local stability of the nonlinear system.

### 3.3 Tangent dynamics for the tanh map

For \(x_{t+1}=\tanh(gWx_t)\):

\[
J_t=\operatorname{diag}(1-x_{t+1}^2)\,gW.
\]

A one-vector Benettin estimate propagates \(\widetilde v_{t+1}=J_tv_t\), records \(a_t=\|\widetilde v_{t+1}\|_2\), and renormalizes \(v_{t+1}=\widetilde v_{t+1}/a_t\). After burn-in \(T_b\):

\[
\widehat\lambda_{\max}=
\frac{1}{T-T_b}\sum_{t=T_b}^{T-1}\log a_t.
\]

This is a finite-time, trajectory-dependent estimate.

## 4. Metric invariance and discrimination

### 4.1 Scale sensitivity / invariance score

The submitted expression was truncated:

\[
I(f)=\frac{1}{1+\mathbb E[|f(W)-f(\alpha W)|]}.
\]

It is not a complete reproducible specification until the distribution of \(W\), value of \(\alpha\), expectation, units and normalization are declared. As written, it is scale-dependent and can change when the units of \(f\) change.

A possible dimensionless alternative is:

\[
I_{\mathrm{rel}}(f;\alpha)=
\frac{1}{
1+\mathbb E\left[
\frac{|f(W)-f(\alpha W)|}{|f(W)|+\varepsilon}
\right]
}.
\]

This is a proposed metric, not a standard invariant. Declare \(\alpha\), \(\varepsilon\), sampling distribution and aggregation before comparing metrics. If \(f(W)=0\), the epsilon convention matters.

Expected scaling checks for \(\alpha\ne0\):

- \(\rho(\alpha W)=|\alpha|\rho(W)\).
- Singular values scale by \(|\alpha|\).
- \(r_{\mathrm{eff}}^{(PR)}(\alpha W)=r_{\mathrm{eff}}^{(PR)}(W)\).
- \(H(\alpha W)=H(W)\).
- \(G(t;\alpha W)=|\alpha|^tG(t;W)\).
- \(R(z,\alpha W)\) obeys a joint scaling relation only when the spectral argument is scaled too.

These identities provide unit tests for an invariance/sensitivity harness.

### 4.2 Between-regime separation

For two matrix populations A and B:

\[
M(f)=
\frac{|\mathbb E[f(W_A)]-\mathbb E[f(W_B)]|}
{\sqrt{\operatorname{Var}(f(W_A))+\operatorname{Var}(f(W_B))}}.
\]

This is a standardized separation score. It is not by itself a significance test, effect-size confidence interval or classifier performance estimate.

Report sample sizes, distributions, confidence intervals, matrix-family grouping and bootstrap unit. Avoid treating multiple trajectories or gains from the same matrix as independent matrices.

### 4.3 Metric selection objective

A candidate selection principle is:

\[
f^\star=\arg\max_f
\frac{\text{held-out regime separation}}
{\text{sensitivity}+\text{bias}+\text{estimation instability}+\text{cost}}.
\]

This is a design objective, not a defined estimator until every term is operationalized, normalized and assigned a weighting rule. Prefer a preregistered multi-objective comparison when weights are not justified.

## 5. Proposed unified models

Reduced hypothesis:

\[
M_0:\quad m(W)\approx g(\rho(W),r_{\mathrm{eff}}(W)).
\]

Extended hypothesis:

\[
M_1:\quad m(W)\approx\widetilde g(\rho(W),H(W),r_{\mathrm{eff}}(W)).
\]

A candidate power law is:

\[
\mathcal M(W)=A\rho(W)^{\gamma_1}
H(W)^{\gamma_2}r_{\mathrm{eff}}(W)^{-\gamma_3}.
\]

Its strict logarithmic form requires \(A>0,\rho>0,H>0,r_{\mathrm{eff}}>0\):

\[
\log\mathcal M=\log A+\gamma_1\log\rho+
\gamma_2\log H-\gamma_3\log r_{\mathrm{eff}}.
\]

Normal matrices have \(H=0\). Options include a preregistered \(H+\varepsilon\) model or a model that handles zero without taking \(\log H\). Do not select epsilon on the test data.

The reduced and extended models are competing hypotheses. Retain H only if paired, grouped, held-out evaluation shows robust incremental value.

## 6. Claims that are not established

1. \(H\) is a direct correction for transient gain — **not established**. Measure \(G(t)\) or \(G_{\max}(T)\).
2. \(G_{\max}\sim\sup_z\|(zI-W)^{-1}\|\) — **not a valid equality as written**. Use precise Kreiss bounds and specify domains/norms.
3. Pseudospectral grid maximum equals the Kreiss constant — **false in general**. Grid, contour and domain are approximations.
4. Descriptor covariance rank near one proves predictive collapse — **not established**. It only indicates near-collinearity under chosen scaling and sample.
5. Descriptor rank at least two proves predictive non-collapse — **not established**. Compare nested models out of sample.
6. Isotropic < block < shear < low-rank is a universal hierarchy — **not established**. Treat it as a family-dependent empirical taxonomy.
7. BBP, Phi and failure_score are automatically equivalent reparameterizations — **not established**. Define mappings and information loss.
8. The Hill-type estimator supplied as \(k/\sum_{i=1}^k\log(s_1/s_i)\) is not the standard Hill estimator. For descending positive observations \(s_1\ge\dots\ge s_{k+1}>0\), a conventional upper-tail form is:

\[
\widehat\alpha_{\mathrm{Hill}}=
\frac{k}{\sum_{i=1}^{k}\log(s_i/s_{k+1})}.
\]

Its use as a singular-value power-law exponent still requires a justified tail model, threshold selection and diagnostics.

## 7. Open investigation questions

### Q01 — Scale law
Does each proposed metric obey its predicted transformation under \(W\mapsto\alpha W\)? Test positive, negative and small \(|\alpha|\), with zero and near-zero cases handled separately.

### Q02 — Predictive sufficiency
Does \((\rho,r_{\mathrm{eff}})\) predict the target across matrix families? Does adding \(H\) improve held-out prediction?

### Q03 — Non-normality versus transient gain
At matched \(\rho\) and \(r_{\mathrm{eff}}\), how much variation in \(G_{\max}(T)\) remains? Does H explain that residual variation?

### Q04 — Resolvent value
Does a properly specified resolvent/Kreiss feature add predictive value beyond \(\rho,H,r_{\mathrm{eff}}\)? Compare contour-grid estimates against direct finite-horizon gains.

### Q05 — Nonlinear dependence
How do \(\kappa_{nl}\) and tangent Lyapunov estimates change with initial condition, burn-in, trajectory length, gain and nonlinearity?

### Q06 — Effective-rank definition
Do conclusions persist when participation rank is replaced by entropy rank or numerical SVD rank? Report disagreements.

### Q07 — Random-matrix universality
Which results persist across Gaussian, heavy-tailed, sparse, low-rank-plus-noise, spiked, normal and Jordan families? State moment and dependence assumptions.

### Q08 — Finite-size effects
How do estimates and uncertainty change with dimension? Separate finite-size behavior from asymptotic claims.

### Q09 — Metric quality
Does the proposed \(I_{\mathrm{rel}}\) remain stable under unit changes and distribution shifts? Does M(f) rank metrics consistently under grouped bootstrap?

### Q10 — Reproducibility
Can every reported number be reproduced from matrix IDs, seeds, generator parameters, code version, split manifest and raw outputs?

## 8. Required verification loop

For every experiment:

1. State the hypothesis and expected scaling before execution.
2. Generate or load matrices with stable matrix_id, family, dimension and seed.
3. Compute independent reference values for a small diagnostic subset.
4. Run implementation tests, including zero, normal, Jordan, rank-one and scaled matrices.
5. Split by matrix identity; use LOFO/LODO where appropriate.
6. Fit preprocessing and thresholds on training data only.
7. Evaluate held-out error, uncertainty, calibration and family-wise residuals.
8. Repeat with independent seeds and grouped bootstrap.
9. Record failures and deviations. Do not delete inconvenient families.
10. Update the claim status: ESTABLISHED, SUPPORTED CONTEXT, HYPOTHESIS, UNVERIFIED or REFUTED.

## 9. Minimum output schema

Every result row should include:

matrix_id, family, n, seed, generator_parameters, alpha_scale, rho, norm2, henrici_H, r_eff_PR, r_eff_entropy, Gmax_horizon, Gmax, resolvent_grid_max, contour_definition, kappa_nl, lyapunov_estimate, metric_name, metric_value, split, code_revision.

Not every field applies to every experiment. Use explicit nulls and record estimator settings. Preserve raw matrices or deterministic generation metadata.

## 10. References for verification

- Henrici, departure from normality: https://doi.org/10.1007/BF01386266
- Trefethen & Embree, *Spectra and Pseudospectra*: https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- Kreiss, matrix stability and resolvent bounds: https://doi.org/10.1007/BF01405386
- Sompolinsky, Crisanti & Sommers (1988): https://doi.org/10.1103/PhysRevLett.61.259
- Baik, Ben Arous & Péché (2005): https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011): https://arxiv.org/abs/0910.2120

**Conclusion:** the spectral radius, Henrici departure, participation rank, pseudospectrum, resolvent and transient gain are distinct mathematical objects. A useful unified model is a falsifiable predictive hypothesis, not a theorem. The immediate priority is to test scale laws, matched-matrix comparisons, incremental predictive value and reproducibility.
