# Controlled criticality hypotheses for tanh recurrent networks

**Status:** implementation protocol and falsifiable hypotheses. No empirical conclusion is asserted here.

## Model and three different thresholds

\[
x_{t+1}=\tanh(gWx_t).
\]

At the origin:

\[
J(0)=gW,\qquad \rho(J(0))=g\rho(W).
\]

Therefore the local asymptotic stability boundary of the origin is:

\[
g_c^{\mathrm{origin}}=\frac{1}{\rho(W)}.
\]

This identity is exact for the linearization. It is not automatically the nonlinear edge-of-chaos threshold. The latter must be estimated from tangent dynamics along the relevant trajectory.

For a trajectory \(x_t\):

\[
J_t=\operatorname{diag}(1-x_{t+1}^2)gW,
\qquad
\lambda_{\max}\approx
\frac{1}{T-T_b}\sum_{t=T_b}^{T-1}\log\|J_tv_t\|_2,
\]

with renormalization of \(v_t\) after each step.

Linear transient amplification is a third object:

\[
G_{\max}(T;gW)=\max_{0\leq k\leq T}\|(gW)^k\|_2.
\]

These three quantities must never be reported under the same label "critical gain".

## Hypotheses

| ID | Hypothesis | Design | Evidence needed |
|---|---|---|---|
| H1 | Origin stability changes at \(g\rho(W)=1\). | Exact eigenvalue calculation and local Jacobian check. | Mathematical identity plus numerical unit tests. |
| H2 | A triangular shear changes non-normality but not the local-origin threshold when eigenvalues are fixed. | Paired diagonal and upper-triangular matrices with identical diagonal spectrum. | Equal eigenvalues/rho; changed Henrici index. |
| H3 | Non-normality changes finite-horizon transient amplification and resolvent geometry. | Same paired matrices; compare \(G_{\max}\) and contour resolvent. | Repeated effect over seeds, shear strengths and dimensions. |
| H4 | Non-normality may or may not shift the nonlinear tangent-Lyapunov zero crossing after controlling \(\rho\). | Scan gain, repeat trajectories, interpolate only observed sign crossings. | Confidence interval on paired \(\Delta g\); no crossing is reported as unresolved. |
| H5 | Henrici/resolvent features add predictive value for transient gain beyond \(\rho\) and effective rank. | Grouped held-out prediction by matrix identity and generator family. | Out-of-sample error reduction and matrix-cluster bootstrap. |
| H6 | Finite-size effects change uncertainty or effect size. | Repeat across dimensions. | Dimension-stratified estimates and uncertainty. |
| H7 | Effects transfer across matrix families. | Normal/triangular matched spectra plus Gaussian radius-matched controls. | Leave-one-family-out validation. |
| H8 | Lyapunov crossing is robust to initial conditions. | Independent trajectory seeds and repeated runs. | Between-seed variation and crossing stability. |

## Why the paired matrix design matters

For each N, construct a diagonal normal matrix D with prescribed eigenvalues. Construct an upper-triangular matrix T=D+S, where S is a strict superdiagonal shear. Both matrices have exactly the same eigenvalues and spectral radius. The shear can change non-normality, singular values, transient growth and resolvent behavior without changing the local-origin threshold.

Gaussian controls are normalized to the target spectral radius. They do not have the same complete eigenvalue distribution as the paired normal/triangular matrices. Interpret them as radius-matched family controls, not exact isospectral controls.

## Metrics

- rho(W): exact spectral radius from full eigenvalues.
- H(W)=||W*W-WW*||F/||W||F^2: Henrici departure; zero for normal matrices.
- r_eff=(sum_i s_i^2)^2/sum_i s_i^4: participation ratio.
- Gmax(T;gW): exact finite-horizon operator 2-norm maximum, including k=0.
- Resolvent: mean log ||(zI-W)^-1||2 on a circular contour at radius (1+delta)rho(W). This is a finite grid diagnostic, not a Kreiss constant.
- lambda_max: finite-time Benettin tangent exponent along the nonlinear trajectory.

## Run

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python scripts/criticality_hypotheses.py --out results/criticality --n 32 64 128 --seeds 0 1 2 3 --rho-targets 0.7 0.9 1.1 --shears 0.1 0.3 0.6 --gains 0.6 0.8 1.0 1.2 1.4

Outputs:

- criticality_observations.csv: matrix/gain/repeat observations.
- criticality_matrix_summary.csv: per-matrix descriptors and estimated Lyapunov crossing.
- criticality_paired_comparisons.csv: normal/triangular matched-spectrum differences.
- criticality_hypotheses.json: hypotheses, parameters and interpretation limits.

## Interpretation rules

1. g_c_origin=1/rho(W) is a local-stability identity, not evidence that the nonlinear Lyapunov transition equals this value.
2. Do not replace a missing Lyapunov zero crossing with 1/rho(W).
3. Do not infer causality from correlation or an unpaired family comparison.
4. Resample matrix IDs, not individual gain rows, in uncertainty estimates.
5. Fit thresholds and preprocessing on training matrices only.
6. A non-significant result is not proof of no effect. Report confidence intervals and an equivalence margin.
7. Do not report the claimed 5-10% transient growth, factor-five resolvent separation, p>0.4, or Delta-g around 1e-3 unless raw data and exact analysis are reproduced.

## Current conclusion

The repository can test whether non-normality changes transient and resolvent observables at fixed spectrum, and whether it predicts a nonlinear Lyapunov crossing after controls. The code does not assume the answer. It keeps local stability, nonlinear Lyapunov behavior and transient growth as separate endpoints.
