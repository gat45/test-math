# Psi(W) predictive-model integration and falsification protocol

**Status:** implementation integrated; predictive validity remains unestablished.  
**Date:** 2026-11-29.

## 1. User-specified model and definitions

For the discrete RNN \(x_{t+1}=\tanh(gWx_t)\), the current project definitions are:

\[
Z=\alpha_w\rho(W)H(W),\qquad
r_{\mathrm{eff}}=r_{\mathrm{PR}}(W)=
\frac{(\sum_i\sigma_i^2)^2}{\sum_i\sigma_i^4}
\]

\[
\Psi(W)=A Z^\gamma\exp(-\beta/r_{\mathrm{eff}}).
\]

The earlier report calls the observed form \(BBP_{\mathrm{obs}}=\Psi(W)+\eta\).

Historical parameter claims are preserved as locked comparators, not accepted as validated:

\[
A=2.099,\quad\gamma=0.650,\quad\beta=0.800.
\]

The proposed classification boundary is separate:

\[
\Phi=\log Z-\lambda\log r_{\mathrm{eff}},\quad
\lambda=-0.07\text{ (candidate)},\quad\Phi_c=0.773\text{ (claimed)}.
\]

Do not set \(\lambda=\gamma\). The \(\Phi\) classifier and \(\Psi\) regressor answer different questions.

### Notation variants — do not mix them

An older exploratory proposal used \(Z_{\mathrm{SVD}}=\sigma_1/(\operatorname{median}(\sigma_i)+\varepsilon)\). This is a separate singular-value contrast, not the current RNN definition \(Z=\alpha_w\rho H\). An ESN normalization \(Z_{\mathrm{norm}}=\rho(W)/\operatorname{median}|\lambda_i(W)|\) is also separate. Do not reuse the historical \(A,\gamma,\beta\) across these definitions without refitting.

A prior 512×512 INT4/INT8 quantization prototype with \(A=\gamma=\beta=1\) is a separate quantization experiment. It does not validate the current RNN predictor.


## 2. What the code does

The script scripts/psi_model.py reads dataset.csv produced by scripts/rnn_extended_audit.py. It:

1. collapses repeated gain/repeat rows to one target observation per matrix_id and alpha_w;
2. keeps all alpha/gain/repeat observations for a matrix in the same validation fold;
3. fits \(A,\gamma,\beta\) on training data only, with \(A>0,\gamma\ge0,\beta\ge0\);
4. evaluates the fitted model and the historical locked coefficients;
5. runs leave-one-generator-family-out (LOFO) and leave-one-dimension-out (LODO);
6. reports fit parameters and held-out RMSE, MAE, \(R^2\), and log-RMSE;
7. excludes \(Z=0\) from log fitting without adding a pseudocount.

The fitting objective is ordinary least squares in log target:

\[
\log y=\log A+\gamma\log Z-\beta/r_{\mathrm{eff}}.
\]

It is not the same as least squares on the original scale.

## 3. Critical target distinction

The generated ensemble does not define the actual \(BBP_{\mathrm{obs}}\) statistic, its noise null, or a spiked-matrix/outlier construction. The script therefore supports two **proxy targets**:

- resolvent_peak_grid (default): finite-grid maximum resolvent diagnostic;
- Gmax: finite-horizon operator transient gain.

Neither is a BBP outlier statistic. A good score on either proxy does not validate the BBP interpretation or the historical \(R^2\).

Run:

    python scripts/rnn_extended_audit.py --out results/extended_audit
    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target resolvent_peak_grid --out results/psi_resolvent
    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target Gmax --out results/psi_transient

The result is psi_validation.json.

## 4. Falsification criteria

Do not accept predictive validity from training fit alone. Require:
- held-out LOFO and LODO scores that improve on the rho-plus-rank baseline and the Z-only baseline;
- stable fitted parameters across folds and seeds;
- uncertainty intervals from a matrix-cluster bootstrap;
- residual checks by family, dimension, H, r_eff, and Z;
- a separate independent dataset;
- an operational definition of BBP_obs, its null distribution, spike rank/strength, and outlier statistic.

A good LOFO score with poor LODO means transfer only across the tested families. A good LODO score with poor LOFO means no generator-family invariance.

## 5. Boundary cases and assumptions

- For normal matrices H=0, hence Z=0. For gamma>0, the formula returns Psi=0. These cases are outside the positive-domain log fit.
- Z depends on alpha_w and the normalization of W. Record both.
- Participation ratio and entropy rank are different. This model uses participation ratio only.
- eta is not fitted in the current implementation. The implemented model is the no-offset Psi law. BBP_obs with additive eta remains a separate extension.
- The formula is an empirical candidate. It is not a standard BBP law and does not establish a BBP phase transition.

## 6. Preserved conclusions

1. g_local=1/rho(W) is the local zero-state stability boundary, not automatically the nonlinear Lyapunov or DMFT chaos threshold.
2. H, r_eff, Phi and Psi are hypotheses until validated on held-out matrices.
3. Phi_c=0.773, lambda=-0.07, A=2.099, gamma=0.650, beta=0.800, R²≈0.997, 99.2%, and walk-forward standard deviation 0.0012 remain user-reported claims awaiting raw data and independent reproduction.
4. Predictive association does not establish causality.
