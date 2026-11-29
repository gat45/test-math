# Correction audit — numerical contracts and model selection

Date: 2026-11-29

## Applied changes

### H(0) and complex matrices
- Henrici departure is defined as 0 for the zero matrix.
- The inspected implementations use the conjugate adjoint `W.conj().T`.
- Complex arrays remain complex through the commutator and SVD paths.
- ESN radius normalization no longer casts to float; the ESN Henrici metric uses the conjugate adjoint; driven states and ridge least squares preserve complex dtype.
- Tests cover zero and genuinely complex matrices.

### Resolvent convention
The common diagnostic is:

`max_theta ||(z I - W)^-1||_2`, with `|z| = (1 + delta) rho(W)`, `delta=0.05`.

This is a finite circular-grid maximum, not an exact pseudospectral boundary or a contour integral. If `rho(W)=0`, the radius is zero and the contour passes through the spectrum at z=0. The resolvent is singular; all three inspected implementations now return `+inf` consistently. The optional explicit-radius override in `spectral_framework.resolvent_peak` remains available for a separately declared contour.

### Matrix identity and repeated alpha rows
- `matrix_id` identifies W and excludes `alpha_w`, gain and repeated observations.
- Lyapunov values are computed once per matrix/gain and reused for alpha variants.
- Model fitting now weights rows inversely by the number of rows for each matrix, so each matrix has equal total weight.

### Nested model selection
- Outer evaluation remains leave-one-family-out.
- Ridge is selected by an inner leave-one-family-out loop using only outer-training families.
- Standardization is fitted inside each inner or outer training split.
- Added an explicit rho-only baseline.
- Regression metrics use equal total test weight per matrix.
- Phi threshold evaluation excludes indeterminate Lyapunov labels and reports balanced accuracy, PR-AUC and prevalence.

### Ordered Jacobian products (R01 disposition)
- The one-step singular-vector alignment R01 is no longer treated as a chaos predictor.
- Added `scripts/ordered_jacobian_diagnostics.py` to compute stable `h_L=log(||J[t+L-1]...J[t]||_2)/L`.
- The diagnostic compares the true temporal order with random permutations of the exact same Jacobians in each window.
- This is a diagnostic of order sensitivity, not a causal proof or a claim of novelty.

### Marginal Lyapunov labels
- Model-selection rows use a configurable numerical indifference band `[-cutoff,+cutoff]`; rows inside it receive label -1 / `INDETERMINATE`.
- Criticality repeats report a standard error and use `3*SE` when at least two repeats exist. With one repeat, the label is indeterminate.
- The fixed numerical band is not described as a confidence interval. A time-block uncertainty estimate is still recommended for single-trajectory campaigns.

## Remaining limits

1. The nested loop is family-grouped. It is not a substitute for an additional independent external dataset.
2. Phi threshold selection is still a separate train-only LOFO operation; its threshold-selection uncertainty should be nested if it is used as a tuned model rather than a locked historical comparator.
3. The RNN one-vector Benettin routine estimates only the top exponent. It is not the full QR spectrum implemented by the ESN benchmark.
4. The reported R01 values remain user-supplied evidence until raw trajectories, configurations, seeds and environment manifests are committed.
5. The CI workflow must pass on the final commit before software acceptance. CI smoke tests do not establish scientific validity.

## Verification status

Code and tests were updated in separate commits on `main`. Do not mark the corrections scientifically validated until the workflow run, full test output and a reproducible campaign artifact are inspected.


## Added research tool

`scripts/ordered_jacobian_diagnostics.py` accepts an NPZ file with a `jacobians` array of shape (T,N,N). Example:

```bash
python scripts/ordered_jacobian_diagnostics.py --input jacobians.npz --window-length 2 4 8 16 --permutations 500
```

It exports per-window ordered growth, permutation mean/std, ordered-minus-null difference and percentile rank. The products are rescaled after each multiplication to avoid overflow while retaining the exact logarithmic norm.


## Mathematical interpretation safeguards

### Saturation is directional, not a scalar gain correction

For the autonomous tanh map, the tangent matrix is
`J_t = D_t gW`, with `D_t=diag(1-x[t+1]^2)`.
The average of `1-x_i^2` is a useful saturation diagnostic. However,
`g rho(W) mean(1-x^2)` is only a scalar heuristic. In general it is not the
spectral radius, operator norm or Lyapunov exponent of `D_t gW`, because
`D_t` and `W` do not commute and the product is time ordered.
Report the distribution of diagonal entries of `D_t`, singular values of
`J_t`, and the ordered products separately.

### BBP model separation

Do not apply the Wigner rank-one formula `theta + 1/theta` to a non-Hermitian
Ginibre matrix. Keep separate experiment definitions for:
- GOE/Wigner plus a Hermitian rank-one spike, with its Wigner BBP edge;
- Ginibre plus a rank-one perturbation, with the appropriate circular-law
  outlier theory and a radial outlier statistic.

The project still does not claim that `Psi` predicts either outlier gap.


## Shared numerical contract (P0.2 follow-up)

The repository now has `scripts/spectral_contract.py` as the implementation source for:
- square/finite matrix validation and spectral radius;
- Henrici departure with the explicit convention `H(0)=0` and conjugate adjoint;
- participation and entropy effective ranks;
- circular resolvent diagnostics on `(1+delta)*rho(W)`, using the spectral 2-norm;
- separately named `peak` and `mean_log` resolvent reductions;
- transient gain including `k=0`;
- real-valued tanh-RNN Benettin top exponent with block-based standard error and an indeterminate band;
- prevalence and balanced-accuracy reporting.

Compatibility wrappers in `spectral_framework.py`, `rnn_hypothesis_tests.py`, and `criticality_hypotheses.py` delegate to this module. The RNN Benettin wrappers preserve their historical scalar return type. Complex matrices are supported by the spectral measurements, but the tanh-RNN Benettin estimator rejects complex input explicitly rather than silently discarding its imaginary part.

The zero-radius default resolvent contour is singular and returns `+inf`. Unsupported reduction names, invalid matrix shapes, non-finite matrices, invalid horizons, and insufficient post-burn block counts raise explicit errors.

Unit tests: `tests/test_spectral_contract.py`. CI compiles the contract and executes the complete test suite.
