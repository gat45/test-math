# CI smoke test — 2026-11-29

## Result

**PASS** — GitHub Actions run 46240481785.

- Workflow: `Synthetic RNN validation`
- Commit tested: `c551dca92102731cbf43cfe3926255c884a8c3d7`
- Python: 3.11.18
- NumPy: 2.4.6
- Compile: both Python scripts passed `py_compile`.
- Matrix diagnostics: completed; 24 rows written.
- M1–M4 smoke comparison: completed; 96 observations generated.
- Artifacts: `rnn-synthetic-smoke-results`, 8,662 bytes.

Run URL: https://github.com/gat45/test-math/actions/runs/46240481785

Artifact URL: https://github.com/gat45/test-math/actions/runs/46240481785/artifacts/15301633571

## Scope

This is a software smoke test. It verifies that the scripts compile, execute, and write outputs for a small synthetic configuration.

It does **not** validate:
- the reported R²≈0.997;
- the reported 99.2% classification accuracy;
- the coefficients A=2.099, gamma=0.650, beta=0.800;
- the threshold Phi_c=0.773;
- transfer to real data, biological systems, or industrial systems.

Do not interpret the 96 synthetic observations as evidence for or against the empirical law. The next step is a larger controlled run and then a reproduction with the original matrices, data, and split manifest.