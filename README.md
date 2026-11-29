# test-math — RNN / DMFT / non-normality / BBP audit

This repository contains an evidence-aware research dossier and reproducible **synthetic falsification harness** for proposed recurrent-network relations.

## Start here

- [Full research report](docs/RNN_DMFT_BBP_AUDIT.md)
- [Hypothesis-test script](scripts/rnn_hypothesis_tests.py)
- [M1–M4 model-selection script](scripts/rnn_model_selection.py)
- [M1–M4 protocol](docs/M1_M4_MODEL_SELECTION.md)
- [Extended audit: corrected Lyapunov, M0–M4, LOFO/LODO, grouped bootstrap](scripts/rnn_extended_audit.py)
- [Full audit of supplied code and provenance questions](docs/EXTENDED_RNN_CODE_AUDIT_2026-11-29.md)
- [Cross-review, corrections and investigation plan](docs/REVIEW_AND_INVESTIGATION_PLAN_2026-11-29.md)
- [Consolidated spectral framework](docs/SPECTRAL_FRAMEWORK_CONSOLIDATED.md)
- [Spectral metrology equations and open questions](docs/SPECTRAL_METROLOGY_EQUATIONS_AND_OPEN_QUESTIONS_2026-11-29.md)
- [Controlled criticality hypotheses H1–H8](docs/CONTROLLED_CRITICALITY_HYPOTHESES_2026-11-29.md)
- [Controlled criticality experiment script](scripts/criticality_hypotheses.py)
- [Controlled criticality unit tests](tests/test_criticality_hypotheses.py)
- [Spectral framework implementation](scripts/spectral_framework.py)
- [Spectral framework unit tests](tests/test_spectral_framework.py)

## Run

Requirements: Python 3.10+ and NumPy.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python scripts/criticality_hypotheses.py --out results/criticality --n 32 64 128 --seeds 0 1 2 3 --rho-targets 0.7 0.9 1.1 --shears 0.1 0.3 0.6 --gains 0.6 0.8 1.0 1.2 1.4

The experiment writes matrix/gain/repeat observations, per-matrix summaries, paired normal-versus-triangular comparisons and a JSON hypothesis record. The paired matrices have identical eigenvalues. Gaussian controls are radius-matched, not isospectral.

## Interpretation

- Local stability of the origin: exactly g_c = 1/rho(W), from J(0)=gW.
- Nonlinear Lyapunov transition: measured separately along the nonlinear trajectory. It can be unresolved on the chosen gain grid.
- Transient amplification: measured as max ||(gW)^k||_2, including k=0.
- Resolvent contour values are diagnostics, not exact Kreiss constants.
- Synthetic outputs do not validate previously reported R²≈0.997, 99.2% accuracy, Φc≈0.773, factor-five separation, or 5–10% transient growth without original data and manifests.

No synthetic output is evidence of empirical validity on biological, industrial, or real-world data.
