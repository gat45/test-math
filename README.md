# test-math — RNN / DMFT / non-normality / BBP audit

This repository contains an evidence-aware research dossier and reproducible **synthetic falsification harness** for proposed recurrent-network relations.

## Start here

- [Full research report](docs/RNN_DMFT_BBP_AUDIT.md)
- [Psi predictive-model integration and falsification protocol](docs/PSI_PREDICTIVE_MODEL_INTEGRATION_2026-11-29.md)
- [Psi implementation](scripts/psi_model.py)
- [Psi unit tests](tests/test_psi_model.py)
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
    python scripts/rnn_extended_audit.py --out results/extended_audit
    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target resolvent_peak_grid --out results/psi_resolvent
    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target Gmax --out results/psi_transient

The Psi script fits A, gamma and beta on training folds only. It reports both fitted coefficients and the historical locked values A=2.099, gamma=0.650, beta=0.800. Validation is grouped by matrix identity (LOFO/LODO).

## Interpretation

- Local stability of the origin: exactly g_c = 1/rho(W), from J(0)=gW.
- Nonlinear Lyapunov transition: measured separately along the nonlinear trajectory. It can be unresolved on the chosen gain grid.
- Transient amplification: measured as max ||(gW)^k||_2, including k=0.
- Psi uses Z=alpha_w*rho(W)*H(W) and the participation-ratio effective rank.
- Current Psi targets are resolvent_peak_grid and Gmax. These are synthetic proxies, not the undefined BBP_obs outlier statistic.
- Normal matrices have H=0 and Z=0; they are outside the positive-domain log fit and are not given a pseudocount.
- Resolvent contour values are diagnostics, not exact Kreiss constants.
- Synthetic outputs do not validate previously reported R²≈0.997, 99.2% accuracy, Φc≈0.773, factor-five separation, or 5–10% transient growth without original data and manifests.

No synthetic output is evidence of empirical validity on biological, industrial, or real-world data.
