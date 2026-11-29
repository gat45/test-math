# test-math — RNN / DMFT / non-normality / BBP audit

This repository contains an evidence-aware research dossier and reproducible **synthetic falsification harness** for the proposed recurrent-network relations.

## Start here

- [Full research report](docs/RNN_DMFT_BBP_AUDIT.md)
- [Hypothesis-test script](scripts/rnn_hypothesis_tests.py)
- [M1–M4 model-selection script](scripts/rnn_model_selection.py)
- [M1–M4 protocol](docs/M1_M4_MODEL_SELECTION.md)
- [Extended audit: corrected Lyapunov, M0–M4, LOFO/LODO, grouped bootstrap](scripts/rnn_extended_audit.py)
- [Full audit of supplied code and provenance questions](docs/EXTENDED_RNN_CODE_AUDIT_2026-11-29.md)
- [Cross-review, corrections and investigation plan](docs/REVIEW_AND_INVESTIGATION_PLAN_2026-11-29.md)
- [Consolidated spectral framework: equations, metrics and falsification plan](docs/SPECTRAL_FRAMEWORK_CONSOLIDATED.md)
- [Spectral metrology: equations, conclusions and open questions](docs/SPECTRAL_METROLOGY_EQUATIONS_AND_OPEN_QUESTIONS_2026-11-29.md)
- [Spectral framework implementation](scripts/spectral_framework.py)
- [Spectral framework unit tests](tests/test_spectral_framework.py)
- [Test protocol and interpretation](docs/RNN_DMFT_BBP_AUDIT.md#8-protocole-expérimental)
- [Sources](docs/RNN_DMFT_BBP_AUDIT.md#11-littérature-et-sources)

## Run

Requirements: Python 3.10+ and NumPy.

~~~bash
python -m pip install -r requirements.txt
python scripts/rnn_hypothesis_tests.py --out results/run_001 --n 32 64 --seeds 0 1 2
python scripts/rnn_model_selection.py --out results/model_selection --n 24 40 --seeds 0 1 2 3 4 5 6 7
python scripts/rnn_extended_audit.py --out results/extended_audit --n 24 40 --seeds 0 1 2 3 4 5
~~~

The extended audit writes dataset, fold metrics, out-of-fold predictions, train-only Phi thresholds, matrix-cluster bootstrap intervals, and a summary JSON. It compares M0 against M1–M4 with leave-one-generator-family-out (LOFO) and leave-one-dimension-out (LODO) validation. All reported outputs are synthetic diagnostics.

The first script writes metrics.csv and summary.json. The second writes dataset.csv, model_comparison.csv, predictions.csv, phi_thresholds.csv, and summary.json.

The scripts use generated matrices. They do **not** reproduce or validate previously reported values such as R²≈0.997, 99.2% classification accuracy, Φc≈0.773, A=2.099, γ=0.650, or β=0.800. Those require the original data, code, split manifest, and exact observable definitions.

## Evidence labels

- **ESTABLISHED**: follows from the stated mathematics or a cited result.
- **SUPPORTED CONTEXT**: established in related models, not automatically transferable.
- **HYPOTHESIS**: proposed relation that this repository can test.
- **UNVERIFIED CLAIM**: numerical result reported without reproducible artefacts.
- **NOT IDENTIFIABLE**: the available definitions do not specify a unique test.

No synthetic output is evidence of empirical validity on biological, industrial, or real-world data.
