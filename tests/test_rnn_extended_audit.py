import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rnn_extended_audit import lyapunov_benettin, grouped_bootstrap
from rnn_hypothesis_tests import transient_gain


class ExtendedAuditTests(unittest.TestCase):
    def test_tangent_lyapunov_matches_linear_diagonal_map(self):
        # The origin is stable. The top exponent must converge to log(g * lambda_max).
        w = np.diag([0.5, 0.2])
        estimate = lyapunov_benettin(w, 1.0, seed=7, steps=1200, burn=300)
        self.assertAlmostEqual(estimate, np.log(0.5), places=8)

    def test_transient_gain_includes_identity(self):
        # For a contraction, max_{0<=k<=K} ||W^k||_2 is exactly 1.
        w = np.diag([0.5, 0.2])
        gain, k = transient_gain(w, horizon=5)
        self.assertAlmostEqual(gain, 1.0, places=12)
        self.assertEqual(k, 0)

    def test_zero_matrix_has_negative_infinite_exponent(self):
        estimate = lyapunov_benettin(np.zeros((3, 3)), 1.0, seed=1, steps=20, burn=5)
        self.assertEqual(estimate, float("-inf"))

    def test_grouped_bootstrap_is_paired_against_m0(self):
        rows = []
        for matrix_id, errors in {
            "A": {"M0": [1.0, 1.0], "M1": [0.5, 0.5]},
            "B": {"M0": [2.0, 2.0], "M1": [1.0, 1.0]},
        }.items():
            for model, values in errors.items():
                for j, error in enumerate(values):
                    rows.append({
                        "axis": "family", "model": model,
                        "obs_id": f"{matrix_id}-{j}", "matrix_id": matrix_id,
                        "y_true": 0.0, "y_pred": error ** 0.5
                    })
        result = grouped_bootstrap(rows, reps=100, seed=11)
        m1 = next(r for r in result if r["axis"] == "family" and r["model"] == "M1")
        self.assertLess(m1["delta_mse_vs_M0"], 0.0)
        self.assertLess(m1["delta_ci95_high"], 0.0)
        self.assertEqual(m1["bootstrap_clusters"], 2)

if __name__ == "__main__":
    unittest.main()
