import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from spectral_framework import (
    descriptor_rank, descriptor_matrix, henrici_nonnormality,
    log_unified_metric, make_test_matrix, participation_rank,
    resolvent_peak, spectral_radius, spectral_state, transient_gain,
    unified_metric,
)


class SpectralFrameworkTests(unittest.TestCase):
    def test_zero_matrix_has_zero_henrici_measure(self):
        self.assertEqual(henrici_nonnormality(np.zeros((3, 3))), 0.0)

    def test_complex_matrix_preserves_imaginary_component(self):
        w = np.array([[1.0 + 1.0j, 2.0j], [0.0, 0.5 - 0.2j]])
        self.assertGreater(henrici_nonnormality(w), 0.0)
        self.assertAlmostEqual(spectral_radius(w), max(abs(np.linalg.eigvals(w))))

    def test_normal_matrix_has_zero_henrici_measure(self):
        w = np.diag([0.9, 0.4, -0.2])
        self.assertAlmostEqual(henrici_nonnormality(w), 0.0, places=14)

    def test_henrici_measure_is_scale_invariant(self):
        w = np.array([[1.0, 2.0], [0.0, 0.5]])
        self.assertAlmostEqual(
            henrici_nonnormality(w), henrici_nonnormality(7.0*w), places=13
        )

    def test_participation_rank_bounds(self):
        self.assertAlmostEqual(participation_rank(np.eye(4)), 4.0, places=12)
        self.assertAlmostEqual(participation_rank(np.diag([1.0, 0.0, 0.0])), 1.0)

    def test_unified_metric_matches_log_form(self):
        w = np.array([[0.7, 0.8], [0.0, 0.2]])
        direct = unified_metric(w, 2.0, 1.2, 0.5, 0.3, epsilon=1e-8)
        logged = log_unified_metric(w, 2.0, 1.2, 0.5, 0.3, epsilon=1e-8)
        self.assertAlmostEqual(np.log(direct), logged, places=12)

    def test_normal_matrix_requires_declared_epsilon_for_log_model(self):
        w = np.diag([0.8, 0.3])
        with self.assertRaises(ValueError):
            log_unified_metric(w, 1.0, 1.0, 1.0, 1.0)
        self.assertTrue(np.isfinite(log_unified_metric(
            w, 1.0, 1.0, 1.0, 1.0, epsilon=1e-8
        )))

    def test_descriptor_rank_detects_collinear_columns(self):
        t = np.arange(1.0, 8.0)
        x = np.column_stack([t, 2*t, -3*t])
        self.assertEqual(descriptor_rank(x)["rank"], 1)

    def test_descriptor_matrix_uses_rho_h_and_log_effective_rank(self):
        matrices = [make_test_matrix("normal", 4, 1),
                    make_test_matrix("jordan", 4, 1)]
        x = descriptor_matrix(matrices)
        self.assertEqual(x.shape, (2, 3))
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertAlmostEqual(x[0, 1], 0.0, places=12)

    def test_transient_gain_includes_identity(self):
        gain, k = transient_gain(np.diag([0.5, 0.2]), horizon=5)
        self.assertAlmostEqual(gain, 1.0, places=12)
        self.assertEqual(k, 0)

    def test_resolvent_uses_scaled_spectral_contour(self):
        w = np.diag([0.8, 0.2])
        value = resolvent_peak(w, points=64)
        expected = resolvent_peak(w, points=64, radius=1.05*0.8)
        self.assertAlmostEqual(value, expected, places=12)

    def test_resolvent_grid_is_finite_for_diagonal_matrix(self):
        value = resolvent_peak(np.diag([0.2, 0.4]), points=64)
        self.assertTrue(np.isfinite(value))
        self.assertGreater(value, 0)

    def test_resolvent_zero_radius_is_explicitly_undefined(self):
        with self.assertRaises(ValueError):
            resolvent_peak(np.zeros((3, 3)), points=32)

    def test_complex_henrici_uses_conjugate_adjoint(self):
        w = np.array([[1+1j, 2j], [0.5j, 0.2-0.1j]])
        adj = w.conj().T
        expected = np.linalg.norm(adj@w-w@adj, "fro") / np.linalg.norm(w, "fro")**2
        self.assertAlmostEqual(henrici_nonnormality(w), float(expected), places=13)

    def test_spectral_radius_matches_diagonal_eigenvalue(self):
        self.assertAlmostEqual(spectral_radius(np.diag([-0.8, 0.2])), 0.8)

    def test_spectral_state_keys_are_explicit(self):
        state = spectral_state(np.diag([0.8, 0.2]))
        self.assertEqual(set(state), {"rho", "H", "r_eff", "r_entropy"})


if __name__ == "__main__":
    unittest.main()
