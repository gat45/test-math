import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from criticality_hypotheses import (
    estimate_zero_crossing, henrici_measure, local_origin_threshold,
    make_matrix_pair, participation_rank, resolvent_contour,
    spectral_radius, tangent_lyapunov, transient_gain,
)


class CriticalityHypothesisTests(unittest.TestCase):
    def test_local_threshold_is_inverse_spectral_radius(self):
        self.assertAlmostEqual(local_origin_threshold(np.diag([0.8,-0.3,0.1])), 1.25)

    def test_zero_matrix_has_infinite_local_threshold(self):
        self.assertEqual(local_origin_threshold(np.zeros((3,3))), float("inf"))

    def test_normal_and_triangular_pair_is_isospectral(self):
        normal, triangular = make_matrix_pair(8,0.9,4,0.4)
        self.assertTrue(np.allclose(np.linalg.eigvals(normal),np.linalg.eigvals(triangular)))
        self.assertAlmostEqual(spectral_radius(normal),spectral_radius(triangular),places=12)

    def test_shear_changes_henrici_not_local_threshold(self):
        normal, triangular = make_matrix_pair(8,0.9,4,0.5)
        self.assertAlmostEqual(henrici_measure(normal),0.0,places=14)
        self.assertGreater(henrici_measure(triangular),0.0)
        self.assertAlmostEqual(local_origin_threshold(normal),local_origin_threshold(triangular),places=12)

    def test_henrici_is_scale_invariant(self):
        w=np.array([[0.7,0.8],[0.0,0.2]])
        self.assertAlmostEqual(henrici_measure(w),henrici_measure(3*w),places=13)

    def test_participation_rank_identity(self):
        self.assertAlmostEqual(participation_rank(np.eye(5)),5.0,places=12)

    def test_transient_gain_includes_identity(self):
        gain,k=transient_gain(np.diag([0.5,0.2]),horizon=10)
        self.assertEqual(k,0)
        self.assertAlmostEqual(gain,1.0,places=13)

    def test_transient_gain_detects_shear(self):
        _,w=make_matrix_pair(8,0.8,1,0.8)
        gain,k=transient_gain(w,horizon=12)
        self.assertGreater(gain,1.0)
        self.assertGreater(k,0)

    def test_tangent_lyapunov_linear_contraction(self):
        estimate=tangent_lyapunov(np.diag([0.5,0.2]),1.0,seed=7,steps=1000,burn=200)
        self.assertAlmostEqual(estimate,np.log(0.5),places=7)

    def test_zero_crossing(self):
        self.assertAlmostEqual(estimate_zero_crossing([0.5,1.0,1.5],[-0.5,0.0,0.5]),1.0)
        self.assertTrue(np.isnan(estimate_zero_crossing([0.5,1.0],[-1.0,-0.1])))

    def test_resolvent_contour_is_outside_spectrum(self):
        w=np.diag([0.2,0.8])
        value,radius=resolvent_contour(w,margin=0.1,points=32)
        self.assertTrue(np.isfinite(value))
        self.assertGreater(radius,spectral_radius(w))

    def test_zero_radius_resolvent_is_infinite_at_singular_contour(self):
        value, radius = resolvent_contour(np.zeros((3,3)))
        self.assertEqual(value, float("inf"))
        self.assertEqual(radius, 0.0)


if __name__=="__main__":
    unittest.main()
