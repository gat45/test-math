import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from spectral_contract import (benettin, classify_lyapunov, entropy_rank, henrici,
    participation_rank, prevalence_report, resolvent, resolvent_peak,
    resolvent_log_peak, spectral_radius, transient_gain)


class SpectralContractTests(unittest.TestCase):
    def test_zero_henrici(self):
        self.assertEqual(henrici(np.zeros((3,3))),0.0)

    def test_complex_adjoint_and_scale_invariance(self):
        w=np.array([[0.5,0.3j],[-0.2j,0.4]])
        self.assertAlmostEqual(henrici(w),henrici(w.conj().T),places=12)
        self.assertAlmostEqual(henrici(w),henrici(2*w),places=12)
        self.assertGreater(spectral_radius(w),0)

    def test_normal_matrix(self):
        rng=np.random.default_rng(0)
        q,_=np.linalg.qr(rng.normal(size=(8,8)))
        self.assertLess(henrici(q),1e-13)

    def test_ranks(self):
        self.assertAlmostEqual(participation_rank(np.eye(4)),4.0)
        self.assertAlmostEqual(entropy_rank(np.eye(4)),4.0)

    def test_resolvent_zero_radius_is_singular(self):
        self.assertEqual(resolvent(np.zeros((3,3))),float("inf"))

    def test_resolvent_rejects_unknown_reducer(self):
        with self.assertRaises(ValueError):
            resolvent(np.eye(2),reduce="typo")

    def test_resolvent_reducer_outputs(self):
        w=np.diag([0.8,0.2])
        self.assertTrue(np.isfinite(resolvent(w,reduce="mean_log")))
        self.assertAlmostEqual(resolvent_peak(w,points=64),25.0,places=10)
        self.assertAlmostEqual(resolvent_log_peak(w,points=64),np.log(25.0),places=10)
        self.assertAlmostEqual(resolvent(w,reduce="peak",points=64),25.0,places=10)

    def test_transient_gain_includes_k_zero(self):
        self.assertEqual(transient_gain(np.diag([0.5,0.2]),5),(1.0,0))

    def test_benettin_diagonal(self):
        r=benettin(np.diag([0.5,0.2]),1.0,seed=7,steps=1200,burn=300,blocks=8)
        self.assertAlmostEqual(r["lam"],np.log(0.5),places=7)
        self.assertEqual(r["label"],"STABLE")

    def test_benettin_rejects_complex(self):
        with self.assertRaises(TypeError):
            benettin(np.eye(2,dtype=complex),1.0)

    def test_benettin_rejects_bad_blocks(self):
        with self.assertRaises(ValueError):
            benettin(np.eye(2),1.0,steps=20,burn=10,blocks=11)

    def test_classification_band(self):
        self.assertEqual(classify_lyapunov(1e-5,1e-4),"INDETERMINATE")

    def test_prevalence(self):
        r=prevalence_report([0]*99+[1],[0]*100)
        self.assertAlmostEqual(r["accuracy"],0.99)
        self.assertAlmostEqual(r["balanced_accuracy"],0.5)
        self.assertFalse(r["beats_trivial"])

    def test_prevalence_rejects_invalid_labels(self):
        with self.assertRaises(ValueError):
            prevalence_report([0,2],[0,0])

    def test_invalid_matrix_rejected(self):
        with self.assertRaises(ValueError):
            henrici(np.ones((2,3)))
        with self.assertRaises(ValueError):
            spectral_radius(np.array([[np.nan]]))


if __name__=="__main__":
    unittest.main()
