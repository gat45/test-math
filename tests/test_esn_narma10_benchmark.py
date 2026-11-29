import unittest
import numpy as np
from scripts.esn_narma10_benchmark import (
    benettin_qr, make_matrix, narma10, spectrum_summary,
    spectral_descriptors, run_reservoir, nmse, evaluate_spectrum_lofo,
    normalize_radius, henrici
)

class ESNNarma10Tests(unittest.TestCase):
    def test_narma10_shapes_and_finite(self):
        u,y=narma10(100,7)
        self.assertEqual(u.shape,(100,)); self.assertEqual(y.shape,(100,))
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertTrue(np.all((u>=0)&(u<=0.5)))

    def test_benettin_identity(self):
        self.assertTrue(np.allclose(benettin_qr(np.zeros((200,4)),np.eye(4)),0,atol=1e-12))

    def test_benettin_contraction(self):
        c=0.7
        got=benettin_qr(np.zeros((300,3)),c*np.eye(3))
        self.assertTrue(np.allclose(got,np.log(c),atol=1e-12))

    def test_positive_spectrum_summary(self):
        s=spectrum_summary(np.array([0.3,0.1,-0.2,-0.5]))
        self.assertEqual(s["n_positive"],2)
        self.assertAlmostEqual(s["fraction_positive"],0.5)
        self.assertAlmostEqual(s["positive_width"],0.2)

    def test_qr_interval_preserves_diagonal_spectrum(self):
        states=np.zeros((100,3))
        w=np.diag([0.8,0.5,0.2])
        one=benettin_qr(states,w,qr_interval=1)
        five=benettin_qr(states,w,qr_interval=5)
        self.assertTrue(np.allclose(one,five,atol=1e-12))

    def test_spectrum_lofo_targets_are_registered(self):
        rows=[]
        for family,offset in (("A",0.0),("B",0.2)):
            for seed in range(6):
                rows.append({"family":family,"matrix_id":f"{family}-{seed}","nmse":0.2+offset+seed*0.01,
                    "rho":0.6+seed*0.05,"H":0.1+offset,"r_eff_pr":2.0+seed*0.1,
                    "Psi":0.2+seed*0.01,"Phi":-0.1+seed*0.01,
                    "fraction_positive":0.1+seed*0.01,"sum_positive":0.2+seed*0.02,
                    "positive_width":0.05+seed*0.005,"positive_participation":1.0+seed*0.1,
                    "kaplan_yorke_dimension":1.0+seed*0.2,"lambda_max":0.1+seed*0.01})
        result=evaluate_spectrum_lofo(rows)
        self.assertIn("positive_width",result)
        self.assertIn("psi",result["positive_width"])
        self.assertEqual(len(result["positive_width"]["psi"]),2)

    def test_all_matrix_families_normalized(self):
        for f in ("gaussian","orthogonal","symmetric","triangular","jordan","sparse","lowrank"):
            w=make_matrix(f,12,3,0.9)
            self.assertAlmostEqual(max(abs(np.linalg.eigvals(w))),0.9,places=8)

    def test_normal_matrix_psi_phi_domain(self):
        d=spectral_descriptors(np.eye(5),0.5)
        self.assertAlmostEqual(d["H"],0.0,places=12)
        self.assertEqual(d["Psi"],0.0)
        self.assertTrue(np.isnan(d["Phi"]))

    def test_reservoir_and_nmse(self):
        states=run_reservoir(0.5*np.eye(3),np.array([0.1,0.2,0.3]),np.ones((3,1)))
        self.assertEqual(states.shape,(3,3))
        self.assertEqual(nmse(np.array([1.,2.]),np.array([1.,2.])),0.0)

    def test_complex_matrix_is_not_cast_to_real(self):
        w=np.array([[0.5+0.2j,0.1j],[0.0,0.2-0.1j]])
        normalized=normalize_radius(w,0.9)
        self.assertTrue(np.iscomplexobj(normalized))
        self.assertGreater(henrici(normalized),0.0)
        states=run_reservoir(normalized,np.array([0.1,0.2]),np.ones((2,1)))
        self.assertTrue(np.iscomplexobj(states))
        self.assertTrue(np.all(np.isfinite(states)))

if __name__=="__main__": unittest.main()
