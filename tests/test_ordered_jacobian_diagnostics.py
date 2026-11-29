import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from ordered_jacobian_diagnostics import ordered_log_norm,window_diagnostics,pair_mode_diagnostics

class OrderedJacobianTests(unittest.TestCase):
    def test_single_jacobian_matches_spectral_norm(self):
        j=np.array([[[1.,2.],[0.,.5]]]);self.assertAlmostEqual(ordered_log_norm(j),np.log(np.linalg.norm(j[0],2)),places=12)
    def test_order_matters_for_noncommuting_jacobians(self):
        a=np.array([[1.,3.],[0.,.5]]);b=np.array([[.5,0.],[2.,1.]])
        self.assertNotAlmostEqual(ordered_log_norm(np.stack([a,b])),ordered_log_norm(np.stack([b,a])),places=5)
    def test_pair_factorization_exact_at_full_rank(self):
        js=np.random.default_rng(42).normal(size=(3,5,5));rows=pair_mode_diagnostics(js,modes=(5,))
        for i,row in enumerate(rows):
            exact=np.linalg.norm(js[i+1]@js[i],2);self.assertAlmostEqual(row["pair_gain_truncated"],exact,places=10)
            self.assertAlmostEqual(row["truncated_gain_capture"],1.,places=10)
    def test_single_mode_capture_bounded(self):
        rows=pair_mode_diagnostics(np.random.default_rng(7).normal(size=(4,6,6)),modes=(1,))
        self.assertTrue(all(0<=r["truncated_gain_capture"]<=1+1e-10 for r in rows))
    def test_window_count(self):
        js=np.stack([np.eye(3),np.diag([1.,.8,.7]),np.eye(3)])
        self.assertEqual(len(window_diagnostics(js,2,permutations=5)),2)
    def test_zero_product(self):
        self.assertEqual(ordered_log_norm(np.stack([np.zeros((2,2)),np.eye(2)])),float("-inf"))

if __name__=="__main__":unittest.main()
