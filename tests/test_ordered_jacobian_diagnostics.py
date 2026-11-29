import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))

from ordered_jacobian_diagnostics import ordered_log_norm, window_diagnostics


class OrderedJacobianTests(unittest.TestCase):
    def test_single_jacobian_matches_spectral_norm(self):
        j=np.array([[[1.0,2.0],[0.0,0.5]]])
        self.assertAlmostEqual(ordered_log_norm(j),np.log(np.linalg.norm(j[0],2)),places=12)

    def test_order_matters_for_noncommuting_jacobians(self):
        a=np.array([[1.0,3.0],[0.0,0.5]])
        b=np.array([[0.5,0.0],[2.0,1.0]])
        ab=ordered_log_norm(np.stack([a,b]))
        ba=ordered_log_norm(np.stack([b,a]))
        self.assertNotAlmostEqual(ab,ba,places=5)

    def test_reordering_diagnostic_has_one_row_per_window(self):
        js=np.stack([np.diag([1.2,0.8]),np.array([[1.0,0.5],[0.0,0.9]]),
                     np.diag([0.7,1.1]),np.array([[0.8,0.0],[0.4,1.0]])])
        rows=window_diagnostics(js,2,permutations=20,seed=3)
        self.assertEqual(len(rows),3)
        self.assertTrue(all("h_L_ordered" in r and "ordered_percentile" in r for r in rows))

    def test_zero_product_is_negative_infinity(self):
        js=np.stack([np.zeros((2,2)),np.eye(2)])
        self.assertEqual(ordered_log_norm(js),float("-inf"))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            window_diagnostics(np.ones((4,2)),2)


if __name__=="__main__":
    unittest.main()
