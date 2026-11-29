import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from bbp_wigner_diagnostics import wigner_spike_trial

class WignerSpikeTests(unittest.TestCase):
    def test_reproducibility_and_observable_vector(self):
        a=wigner_spike_trial(40,1.5,17);self.assertEqual(a,wigner_spike_trial(40,1.5,17))
        for k in ("lambda_max","outlier_gap","signal_overlap_sq","theory_lambda_outlier","theory_signal_overlap_sq"):self.assertIn(k,a)
        self.assertGreaterEqual(a["signal_overlap_sq"],0.);self.assertLessEqual(a["signal_overlap_sq"],1.)
    def test_subcritical_reference(self):
        r=wigner_spike_trial(32,.8,1);self.assertEqual(r["theory_lambda_outlier"],2.);self.assertEqual(r["theory_signal_overlap_sq"],0.)
    def test_supercritical_reference(self):
        r=wigner_spike_trial(32,2.,1);self.assertAlmostEqual(r["theory_lambda_outlier"],2.5);self.assertAlmostEqual(r["theory_signal_overlap_sq"],.75)

if __name__=="__main__":unittest.main()
