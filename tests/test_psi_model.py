import sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from psi_model import HISTORICAL, fit_psi, psi

class PsiModelTests(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(float(psi(2,4,2,.5,.8)),2*np.sqrt(2)*np.exp(-.2),places=12)
    def test_zero_z(self):
        self.assertEqual(float(psi(0,3,2,.65,.8)),0.0)
    def test_invalid_domain(self):
        with self.assertRaises(ValueError): psi(-1,2,1,.5,.2)
        with self.assertRaises(ValueError): psi(1,0,1,.5,.2)
    def test_recover_parameters(self):
        rows=[]
        for z in np.linspace(.2,3,30):
            r=1+2.7*z
            rows.append({"Z":z,"r_eff":r,"y":float(psi(z,r,2.3,.72,.41))})
        p=fit_psi(rows,"y")
        self.assertAlmostEqual(p["A"],2.3,places=7)
        self.assertAlmostEqual(p["gamma"],.72,places=7)
        self.assertAlmostEqual(p["beta"],.41,places=7)
    def test_historical_claims(self):
        self.assertEqual(HISTORICAL,{"A":2.099,"gamma":.650,"beta":.800})

if __name__=="__main__": unittest.main()
