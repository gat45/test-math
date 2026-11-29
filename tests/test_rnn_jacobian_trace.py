import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from rnn_jacobian_trace import generate_jacobians

class JacobianTraceTests(unittest.TestCase):
    def test_shape_and_finite_values(self):
        js,x=generate_jacobians(np.array([[.5,.2],[-.1,.4]]),1.2,seed=2,steps=20,burn=5)
        self.assertEqual(js.shape,(15,2,2));self.assertEqual(x.shape,(15,2));self.assertTrue(np.all(np.isfinite(js)))
    def test_first_jacobian_formula(self):
        w=np.array([[.4,-.2],[.1,.3]]);js,_=generate_jacobians(w,1.1,seed=3,steps=8,burn=0)
        x0=np.random.default_rng(3).normal(0,.05,2);xn=np.tanh(1.1*w@x0)
        np.testing.assert_allclose(js[0],(1-xn*xn)[:,None]*(1.1*w),rtol=1e-12,atol=1e-12)
    def test_rejects_complex_and_bad_burn(self):
        with self.assertRaises(ValueError):generate_jacobians(np.eye(2,dtype=complex),1.)
        with self.assertRaises(ValueError):generate_jacobians(np.eye(2),1.,steps=10,burn=10)

if __name__=="__main__":unittest.main()
