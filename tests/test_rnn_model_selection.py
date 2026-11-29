import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rnn_model_selection import (
    binary_pr_auc, fit_ridge, predict_ridge, run_models,
    MODEL_FEATURES,
)


class ModelSelectionCorrectionTests(unittest.TestCase):
    def test_rho_only_baseline_exists(self):
        self.assertEqual(MODEL_FEATURES["M0_rho_only"], ["rho"])

    def test_weighted_ridge_runs_and_predicts(self):
        x=np.array([[0.0],[1.0],[2.0],[3.0]])
        y=np.array([0.0,1.0,2.0,3.0])
        model=fit_ridge(x,y,ridge=1e-8,sample_weight=np.ones(4))
        pred=predict_ridge(model,x)
        self.assertLess(float(np.mean((pred-y)**2)),1e-8)

    def test_pr_auc_perfect_ranking(self):
        self.assertAlmostEqual(binary_pr_auc([0,1,0,1],[0.1,0.9,0.2,0.8]),1.0)

    def test_pr_auc_is_nan_for_single_class(self):
        self.assertTrue(np.isnan(binary_pr_auc([0,0,0],[0.1,0.2,0.3])))

    def test_nested_lofo_returns_grouped_predictions(self):
        rows=[]
        for family,offset in [("A",0.0),("B",0.2),("C",0.4),("D",0.6)]:
            for matrix in range(3):
                matrix_id=f"{family}-{matrix}"
                for alpha in (0.5,1.0):
                    for gain in (0.8,1.2):
                        rho=0.7+0.1*matrix+offset
                        rows.append({"family":family,"matrix_id":matrix_id,"n":16,
                          "rho":rho,"H":0.1*matrix,"alpha_w":alpha,"g":gain,
                          "r_eff":2.0+matrix,"Z":alpha*rho*0.1,
                          "alpha_rho":alpha*rho,"lyapunov":rho-0.9+gain*0.01,
                          "Phi":rho+alpha*0.01,"chaos_label":int(rho>0.9)})
        results,preds=run_models(rows,["A","B","C","D"],ridge_grid=(1e-4,1e-2))
        self.assertTrue(results)
        self.assertTrue(preds)
        self.assertTrue(all("selected_ridge_inner_cv" in r for r in results))
        self.assertTrue(all("train_matrices" in r for r in results))


if __name__=="__main__":
    unittest.main()
