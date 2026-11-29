import unittest
import numpy as np
from scripts.psi_functional_quantization_audit import activation_batches, relative_output_error, run, summarize


class PsiFunctionalAuditTests(unittest.TestCase):
    def test_activation_batches_are_deterministic(self):
        a=activation_batches(24,123,samples=32)
        b=activation_batches(24,123,samples=32)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])

    def test_relative_output_error_zero_for_exact_weights(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(16,8)); w=rng.normal(size=(8,5))
        self.assertEqual(relative_output_error(x,w,w),0.0)

    def test_campaign_shape_and_finite_values(self):
        rows=run(samples=64)
        self.assertEqual(len(rows),84)
        summary=summarize(rows)
        self.assertEqual(summary["matrix_count"],84)
        for row in rows:
            for key in ("E4","E_X_gaussian","E_X_sparse","E_X_correlated"):
                self.assertTrue(np.isfinite(row[key]),(row["kind"],key))


if __name__=="__main__": unittest.main()
