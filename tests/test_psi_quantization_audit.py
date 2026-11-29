import unittest
import numpy as np

from scripts.psi_quantization_audit import (
    make_matrix, quant_group, run, scores, weight_error
)


class PsiQuantizationAuditTests(unittest.TestCase):
    def test_seeded_matrix_generation_is_deterministic(self):
        a = make_matrix("heavy", 32, 48, 12345)
        b = make_matrix("heavy", 32, 48, 12345)
        np.testing.assert_array_equal(a, b)

    def test_orthogonal_rectangular_controls(self):
        tall = make_matrix("orth", 48, 32, 7)
        wide = make_matrix("orth", 32, 48, 7)
        np.testing.assert_allclose(tall.T @ tall, np.eye(32), atol=1e-10)
        np.testing.assert_allclose(wide @ wide.T, np.eye(32), atol=1e-10)

    def test_legacy_and_symmetric_codes_are_identical_with_maxabs_scale(self):
        # scale=max(abs(group))/qmax makes -qmax-1 unreachable after rounding.
        w = np.random.default_rng(9).normal(size=(17, 131))
        np.testing.assert_array_equal(
            quant_group(w, 4, symmetric_codes=False),
            quant_group(w, 4, symmetric_codes=True),
        )

    def test_quantization_error_is_finite_and_nonnegative(self):
        w = np.random.default_rng(11).normal(size=(12, 129))
        for bits in (2, 3, 4, 8):
            e = weight_error(w, bits)
            self.assertTrue(np.isfinite(e))
            self.assertGreaterEqual(e, 0.0)

    def test_spectral_scores_are_finite(self):
        w = make_matrix("lowrank", 40, 56, 19)
        d = scores(w)
        for key in ("psi_q", "z", "z_filt", "r_eff", "psi_q_filt"):
            self.assertTrue(np.isfinite(d[key]), key)

    def test_campaign_has_84_rows_and_stable_seeds(self):
        a, b = run(), run()
        self.assertEqual(len(a), 84)
        self.assertEqual([x["seed"] for x in a], [x["seed"] for x in b])
        for x, y in zip(a, b):
            self.assertEqual(x["kind"], y["kind"])
            self.assertEqual(x["shape"], y["shape"])
            self.assertAlmostEqual(x["E4"], y["E4"], places=14)
            self.assertAlmostEqual(x["psi_q"], y["psi_q"], places=12)


if __name__ == "__main__":
    unittest.main()
