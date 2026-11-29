import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from loopedqwen_math import (
    apply_gauge, finite_difference_jacobian, gauge_column_scales,
    loopcd_state, propagate_linearized_error, retention_metrics,
    rotate_blocks, solve_precision_budget, validate_orthogonal_rotation,
)


class LoopedQwenMathContracts(unittest.TestCase):
    """Synthetic mathematical contracts; not end-to-end model validation."""

    def test_q09_gauge_invariance_and_round_trip(self):
        rng = np.random.default_rng(9)
        norm = rng.normal(size=16)
        weights = [rng.normal(size=(11, 16)), rng.normal(size=(7, 16))]
        scales = gauge_column_scales(weights, group_size=8)
        self.assertTrue(np.all(scales >= 0.25))
        self.assertTrue(np.all(scales <= 4.0))
        norm_g, weights_g = apply_gauge(norm, weights, scales)
        x = rng.normal(size=16)
        for w, wg in zip(weights, weights_g):
            np.testing.assert_allclose(w @ (norm*x), wg @ (norm_g*x), rtol=1e-12, atol=1e-12)
        norm_rt, weights_rt = apply_gauge(norm_g, weights_g, 1.0/scales)
        np.testing.assert_allclose(norm_rt, norm, rtol=1e-12, atol=1e-12)
        for a, b in zip(weights_rt, weights):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_q09_rejects_bad_shared_width(self):
        with self.assertRaises(ValueError):
            gauge_column_scales([np.ones((2, 3)), np.ones((2, 4))])

    def test_q10_identical_logits_have_zero_kl_and_full_agreement(self):
        logits = np.array([[[4., 1., -2.], [.2, .1, 0.]]])
        result = retention_metrics(logits, logits, top_k=2)
        np.testing.assert_allclose(result["kl_tokenwise"], 0., atol=1e-14)
        self.assertEqual(result["top1_agreement"], 1.)
        self.assertEqual(result["topk_overlap"], 1.)
        self.assertEqual(result["kl_max"], 0.)

    def test_q10_kl_nonnegative_and_tokenwise_quantiles(self):
        ref = np.array([[3., 1., 0.], [0., 1., 2.], [2., 0., 1.]])
        cand = np.array([[0., 1., 3.], [0., 1., 2.], [1., 2., 0.]])
        result = retention_metrics(ref, cand, top_k=2)
        self.assertTrue(np.all(result["kl_tokenwise"] >= -1e-14))
        self.assertGreater(result["kl_max"], 0.)
        self.assertLessEqual(result["kl_p95"], result["kl_max"])

    def test_q11_exact_budget_oracle(self):
        candidates = [
            {"name": "a", "options": [(4, 4, 2.), (8, 8, .2)]},
            {"name": "b", "options": [(4, 4, 1.5), (8, 8, .1)]},
        ]
        result = solve_precision_budget(candidates, 12)
        self.assertEqual(result["total_bytes"], 12)
        self.assertAlmostEqual(result["total_loss"], 1.7)
        self.assertEqual([x["bits"] for x in result["choices"]], [8, 4])

    def test_q11_infeasible_budget_is_explicit(self):
        with self.assertRaises(ValueError):
            solve_precision_budget([{"name": "x", "options": [(4, 10, .1)]}], 9)

    def test_q12_orthogonality_and_block_round_trip(self):
        # Sylvester H16 is a mathematical control, not source Sloane Had.16.3.
        h = np.array([[1.]])
        while h.shape[0] < 16:
            h = np.block([[h, h], [h, -h]])
        rotation = h/4.
        self.assertTrue(validate_orthogonal_rotation(rotation))
        rng = np.random.default_rng(12)
        x = rng.normal(size=(5, 32))
        recovered = rotate_blocks(rotate_blocks(x, rotation), rotation.T)
        np.testing.assert_allclose(recovered, x, rtol=1e-12, atol=1e-12)

    def test_q12_rejects_nonorthogonal_transform(self):
        with self.assertRaises(ValueError):
            rotate_blocks(np.ones(16), np.eye(16)*2)

    def test_q13_finite_difference_jacobian(self):
        def f(x):
            return np.array([x[0]**2+3*x[1], np.sin(x[1])])
        x = np.array([.7, -.2])
        expected = np.array([[1.4, 3.], [0., np.cos(-.2)]])
        np.testing.assert_allclose(finite_difference_jacobian(f, x), expected, rtol=1e-8, atol=1e-8)

    def test_q13_error_recurrence(self):
        history = propagate_linearized_error(
            [np.array([[2.]]), np.array([[.5]])],
            np.array([0.]), [np.array([.1]), np.array([.2])])
        np.testing.assert_allclose(history[:, 0], [0., .1, .25])

    def test_q14_zero_omega_is_identity(self):
        h, ref = np.array([1., -2., 3.]), np.array([-1., .5, 0.])
        np.testing.assert_array_equal(loopcd_state(h, ref, 0.), h)

    def test_q14_contrastive_formula_and_normalization(self):
        h, ref = np.array([2., 1.]), np.array([1., 0.])
        np.testing.assert_allclose(loopcd_state(h, ref, .5), [2.5, 1.5])
        normalized = loopcd_state(h, ref, .5, normalize=True)
        self.assertAlmostEqual(float(np.sqrt(np.mean(normalized**2))), 1.)


if __name__ == "__main__":
    unittest.main()
