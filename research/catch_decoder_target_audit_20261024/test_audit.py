import unittest

import numpy as np
from target_audit import ridge_fit
from analyze_targets import rank_diagnostics


class RidgeTests(unittest.TestCase):
    def test_centering_bias_and_closed_form(self):
        x = np.array([[1., 2.], [2., -1.], [3., 4.], [-1., 5.], [0., -2.]])
        y = x @ np.array([[2., -3.], [.5, 4.]]) + [7., -2.]
        w, b, alpha = ridge_fit(x, y)
        xc, yc = x - x.mean(0), y - y.mean(0)
        augmented = np.vstack([xc, np.sqrt(alpha) * np.eye(2)])
        target = np.vstack([yc, np.zeros((2, 2))])
        independent = np.linalg.lstsq(augmented, target, rcond=None)[0]
        np.testing.assert_allclose(w.T, independent, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x.mean(0) @ w.T + b, y.mean(0), rtol=1e-6, atol=1e-6)

    def test_targets_do_not_change_ridge(self):
        x = np.arange(30, dtype=float).reshape(10, 3)
        self.assertEqual(ridge_fit(x, x[:, :2])[2], ridge_fit(x, -3*x[:, :2]+5)[2])
        with self.assertRaises(ValueError):
            ridge_fit(x, x[:4])
        with self.assertRaises(ValueError):
            ridge_fit(x, np.full((10, 2), np.nan))

    def test_pair_order_and_ties(self):
        y = np.array([0, 0, 1, 1])
        original = np.array([0., 1., 1., 2.])
        better = np.array([0., 1., 2., 3.])
        result = rank_diagnostics(y, better, original)
        self.assertEqual(result["pairwise_auroc"], 1.0)
        self.assertEqual(result["pairwise_auroc_delta"], .125)
        self.assertEqual(result["pair_order_gain"], .5)
        self.assertEqual(result["pair_order_loss"], 0.0)
        same = rank_diagnostics(y, original, original)
        self.assertAlmostEqual(same["spearman_with_original"], 1.0)
        self.assertIsNone(rank_diagnostics(y, np.ones(4), original)["spearman_with_original"])


if __name__ == "__main__":
    unittest.main()
