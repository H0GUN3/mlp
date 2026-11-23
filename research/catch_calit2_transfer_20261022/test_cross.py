import random
import unittest

import numpy as np
import torch

from common import comparison, restore_rng
from diagnose import oracle_f1


class CrossTests(unittest.TestCase):
    def test_rng_restores_all_streams(self):
        state = {"python": random.getstate(), "numpy": np.random.get_state(),
                 "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}

        def draw():
            return [random.random(), np.random.rand(), torch.rand(4),
                    torch.randperm(20), torch.rand(4, device="cuda").cpu()]

        restore_rng(state)
        first = draw()
        restore_rng(state)
        second = draw()
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_numerical_failure_remains_separate(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([1, 2, 3, 4], dtype=float)
        prediction = np.array([0, 0, 1, 1])
        result = comparison(labels, prediction, scores * 1.001, prediction, scores, "label")
        self.assertTrue(result["quality_pass"])
        self.assertFalse(result["numerical_pass"])

    def test_changed_decision_rejected(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.6, 0.9])
        result = comparison(labels, np.array([0, 1, 1, 1]), scores, labels, scores, "label")
        self.assertFalse(result["quality_pass"])
        self.assertEqual(result["prediction_mismatches"], 1)

    def test_ranking_change_rejected(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        altered = np.array([0.1, 0.2, 0.9, 0.8])
        result = comparison(labels, altered, altered, scores, scores, "score")
        self.assertFalse(result["quality_pass"])

    def test_oracle_is_ceiling_not_exported_threshold(self):
        result = oracle_f1(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(result["f1_ceiling"], 0.8)
        self.assertFalse(result["deployable_result"])
        self.assertFalse(result["threshold_exported"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
