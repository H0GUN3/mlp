import unittest

import numpy as np

from quality_run import ROOT, quality_assessment, quality_track
import run_check as runner
from verify_results import read_json


class QualityTests(unittest.TestCase):
    def test_known_numerical_failure_is_not_hidden(self):
        with np.load(runner.BASE / "results/device-0.npz", allow_pickle=False) as archive:
            reference = archive["scores"]
        with np.load(ROOT / "results/fused-0-warm-failure.npz", allow_pickle=False) as archive:
            candidate = archive["scores"]
        labels = np.loadtxt(runner.BASE / "data/test_label.csv", delimiter=",").astype(int)[:len(reference)]
        threshold = read_json(ROOT / "results/PROVENANCE.json")["threshold"]
        result = quality_assessment(candidate, reference, labels, threshold)
        self.assertEqual(result["quality_contract"], "PASS")
        self.assertEqual(result["numerical_contract"], "FAIL")
        self.assertEqual(result["numerical_violations"], 139)

    def test_changed_predictions_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "prediction mismatches"):
            quality_assessment(
                np.array([0.9, 0.8]), np.array([0.1, 0.8]), np.array([0, 1]), 0.5
            )

    def test_ranking_degradation_with_same_predictions_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "auroc"):
            quality_assessment(
                np.array([0.1, 0.2, 0.9, 0.8]),
                np.array([0.1, 0.2, 0.8, 0.9]),
                np.array([0, 1, 0, 1]), 0.5
            )

    def test_runtime_bindings_restore_after_failure(self):
        old_out, old_gate = runner.OUT, runner.score_gate
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with quality_track(np.array([0, 1]), {}):
                raise RuntimeError("injected")
        self.assertEqual(runner.OUT, old_out)
        self.assertIs(runner.score_gate, old_gate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
