import unittest

import numpy as np
import torch

from optimized import AggregationCriterion, OriginalCriterion
from experiment import CATCH_MODULE, aggregation
from verify import metrics


class AggregationTests(unittest.TestCase):
    def test_full_frequency_callable_cpu_gpu(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases = [
            (192, 32, 1, "ordinary", 1.0),
            (192, 32, 1, "zero", 1.0),
            (192, 32, 1, "mixed", 1.0),
            (196, 32, 7, "ordinary", 1.0),
            (32, 32, 1, "ordinary", 1.0),
            (49, 16, 20, "ordinary", 1.0),
            (192, 32, 1, "ordinary", 1e3),
            (192, 32, 1, "ordinary", 1e-5),
        ]
        for device in devices:
            for length, patch, stride, kind, scale in cases:
                cfg = CATCH_MODULE.TransformerConfig(
                    seq_len=length,
                    inference_patch_size=patch,
                    inference_patch_stride=stride,
                )
                torch.manual_seed(17)
                x = torch.rand(2, length, 3, device=device) * scale
                y = x + torch.rand_like(x) * scale
                if kind == "zero":
                    y = x.clone()
                elif kind == "mixed":
                    y[:, :patch] = x[:, :patch]
                    y[:, :, 0] = x[:, :, 0]
                with torch.no_grad():
                    expected = OriginalCriterion(cfg)(x, y)
                    for arm in ("device", "fold"):
                        with self.subTest(device=device, shape=length, kind=kind, scale=scale, arm=arm):
                            actual = AggregationCriterion(cfg, arm)(x, y)
                            torch.testing.assert_close(
                                actual, expected, rtol=1e-5, atol=1e-6, equal_nan=True
                            )

    def test_call_context_restores_on_failure(self):
        for arm in ("original", "device", "fold"):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with aggregation(arm):
                    raise RuntimeError("injected")
            self.assertIs(CATCH_MODULE.frequency_criterion, OriginalCriterion)

    def test_invalid_arm_is_rejected(self):
        with self.assertRaises(ValueError):
            with aggregation("unknown"):
                self.fail("Invalid arm executed")

    def test_wrong_window_is_rejected(self):
        criterion = AggregationCriterion(CATCH_MODULE.TransformerConfig(), "fold")
        with self.assertRaises(ValueError):
            criterion(torch.zeros(1, 16, 3), torch.zeros(1, 16, 3))

    def test_metric_counts_and_no_alarm_case(self):
        labels = np.array([0, 0, 1, 1])
        result = metrics(labels, np.array([0.1, 0.9, 0.8, 0.2]), 0.5)
        self.assertEqual(result["confusion_matrix_tn_fp_fn_tp"], [1, 1, 1, 1])
        self.assertEqual((result["precision"], result["recall"], result["f1"]), (0.5, 0.5, 0.5))
        no_alarm = metrics(labels, np.array([0.1, 0.9, 0.8, 0.2]), 1.0)
        self.assertEqual((no_alarm["precision"], no_alarm["recall"], no_alarm["f1"]), (0, 0, 0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
