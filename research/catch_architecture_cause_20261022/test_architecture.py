from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "catch_calit2_transfer_20261022"))
import common
import numpy as np
import torch
from architecture import exact_isolation, point_mean
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention


class ArchitectureTests(unittest.TestCase):
    def test_indexed_physical_fold(self):
        expected = np.arange(9, dtype=float)
        windows = np.stack([expected[start:start + 4] for start in range(6)])
        order = [3, 0, 2, 5, 4, 1]
        np.testing.assert_array_equal(point_mean(windows[order], order), expected)
        np.testing.assert_array_equal(point_mean(np.ones((6, 4))), np.ones(9))
        with self.assertRaises(ValueError):
            point_mean(windows, [0] * 6)
        with self.assertRaises(ValueError):
            point_mean(np.array([[np.nan]]))

    def test_isolation_and_restoration(self):
        torch.manual_seed(7)
        layer = c_Attention(4, 2, 32, dropout=0).eval()
        values = torch.randn(3, 2, 4)
        identity = torch.eye(2).expand(3, 2, 2)
        all_allowed = torch.ones_like(identity)
        original = layer(values, all_allowed)[0]
        old_forward = layer.forward
        with exact_isolation(layer, True):
            torch.testing.assert_close(layer(values, all_allowed)[0], original)
            first, attention, _ = layer(values, identity)
            self.assertEqual(float(attention[:, :, 0, 1].abs().max()), 0)
            changed = values.clone()
            changed[:, 1] += 100
            torch.testing.assert_close(layer(changed, identity)[0][:, 0], first[:, 0], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                layer(values, torch.zeros_like(identity))
            layer.train()
            with self.assertRaises(RuntimeError):
                layer(values, identity)
            layer.eval()
        self.assertEqual(layer.forward, old_forward)
        with self.assertRaisesRegex(RuntimeError, "restore"):
            with exact_isolation(layer, True):
                raise RuntimeError("restore")
        self.assertEqual(layer.forward, old_forward)


if __name__ == "__main__":
    unittest.main()
