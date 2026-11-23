import unittest

from runtime import fixed_statistics, without_aux
from shared import c_Attention, torch
from ts_benchmark.baselines.catch.layers.RevIN import RevIN


class RuntimeTests(unittest.TestCase):
    def test_attention_values_and_restoration(self):
        torch.manual_seed(2)
        layer = c_Attention(4, 16, 32, dropout=0).eval()
        values = torch.randn(5, 2, 4)
        mask = torch.eye(2).expand(5, 2, 2)
        old_forward = layer.forward
        expected = layer(values, mask)
        with without_aux(layer):
            actual = layer(values, mask)
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            self.assertEqual(float(actual[2]), 0)
            layer.train()
            with self.assertRaises(RuntimeError):
                layer(values, mask)
            layer.eval()
        self.assertEqual(layer.forward, old_forward)
        with self.assertRaisesRegex(RuntimeError, "test restoration"):
            with without_aux(layer):
                raise RuntimeError("test restoration")
        self.assertEqual(layer.forward, old_forward)

    def test_fixed_statistics_uses_and_restores(self):
        layer = RevIN(2, affine=False)
        values = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
        mean, std = torch.ones((1, 1, 2)), torch.full((1, 1, 2), 2.)
        method = layer._get_statistics
        with fixed_statistics(layer, mean, std):
            normalized = layer(values, "norm")
            torch.testing.assert_close(normalized, (values - mean) / std)
            torch.testing.assert_close(layer(normalized, "denorm"), values)
        self.assertEqual(layer._get_statistics, method)
        layer(values, "norm")
        torch.testing.assert_close(layer.mean, values.mean(1, keepdim=True))


if __name__ == "__main__":
    unittest.main()
