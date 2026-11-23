from types import SimpleNamespace
import unittest

from shared import original, torch
from decoder import DirectDecoder, assemble, backbone_state


class DecoderTests(unittest.TestCase):
    def test_backbone_layout_and_denormalization(self):
        config = SimpleNamespace(
            c_in=2, seq_len=32, affine=0, subtract_last=0, patch_size=8, patch_stride=8,
            cf_dim=4, d_model=8, e_layers=1, n_heads=2, head_dim=4, d_ff=8, dropout=0.,
            regular_lambda=.5, temperature=.07, individual=0, head_dropout=0.,
        )
        torch.manual_seed(10)
        teacher = original.CATCH_MODULE.CATCHModel(config).eval()
        student = assemble({"config": vars(config), "backbone": backbone_state(teacher)}, DirectDecoder(16, 32, "linear"))
        source_h, student_h = [], []
        a = teacher.frequency_transformer.mlp_head.register_forward_pre_hook(lambda _m, args: source_h.append(args[0].detach()))
        b = student.decoder.register_forward_pre_hook(lambda _m, args: student_h.append(args[0].detach()))
        values = torch.randn(3, 32, 2)
        try:
            with torch.inference_mode():
                torch.manual_seed(20)
                teacher(values)
                torch.manual_seed(20)
                output, spectrum, auxiliary = student(values)
                expected_h = source_h[0].reshape(3, 4, 2, 4).permute(0, 2, 1, 3).flatten(-2)
                torch.testing.assert_close(student_h[0], expected_h, rtol=0, atol=0)
                expected_output = student.decoder(expected_h).transpose(1, 2) * teacher.revin_layer.stdev + teacher.revin_layer.mean
                torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
                self.assertIsNone(spectrum)
                self.assertIsNone(auxiliary)
        finally:
            a.remove()
            b.remove()
        student.train()
        with self.assertRaises(RuntimeError):
            student(values)

    def test_residual_starts_at_linear_control(self):
        linear = DirectDecoder(7, 5, "linear")
        residual = DirectDecoder(7, 5, "residual")
        residual.linear.load_state_dict(linear.linear.state_dict())
        values = torch.randn(4, 3, 7)
        torch.testing.assert_close(residual(values), linear(values), rtol=0, atol=0)
        self.assertTrue(all(not p.requires_grad for p in residual.linear.parameters()))
        with self.assertRaises(ValueError):
            DirectDecoder(7, 5, "unknown")


if __name__ == "__main__":
    unittest.main()
