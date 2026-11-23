import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as functional

from fusion import FrozenRuntime, FusedHead, SharedLatent, apply_fusion


class TinyHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.individual = False
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.linear3 = nn.Linear(width, width)
        self.linear4 = nn.Linear(width, 5)

    def forward(self, x):
        x = x.flatten(-2)
        x = functional.relu(self.linear1(x)) + x
        x = functional.relu(self.linear2(x)) + x
        x = functional.relu(self.linear3(x)) + x
        return self.linear4(x)


class TinyCore(nn.Module):
    def __init__(self, patches=3):
        super().__init__()
        self.patches = patches
        self.frequency_transformer = nn.Module()
        self.frequency_transformer.add_module("mlp_head", nn.Linear(2, 4))
        self.get_r = nn.Linear(4, 4)
        self.get_i = nn.Linear(4, 4)
        self.head_f1 = TinyHead(patches * 4)
        self.head_f2 = TinyHead(patches * 4)

    def forward(self, h):
        b, channels, patches, width = h.shape
        h = h.permute(0, 2, 1, 3).reshape(b * patches, channels, width)
        z = self.frequency_transformer.get_submodule("mlp_head")(h)
        r = self.get_r(z).reshape(b, patches, channels, 4).permute(0, 2, 1, 3)
        i = self.get_i(z).reshape(b, patches, channels, 4).permute(0, 2, 1, 3)
        return self.head_f1(r), self.head_f2(i)


class FusionTests(unittest.TestCase):
    def test_two_branches_bias_layout_and_residual(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                for patches in (1, 3):
                    with self.subTest(device=device, dtype=dtype, patches=patches):
                        torch.manual_seed(11)
                        reference = TinyCore(patches).to(device=device, dtype=dtype).eval()
                        runtime = FrozenRuntime(copy.deepcopy(reference)).eval()
                        apply_fusion(runtime)
                        h = torch.randn(2, 3, patches, 2, device=device, dtype=dtype)
                        with torch.no_grad():
                            before = reference(h)
                            after = runtime(h)
                        for a, b in zip(before, after):
                            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                        self.assertIsNone(runtime.latent.value)
                        runtime.close()

    def test_failure_clears_cached_latent(self):
        runtime = FrozenRuntime(TinyCore()).eval()
        apply_fusion(runtime)

        def fail(_module, _args):
            raise RuntimeError("injected")

        handle = runtime.core.head_f1.register_forward_pre_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                runtime(torch.randn(1, 3, 3, 2))
            self.assertIsNone(runtime.latent.value)
        finally:
            handle.remove()
            runtime.close()

    def test_training_and_double_fusion_are_rejected(self):
        runtime = FrozenRuntime(TinyCore())
        with self.assertRaises(RuntimeError):
            apply_fusion(runtime)
        runtime.eval()
        apply_fusion(runtime)
        with self.assertRaises(RuntimeError):
            apply_fusion(runtime)
        runtime.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
