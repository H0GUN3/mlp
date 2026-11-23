"""Inference-only affine composition with the original residual kept intact."""

from dataclasses import dataclass
import time

import torch
from torch import nn
from torch.nn import functional as functional


@dataclass
class SharedLatent:
    value: torch.Tensor | None = None


class FrozenRuntime(nn.Module):
    """Expose the unchanged core while bounding the lifetime of a shared latent."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.latent = SharedLatent()
        self.capture_handle = None

    def enable_capture(self):
        if self.capture_handle is not None:
            raise RuntimeError("Capture already installed.")

        def capture(_module, args):
            self.latent.value = args[0]

        self.capture_handle = self.core.frequency_transformer.mlp_head.register_forward_pre_hook(capture)

    def close(self):
        if self.capture_handle is not None:
            self.capture_handle.remove()
            self.capture_handle = None
        self.latent.value = None

    def forward(self, values):
        if self.training:
            raise RuntimeError("FrozenRuntime is inference-only.")
        self.latent.value = None
        try:
            return self.core(values)
        finally:
            self.latent.value = None


def compose_weights(head, expansion: nn.Linear, projection: nn.Linear):
    if head.individual:
        raise ValueError("Only the pinned shared-head path is supported.")
    if expansion.bias is None or projection.bias is None or head.linear1.bias is None:
        raise ValueError("The fixed affine path requires its original biases.")
    expanded, latent = expansion.weight.shape
    output, input_width = head.linear1.weight.shape
    if input_width % expanded or output != input_width:
        raise ValueError("The residual head must preserve the expanded width.")
    if tuple(projection.weight.shape) != (expanded, expanded):
        raise ValueError("Projection dimension mismatch.")
    patches = input_width // expanded
    with torch.no_grad():
        a = expansion.weight.double()
        b = projection.weight.double()
        c = b @ a
        d = b @ expansion.bias.double() + projection.bias.double()
        w = head.linear1.weight.double().reshape(output, patches, expanded)
        fused_w = torch.einsum("hpd,df->hpf", w, c).reshape(output, patches * latent)
        fused_b = torch.einsum("hpd,d->h", w, d) + head.linear1.bias.double()
    return fused_w, fused_b, patches, latent


class FusedHead(nn.Module):
    def __init__(self, original, weight, bias, patches: int, latent: int, shared: SharedLatent):
        super().__init__()
        dtype = original.linear1.weight.dtype
        self.weight = nn.Parameter(weight.to(dtype=dtype).contiguous(), requires_grad=False)
        self.bias = nn.Parameter(bias.to(dtype=dtype).contiguous(), requires_grad=False)
        self.linear2 = original.linear2
        self.linear3 = original.linear3
        self.linear4 = original.linear4
        self.patches = patches
        self.latent_width = latent
        self.shared = shared

    def first_block(self, expanded, latent):
        b, channels, patches, _ = expanded.shape
        if patches != self.patches or latent.shape != (b * patches, channels, self.latent_width):
            raise ValueError("Captured latent does not match this head invocation.")
        compact = (
            latent.reshape(b, patches, channels, self.latent_width)
            .permute(0, 2, 1, 3)
            .reshape(b, channels, patches * self.latent_width)
        )
        residual = expanded.flatten(start_dim=-2)
        return functional.relu(functional.linear(compact, self.weight, self.bias)) + residual

    def forward(self, expanded):
        latent = self.shared.value
        if latent is None:
            raise RuntimeError("No latent was captured for this inference call.")
        values = self.first_block(expanded, latent)
        values = functional.relu(self.linear2(values)) + values
        values = functional.relu(self.linear3(values)) + values
        return self.linear4(values)


def audit_actual_block(head, expansion, projection, weights, bias, patches, latent_width, probe):
    """Separate algebra validation from diagnostic float32 accumulation differences."""
    device = head.linear1.weight.device
    latent32 = probe["latent"].to(device)
    expanded32 = probe["expanded"].to(device)
    linear_output32 = probe["linear_output"].to(device)
    b, channels, _, _ = expanded32.shape
    h64 = latent32.double()
    with torch.no_grad():
        expanded64 = functional.linear(
            functional.linear(h64, expansion.weight.double(), expansion.bias.double()),
            projection.weight.double(),
            projection.bias.double(),
        )
        x64 = expanded64.reshape(b, patches, channels, -1).permute(0, 2, 1, 3).flatten(-2)
        reference64 = functional.relu(
            functional.linear(x64, head.linear1.weight.double(), head.linear1.bias.double())
        ) + x64
        compact64 = h64.reshape(b, patches, channels, latent_width).permute(0, 2, 1, 3).flatten(-2)
        fused64 = functional.relu(functional.linear(compact64, weights, bias)) + x64
        torch.testing.assert_close(fused64, reference64, rtol=1e-10, atol=1e-10)
        shared = SharedLatent(latent32)
        temporary = FusedHead(head, weights, bias, patches, latent_width, shared)
        fused32 = temporary.first_block(expanded32, latent32)
        reference32 = functional.relu(linear_output32) + expanded32.flatten(-2)
        difference = (fused32 - reference32).abs()
        return {
            "float64_identity_pass": True,
            "float64_max_difference": float((fused64 - reference64).abs().max().item()),
            "float32_max_hidden_difference": float(difference.max().item()),
            "float32_mean_hidden_difference": float(difference.mean().item()),
            "float32_hidden_allclose": bool(torch.allclose(fused32, reference32, rtol=1e-5, atol=1e-6)),
            "hidden_comparison_is_not_final_score_gate": True,
        }


def apply_fusion(runtime: FrozenRuntime, probes=None):
    if runtime.training:
        raise RuntimeError("Put the fixed runtime in eval mode before fusion.")
    core = runtime.core
    if isinstance(core.head_f1, FusedHead) or isinstance(core.head_f2, FusedHead):
        raise RuntimeError("Weights have already been transformed.")
    expansion = core.frequency_transformer.mlp_head
    reports = {}
    for name, projection_name in (("head_f1", "get_r"), ("head_f2", "get_i")):
        head = getattr(core, name)
        projection = getattr(core, projection_name)
        on_gpu = head.linear1.weight.device.type == "cuda"
        if on_gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        weight, bias, patches, latent = compose_weights(head, expansion, projection)
        replacement = FusedHead(head, weight, bias, patches, latent, runtime.latent)
        if on_gpu:
            torch.cuda.synchronize()
        reports[name] = {
            "composition_seconds": time.perf_counter() - started,
            "composition_peak_allocated_bytes": torch.cuda.max_memory_allocated() if on_gpu else None,
            "fused_weight_shape": list(replacement.weight.shape),
        }
        if probes is not None:
            reports[name].update(audit_actual_block(
                head, expansion, projection, weight, bias, patches, latent, probes[name]
            ))
        setattr(core, name, replacement)
    runtime.enable_capture()
    return reports
