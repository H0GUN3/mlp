"""Executable counterexamples and identities, not detection-performance claims."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
EFF = ROOT.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(EFF))
from optimized import OriginalCriterion


def phase_gradient(residual):
    transformed = torch.fft.fft(residual, dim=-1)
    magnitude = transformed.abs()
    denominator = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude))
    phase = transformed / denominator
    gradient = torch.fft.ifft(phase, dim=-1).real
    return magnitude.mean(-1), gradient


def main():
    torch.manual_seed(7)
    result = {"scope": "mathematical/software probes only", "new_training_runs": 0}
    errors, negative = [], 0
    for width in (16, 32):
        residual = torch.randn(16, width, dtype=torch.float64, requires_grad=True)
        cost, gradient = phase_gradient(residual)
        actual_gradient = torch.autograd.grad(cost.sum(), residual)[0]
        torch.testing.assert_close(gradient, actual_gradient, rtol=1e-11, atol=1e-12)
        attribution = residual.detach() * gradient.detach()
        torch.testing.assert_close(attribution.sum(-1), cost.detach(), rtol=1e-11, atol=1e-12)
        errors.append(float((attribution.sum(-1) - cost.detach()).abs().max()))
        negative += int((attribution < 0).sum())
    result["spectral_euler_identity"] = {"max_errors": errors, "negative_local_contributions": negative}
    def positive_allocation(residual):
        cost, gradient = phase_gradient(residual)
        positive = (residual * gradient).clamp_min(0)
        return residual.shape[-1] * cost.unsqueeze(-1) * positive / positive.sum(-1, keepdim=True)
    constant = torch.ones(32, dtype=torch.float64)
    perturbed = constant.clone()
    perturbed[7] += 1e-7
    uniform = positive_allocation(constant)
    concentrated = positive_allocation(perturbed)
    torch.testing.assert_close(uniform, torch.ones_like(uniform))
    assert float(concentrated[7] / concentrated.sum()) > .99
    result["phase_allocation_stability_falsifier"] = {
        "input_perturbation": 1e-7, "unperturbed_max_allocation": float(uniform.max()),
        "perturbed_max_allocation": float(concentrated.max()),
        "perturbed_peak_share": float(concentrated[7] / concentrated.sum()),
        "verdict": "Reject an unqualified stability claim; do not select this allocation on conservation alone.",
    }

    width = 32
    cfg = SimpleNamespace(auxi_mode="fft", auxi_type="complex", auxi_loss="MAE",
                          module_first=True, mask=False, inference_patch_size=width,
                          inference_patch_stride=1, seq_len=192)
    criterion = OriginalCriterion(cfg)
    impulse = torch.zeros(1, 192, 1)
    impulse[0, 96, 0] = 1
    score = criterion(impulse, torch.zeros_like(impulse)).flatten()
    support = torch.isfinite(score) & (score > 0)
    assert int(support.sum()) == 2 * width - 1
    torch.testing.assert_close(score[support], torch.ones_like(score[support]))
    near_zero = criterion(impulse + 1e-5, torch.zeros_like(impulse)).flatten()
    assert torch.isfinite(near_zero).all()
    result["uniform_spectral_broadcast"] = {
        "impulse_nonzero_points": 1, "positive_score_points": int(support.sum()),
        "nan_points_with_exact_zero_background": int(torch.isnan(score).sum()),
        "neighbor_score_exact_zero_background": float(score[97]),
        "neighbor_score_small_background": float(near_zero[97]),
        "support_start_end": [int(support.nonzero().min()), int(support.nonzero().max())],
    }

    head_dim = 32
    mask = torch.eye(2, dtype=torch.float64)
    logits = torch.zeros(2, 2, dtype=torch.float64)
    native = torch.softmax((logits * mask + (1 - mask) * -math.log(1e10)) / math.sqrt(head_dim), dim=-1)
    strict = torch.softmax(logits.masked_fill(mask == 0, float("-inf")), dim=-1)
    value = torch.tensor([[0.], [10.]], dtype=torch.float64)
    assert float((native @ value)[0]) > 0 and float((strict @ value)[0]) == 0
    result["masked_channel_influence_counterexample"] = {
        "head_dim": head_dim, "blocked_attention_mass": float(native[0, 1]),
        "output_from_blocked_value": float((native @ value)[0]),
        "strict_mask_output": float((strict @ value)[0]),
    }
    probability = torch.tensor([.1, .2, .5, .8, .9], dtype=torch.float64)
    log_odds = torch.log(probability / (1 - probability))
    effective = torch.softmax(torch.stack([log_odds, -log_odds], -1), -1)[:, 0]
    expected = probability.square() / (probability.square() + (1 - probability).square())
    torch.testing.assert_close(effective, expected)
    result["sampling_probability_mapping"] = {
        "p": probability.tolist(), "effective_probability": effective.tolist(),
        "scope": "Equivalent to doubled free logits; not itself a proven accuracy defect.",
    }

    x = torch.randn(3, 192, 2, dtype=torch.float64)
    shift = torch.tensor([3., -2.], dtype=torch.float64)
    def reconstruct(values):
        mean = values.mean(1, keepdim=True)
        std = torch.sqrt(values.var(1, unbiased=False, keepdim=True) + 1e-5)
        return torch.tanh((values - mean) / std) * std + mean
    residual = x - reconstruct(x)
    shifted_residual = x + shift - reconstruct(x + shift)
    torch.testing.assert_close(residual, shifted_residual, rtol=1e-11, atol=1e-12)
    result["instance_statistic_shift_identity"] = {
        "max_residual_difference": float((residual - shifted_residual).abs().max()),
        "scope": "Generic mathematical toy; trained-model and natural-error relevance still required.",
    }
    with (ROOT / "MATH_PROBES.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("MATH_PROBES_PASS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
