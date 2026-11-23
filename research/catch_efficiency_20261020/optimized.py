"""Isolated inference-only alternatives; the pinned vendor remains unchanged."""

from pathlib import Path
import sys

import torch
import torch.nn.functional as functional
from einops import rearrange

VENDOR = Path(__file__).resolve().parent / "vendor" / "CATCH"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from ts_benchmark.baselines.catch.utils.fre_rec_loss import (
    frequency_criterion as OriginalCriterion,
)


class AggregationCriterion(OriginalCriterion):
    def __init__(self, configs, mode: str):
        if mode not in ("device", "fold"):
            raise ValueError(f"Unknown aggregation mode: {mode}")
        super().__init__(configs)
        self.mode = mode

    def forward(self, outputs, batch_y):
        if outputs.dtype != torch.float32 or batch_y.dtype != torch.float32:
            raise TypeError("This comparison supports the original float32 path.")
        if outputs.shape != batch_y.shape or outputs.shape[1] != self.win_size:
            raise ValueError("Inputs must match the configured window and each other.")

        output_patch = outputs.unfold(1, self.patch_size, self.patch_stride)
        b, n, c, _ = output_patch.shape
        output_patch = rearrange(output_patch, "b n c p -> (b n) p c")
        y_patch = batch_y.unfold(1, self.patch_size, self.patch_stride)
        y_patch = rearrange(y_patch, "b n c p -> (b n) p c")
        patch_loss = self.metric(output_patch, y_patch).reshape(b, n, c)
        covered = self.win_size - self.padding_length

        if self.mode == "device":
            repeated = patch_loss.unsqueeze(2).repeat(1, 1, self.patch_size, 1)
            positions = (
                torch.arange(n, device=patch_loss.device)[:, None] * self.patch_stride
                + torch.arange(self.patch_size, device=patch_loss.device)[None, :]
            )
            indices = positions[None, :, :, None].repeat(b, 1, 1, c)
            dense = torch.zeros(
                (b, n, covered, c), device=patch_loss.device, dtype=torch.float32
            )
            dense.scatter_(2, indices, repeated)
            main_loss = dense.sum(1) / torch.count_nonzero(dense, dim=1)
        else:
            columns = (
                patch_loss.transpose(1, 2)
                .unsqueeze(2)
                .expand(b, c, self.patch_size, n)
                .reshape(b, c * self.patch_size, n)
            )
            sums = functional.fold(
                columns,
                output_size=(1, covered),
                kernel_size=(1, self.patch_size),
                stride=(1, self.patch_stride),
            )
            # The original excludes zero contributions, not just uncovered positions.
            valid = (
                (patch_loss != 0)
                .to(patch_loss.dtype)
                .transpose(1, 2)
                .unsqueeze(2)
                .expand(b, c, self.patch_size, n)
                .reshape(b, c * self.patch_size, n)
            )
            counts = functional.fold(
                valid,
                output_size=(1, covered),
                kernel_size=(1, self.patch_size),
                stride=(1, self.patch_stride),
            )
            main_loss = (sums / counts).squeeze(2).transpose(1, 2)

        if self.padding_length:
            padding_loss = self.metric(
                outputs[:, -self.padding_length :, :],
                batch_y[:, -self.padding_length :, :],
            )
            return torch.cat(
                [main_loss, padding_loss.repeat(1, self.padding_length, 1)], dim=1
            )
        return main_loss
