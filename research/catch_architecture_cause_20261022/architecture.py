"""Two isolated inference changes; original source and weights stay untouched."""

from contextlib import contextmanager
from types import MethodType

import numpy as np
import torch


def point_mean(matrix, starts=None):
    """Fold full stride-one contexts back to their physical point indices."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite nonempty window-score matrix.")
    count, width = matrix.shape
    if starts is not None:
        starts = np.asarray(starts)
        if starts.shape != (count,) or not np.array_equal(np.sort(starts), np.arange(count)):
            raise ValueError("Window starts must cover each stride-one context exactly once.")
        matrix = matrix[np.argsort(starts)]
    total, coverage = np.zeros(count + width - 1), np.zeros(count + width - 1)
    for offset in range(width):
        total[offset:offset + count] += matrix[:, offset]
        coverage[offset:offset + count] += 1
    return total / coverage


def isolated_forward(self, x, attn_mask=None):
    if self.training:
        raise RuntimeError("This exact-mask intervention is frozen-inference only.")
    batch, channels, _ = x.shape
    def heads(projection):
        return projection(x).reshape(batch, channels, self.heads, self.dim_head).transpose(1, 2)
    q, k, v = heads(self.to_q), heads(self.to_k), heads(self.to_v)
    scores = torch.einsum("bhid,bhjd->bhij", q, k)
    norm_matrix = torch.einsum(
        "bhid,bhjd->bhij", torch.norm(q, dim=-1, keepdim=True),
        torch.norm(k, dim=-1, keepdim=True),
    )
    loss = None
    logits = scores * (1 / self.d_k)
    if attn_mask is not None:
        allowed = attn_mask.bool().unsqueeze(1)
        if not allowed.any(-1).all():
            raise ValueError("Exact masking requires an allowed channel in every row.")
        logits = logits.masked_fill(~allowed, -torch.inf)
        loss = self.dynamicalContranstiveLoss(scores, attn_mask, norm_matrix)
    attention = self.attend(logits)
    out = torch.einsum("bhij,bhjd->bhid", attention, v)
    out = out.transpose(1, 2).reshape(batch, channels, -1)
    return self.to_out(out), attention, loss


@contextmanager
def exact_isolation(model, enabled):
    previous = []
    if enabled:
        for module in model.modules():
            if module.__class__.__name__ == "c_Attention":
                previous.append((module, module.forward))
                module.forward = MethodType(isolated_forward, module)
        if not previous:
            raise ValueError("No CATCH attention modules found.")
    try:
        yield
    finally:
        for module, forward in previous:
            module.forward = forward
