"""Inference-only elimination of unused auxiliary-loss work."""

from contextlib import contextmanager
import math
from types import MethodType

from shared import c_Attention, torch


def attention_without_aux(self, x, attn_mask=None):
    if self.training:
        raise RuntimeError("Auxiliary-work removal is inference-only.")
    batch, channels, _ = x.shape

    def heads(projection):
        return projection(x).reshape(batch, channels, self.heads, self.dim_head).transpose(1, 2)

    q, k, v = heads(self.to_q), heads(self.to_k), heads(self.to_v)
    scores = torch.einsum("b h i d, b h j d -> b h i j", q, k)
    loss = None
    if attn_mask is not None:
        # Keep the source's finite mask semantics; this is not exact isolation.
        bias = torch.where(attn_mask == 0, -math.log(1e10), 0)
        scores = scores * attn_mask.unsqueeze(1) + bias.unsqueeze(1)
        loss = scores.new_zeros(())
    attention = self.attend(scores * (1 / self.d_k))
    output = torch.einsum("b h i j, b h j d -> b h i d", attention, v)
    output = output.transpose(1, 2).reshape(batch, channels, -1)
    return self.to_out(output), attention, loss


@contextmanager
def without_aux(model):
    saved = []
    for module in model.modules():
        if isinstance(module, c_Attention):
            saved.append((module, module.forward))
            module.forward = MethodType(attention_without_aux, module)
    if not saved:
        raise ValueError("No source attention modules found.")
    try:
        yield
    finally:
        for module, forward in saved:
            module.forward = forward


@contextmanager
def fixed_statistics(revin, mean, std):
    original = revin._get_statistics

    def set_statistics(self, _values):
        self.mean = mean
        self.stdev = std

    revin._get_statistics = MethodType(set_statistics, revin)
    try:
        yield
    finally:
        revin._get_statistics = original
