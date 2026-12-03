
import torch
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver, default_per_channel_weight_observer
torch.manual_seed(0)
w = torch.randn(64, 96) * torch.rand(64, 1) * 3
x = torch.randn(4096, 96) * 2 + 0.7
# ours (int8_catch.py)
scale = (w.abs().amax(dim=1) / 127.5).clamp_min(1e-12)
low, high = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
a_scale = max((high - low) / 255.0, 1e-12); a_zero = int(min(max(round(-low / a_scale), 0), 255))
wo = default_per_channel_weight_observer(); wo(w); ws, wz = wo.calculate_qparams()
ao = MinMaxObserver(); ao(x); s, z = ao.calculate_qparams()
print("weight observer:", wo.dtype, wo.qscheme, wo.quant_min, wo.quant_max, "max|scale diff|", float((ws - scale).abs().max()), "zero all 0:", bool((wz == 0).all()))
print("act observer:", ao.dtype, ao.qscheme, ao.quant_min, ao.quant_max, "scale", float(s), a_scale, "zero", int(z), a_zero)
qa = torch.fake_quantize_per_tensor_affine(x, a_scale, a_zero, 0, 255); qb = torch.fake_quantize_per_tensor_affine(x, float(s), int(z), 0, 255)
qw = torch.fake_quantize_per_channel_affine(w, scale, torch.zeros(64, dtype=torch.int32), 0, -128, 127); qw2 = torch.fake_quantize_per_channel_affine(w, ws, wz.to(torch.int32), 0, -128, 127)
print("fake-quant max diff act", float((qa - qb).abs().max()), "weight", float((qw - qw2).abs().max()))
