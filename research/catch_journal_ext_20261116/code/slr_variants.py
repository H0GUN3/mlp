"""SLR-I complements F and A1 (PROTOCOL.md slr-exec 3): python slr_variants.py <dataset> <seed>.

One pass over SLR-I's teacher pairs collects per-channel statistics; F = shared ridge with channel weight
w_c = mean RevIN window variance, A1 = own ridge for channels with more than two distinct fit-part values plus the
saved SLR-I head for the rest. Writes slrf.pt, slra1.pt, FIT_slr_variants.json next to the saved original.
"""

import sys
import time

import torch

from gate import (FIT_MASK_SEEDS, FIT_WINDOWS, VALIDATION_MASK_SEED, VALIDATION_WINDOWS, load_unit, save_json,
                  train_val_split, window_starts)
from stage2 import QVCATCH, input_target_batches, load_original
from ts_benchmark.baselines.catch.layers.RevIN import RevIN


class A1CATCH(torch.nn.Module):
    def __init__(self, config, continuous):
        super().__init__()
        length = config.seq_len
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.decoder = torch.nn.Linear(length, length)
        self.register_buffer("continuous", torch.as_tensor(list(continuous), dtype=torch.long))
        self.own_weight = torch.nn.Parameter(torch.zeros(len(continuous), length, length))
        self.own_bias = torch.nn.Parameter(torch.zeros(len(continuous), length))

    def forward(self, values):
        normalized = self.revin_layer(values, "norm").transpose(1, 2)
        out = self.decoder(normalized)
        if len(self.continuous):
            own = torch.einsum("bki,koi->bko", normalized[:, self.continuous], self.own_weight) + self.own_bias
            out = out.index_copy(1, self.continuous, own)
        return self.revin_layer(out.transpose(1, 2), "denorm"), None, None


def ridge(gram_raw, cross_raw, sum_x, sum_y, count):
    mean_x, mean_y = sum_x / count, sum_y / count
    gram = gram_raw - count * torch.outer(mean_x, mean_x)
    cross = cross_raw - count * torch.outer(mean_x, mean_y)
    lam = max(float(torch.trace(gram) / len(gram)), 1e-12) * 1e-4
    weight = torch.linalg.solve(gram + lam * torch.eye(len(gram), dtype=gram.dtype, device=gram.device), cross)
    return weight, mean_y - mean_x @ weight, lam


def main(name, seed):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    for path in (folder / "slrf.pt", folder / "slra1.pt", folder / "FIT_slr_variants.json"):
        if path.exists():
            raise FileExistsError(path)
    config = learner.config
    length = config.seq_len
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    channels = fit_values.shape[1]
    distinct = fit_part.nunique().to_numpy()
    continuous = [int(c) for c in range(channels) if distinct[c] > 2]

    torch.cuda.synchronize()
    began = time.perf_counter()
    zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)
    sx, sy, xx, xy, variance, n = zeros(channels, length), zeros(channels, length), zeros(channels, length, length), \
        zeros(channels, length, length), zeros(channels), 0
    starts = window_starts(len(fit_values), length, FIT_WINDOWS)
    for mask_seed in FIT_MASK_SEEDS:
        for _, x, y, _ in input_target_batches(core, fit_values, starts, mask_seed, length, device):
            x, y = x.double(), y.double()
            variance += (core.revin_layer.stdev.squeeze(1).double() ** 2).sum(0)
            sx += x.sum(0)
            sy += y.sum(0)
            xx += torch.einsum("bci,bcj->cij", x, x)
            xy += torch.einsum("bci,bcj->cij", x, y)
            n += x.shape[0]
    collect_seconds = time.perf_counter() - began

    def shared(weights):
        w = weights[:, None]
        return ridge((w[..., None] * xx).sum(0), (w[..., None] * xy).sum(0), (w * sx).sum(0), (w * sy).sum(0),
                     float(weights.sum()) * n)

    began = time.perf_counter()
    channel_weight = variance / n
    f_weight, f_bias, f_lam = shared(channel_weight)
    f_seconds = time.perf_counter() - began
    slri_weight, slri_bias, _ = shared(torch.ones(channels, dtype=torch.float64, device=device))
    saved_qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    qv_weight = saved_qv["decoder.weight"].double().to(device).T
    slri_refit_rel_diff = float((slri_weight - qv_weight).abs().max() / qv_weight.abs().max())
    began = time.perf_counter()
    own = [ridge(xx[c], xy[c], sx[c], sy[c], n) for c in continuous]
    a1_seconds = time.perf_counter() - began

    f_model = QVCATCH(config)
    f_model.revin_layer.load_state_dict(core.revin_layer.state_dict())
    with torch.no_grad():
        f_model.decoder.weight.copy_(f_weight.T.float())
        f_model.decoder.bias.copy_(f_bias.float())
    a1_model = A1CATCH(config, continuous)
    a1_model.revin_layer.load_state_dict(core.revin_layer.state_dict())
    with torch.no_grad():
        a1_model.decoder.weight.copy_(saved_qv["decoder.weight"])
        a1_model.decoder.bias.copy_(saved_qv["decoder.bias"])
        for k, (w, b, _) in enumerate(own):
            a1_model.own_weight[k].copy_(w.T.float())
            a1_model.own_bias[k].copy_(b.float())
    slri_model = QVCATCH(config)
    slri_model.load_state_dict(saved_qv)
    models = {"slri": slri_model.to(device).eval(), "slrf": f_model.to(device).eval(),
              "slra1": a1_model.to(device).eval()}

    squared = {k: zeros(channels) for k in models}
    count = 0
    vstarts = window_starts(len(valid_values), length, VALIDATION_WINDOWS)
    for batch, _, y, _ in input_target_batches(core, valid_values, vstarts, VALIDATION_MASK_SEED, length, device):
        stdev, mean = core.revin_layer.stdev.clone(), core.revin_layer.mean.clone()
        teacher = (y.transpose(1, 2) * stdev + mean).double()
        for key, model in models.items():
            with torch.inference_mode():
                squared[key] += ((model(batch)[0].double() - teacher) ** 2).sum((0, 1))
        count += batch.shape[0] * length
    validation = {k: {"score_space_mse": float(v.sum() / (count * channels)),
                      "score_space_mse_continuous": float(v[continuous].sum() / (count * max(len(continuous), 1)))}
                  for k, v in squared.items()}

    torch.save({"state_dict": {k: v.cpu() for k, v in f_model.state_dict().items()}}, folder / "slrf.pt")
    torch.save({"state_dict": {k: v.cpu() for k, v in a1_model.state_dict().items()}, "continuous": continuous},
               folder / "slra1.pt")
    record = {"dataset": name, "seed": seed, "channels": int(channels), "pairs_windows": n,
              "distinct_values_fit_part": [int(d) for d in distinct], "continuous_channels": continuous,
              "channel_weight_f": [float(v) for v in channel_weight], "lambda_f": f_lam,
              "lambda_a1": [float(o[2]) for o in own], "slri_refit_rel_diff_to_qv_pt": slri_refit_rel_diff,
              "fit_seconds": {"collect": collect_seconds, "f_solve": f_seconds, "a1_solve": a1_seconds},
              "parameters": {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
              "validation_score_space_mse": validation}
    if slri_refit_rel_diff > 1e-4:
        raise AssertionError(f"Per-channel statistics do not reproduce SLR-I: {slri_refit_rel_diff}")
    save_json(folder / "FIT_slr_variants.json", record)
    print("SLR_VARIANTS_PASS", name, seed, "continuous", continuous, "refit_diff", slri_refit_rel_diff,
          "params", record["parameters"], "valid", validation, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
