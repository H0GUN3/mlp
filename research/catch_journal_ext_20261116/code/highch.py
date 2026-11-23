"""High-channel comparison and Linear channel variants (PROTOCOL.md, "고채널 비교와 Linear 채널 변형 (2026-11-19)").

python highch.py fit <dataset> <seed>
    One pass over the same fit windows / mask seeds (17100-17102) as gate.fit_linear collects per-channel sums of
    (z = frozen CATCH features, x = RevIN-normalized input window, y = teacher normalized reconstruction).
    Arms written: lindelta.pt (Linear-delta, mu chosen on validation teacher-approximation MSE) and linperch.pt
    (Linear-perch). Diagnostics (per-channel validation R^2 of x->y and z->y ridges) go to FIT_highch.json.
python highch.py outputs <dataset> <seed>
    Sanity: compare the saved-original re-run outputs (original_outputs.npz, written by measure.py) with the
    outputs saved by the earlier F2 run (F2_original_outputs.npz). Prints HIGHCH_OUTPUTS_MATCH True/False.

Rules (fixed before results):
- lambda: Linear rule on the pooled (all channels) centered feature Gram: max(mean diag, 1e-12) * 1e-4.
- Linear-delta: W_c = W + D_c, minimize sum_c ||Y_c - Z_c W_c - 1 b_c'||^2 + lambda ||W||^2 + mu sum_c ||D_c||^2,
  biases b_c per channel and unpenalized (Linear: bias unpenalized; protocol: per-channel bias correction allowed).
  mu = lambda * {1e-2, 1e-1, 1, 10, 100}, chosen by validation (last 20% of train, 5000 windows, mask seed 17110,
  same as gate.fidelity) normalized teacher-approximation MSE. No labels.
- Linear-perch: independent ridge per channel, lambda_c by the same rule on channel c's own centered Gram.
Existing files are never overwritten.
"""

import json
import sys
import time

import numpy as np
import torch

from gate import (FIT_MASK_SEEDS, FIT_WINDOWS, ROOT, VALIDATION_MASK_SEED, VALIDATION_WINDOWS, LinearCATCH,
                  load_unit, save_json, train_val_split, window_starts)
from stage2 import load_original

MU_FACTORS = (1e-2, 1e-1, 1.0, 10.0, 100.0)


class ChannelDecoder(torch.nn.Module):
    """Per-channel linear head: (B, C, D) -> (B, C, L) with weight (C, L, D), bias (C, L)."""

    def __init__(self, channels, width, seq_len):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(channels, seq_len, width))
        self.bias = torch.nn.Parameter(torch.zeros(channels, seq_len))

    def forward(self, hidden):
        return torch.einsum("bcd,cld->bcl", hidden, self.weight) + self.bias


class ChannelLinearCATCH(LinearCATCH):
    def __init__(self, config, channels, latent_width):
        super().__init__(config, latent_width)
        self.decoder = ChannelDecoder(channels, latent_width, config.seq_len)


def build_channel(core, config, weight, bias):
    model = ChannelLinearCATCH(config, weight.shape[0], weight.shape[2])
    model.revin_layer.load_state_dict(core.revin_layer.state_dict())
    model.mask_generator.load_state_dict(core.mask_generator.state_dict())
    model.embedding.load_state_dict(core.frequency_transformer.to_patch_embedding.state_dict())
    model.transformer.load_state_dict(core.frequency_transformer.transformer.state_dict())
    with torch.no_grad():
        model.decoder.weight.copy_(weight)
        model.decoder.bias.copy_(bias)
    return model


def triples(core, values, starts, seed, width, device):
    """Yield (batch, z, x, y, teacher_output, stdev, mean); z/x/y are (batch, C, dim). Same hooks as gate.py."""
    cap = {}

    def latent_hook(_m, args):
        h = args[0].detach()
        patches = h.shape[0] // cap["b"]
        cap["z"] = h.reshape(cap["b"], patches, values.shape[1], -1).permute(0, 2, 1, 3).flatten(-2)

    def norm_hook(_m, args, output):
        if args[1] == "norm":
            cap["x"] = output.detach().transpose(1, 2)

    def denorm_hook(_m, args):
        if args[1] == "denorm":
            cap["y"] = args[0].detach().transpose(1, 2)

    handles = [core.frequency_transformer.mlp_head.register_forward_pre_hook(latent_hook),
               core.revin_layer.register_forward_hook(norm_hook),
               core.revin_layer.register_forward_pre_hook(denorm_hook)]
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    try:
        with torch.inference_mode():
            for begin in range(0, len(starts), 128):
                chunk = starts[begin:begin + 128]
                batch = torch.stack([tensor[i:i + width] for i in chunk])
                cap["b"] = len(chunk)
                output = core(batch)[0]
                yield (batch, cap["z"], cap["x"], cap["y"], output,
                       core.revin_layer.stdev.clone(), core.revin_layer.mean.clone())
    finally:
        for h in handles:
            h.remove()


def lam_rule(gram):
    return max(float(torch.diagonal(gram).mean()), 1e-12) * 1e-4


def centered(s):
    """Per-channel centered Gram/cross from raw sums (n windows per channel)."""
    n = s["n"]
    mz, mx, my = s["sz"] / n, s["sx"] / n, s["sy"] / n
    return {"n": n, "mz": mz, "mx": mx, "my": my,
            "gz": s["zz"] - n * torch.einsum("ci,cj->cij", mz, mz),
            "cz": s["zy"] - n * torch.einsum("ci,cj->cij", mz, my),
            "gx": s["xx"] - n * torch.einsum("ci,cj->cij", mx, mx),
            "cx": s["xy"] - n * torch.einsum("ci,cj->cij", mx, my)}


def pooled(s, a, b, ab, aa):
    """Shared (all channels pooled) centered Gram and cross for predictor a and target b."""
    n = s["n"] * s[a].shape[0]
    ma, mb = s[a].sum(0) / n, s[b].sum(0) / n
    return (s[aa].sum(0) - n * torch.outer(ma, ma), s[ab].sum(0) - n * torch.outer(ma, mb), ma, mb)


def per_channel_ridge(gram, cross, mean_p, mean_t):
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    lams = [lam_rule(g) for g in gram]
    w = torch.stack([torch.linalg.solve(g + lam * eye, c) for g, c, lam in zip(gram, cross, lams)])  # (C, P, L)
    b = mean_t - torch.einsum("cp,cpl->cl", mean_p, w)
    return w, b, lams


def delta_fit(gz, cz, lam, mu):
    """Closed form of sum_c ||Y_c - Z_c (W + D_c)||^2 + lam||W||^2 + mu sum_c ||D_c||^2 on centered data.

    dD_c: G_c(W+D_c) - C_c + mu D_c = 0  ->  D_c = (G_c + mu I)^-1 (C_c - G_c W)
    dW:   sum_c (G_c(W+D_c) - C_c) + lam W = 0  ->  lam W = mu sum_c D_c
    ->    (lam I + mu sum_c (G_c + mu I)^-1 G_c) W = mu sum_c (G_c + mu I)^-1 C_c
    """
    eye = torch.eye(gz.shape[-1], dtype=gz.dtype, device=gz.device)
    lhs, rhs, solved = lam * eye, torch.zeros_like(cz[0]), []
    for g, c in zip(gz, cz):
        ag, ac = torch.linalg.solve(g + mu * eye, torch.cat([g, c], 1)).split([g.shape[1], c.shape[1]], 1)
        lhs, rhs = lhs + mu * ag, rhs + mu * ac
        solved.append((ag, ac))
    w = torch.linalg.solve(lhs, rhs)
    wc = torch.stack([w + (ac - ag @ w) for ag, ac in solved])  # D_c = A_c C_c - A_c G_c W
    # stationarity residuals (relative), recorded as a consistency check
    res_d = torch.einsum("cij,cjl->cil", gz, wc) - cz + mu * (wc - w)
    res_w = (torch.einsum("cij,cjl->cil", gz, wc) - cz).sum(0) + lam * w
    scale = float(cz.norm())
    return wc, {"stationarity_delta_rel": float(res_d.norm()) / scale, "stationarity_w_rel": float(res_w.norm()) / scale}


def accumulate(core, values, config, device):
    starts = window_starts(len(values), config.seq_len, FIT_WINDOWS)
    s = None
    for mask_seed in FIT_MASK_SEEDS:
        for _, z, x, y, _, _, _ in triples(core, values, starts, mask_seed, config.seq_len, device):
            z, x, y = z.double(), x.double(), y.double()
            part = {"sz": z.sum(0), "sx": x.sum(0), "sy": y.sum(0),
                    "zz": torch.einsum("bci,bcj->cij", z, z), "zy": torch.einsum("bci,bcj->cij", z, y),
                    "xx": torch.einsum("bci,bcj->cij", x, x), "xy": torch.einsum("bci,bcj->cij", x, y)}
            if s is None:
                s = {**part, "n": z.shape[0]}
            else:
                for key, value in part.items():
                    s[key] += value
                s["n"] += z.shape[0]
    return s, int(len(starts))


def fit(name, seed):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    targets = [folder / f for f in ("lindelta.pt", "linperch.pt", "FIT_highch.json")]
    for path in targets:
        if path.exists():
            raise FileExistsError(path)
    config = learner.config
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)

    torch.cuda.synchronize()
    began = time.perf_counter()
    s, windows_per_mask = accumulate(core, fit_values, config, device)
    torch.cuda.synchronize()
    collect_seconds = time.perf_counter() - began
    c = centered(s)
    channels, width = s["sz"].shape

    # Linear rule lambda on the pooled feature Gram (identical to gate.fit_linear's ridge) + shared fits
    gz_all, cz_all, mz_all, my_all = pooled(s, "sz", "sy", "zy", "zz")
    lam = lam_rule(gz_all)
    eye_z = torch.eye(width, dtype=torch.float64, device=device)
    w_shared = torch.linalg.solve(gz_all + lam * eye_z, cz_all)
    b_shared = my_all - mz_all @ w_shared
    gx_all, cx_all, mx_all, myx_all = pooled(s, "sx", "sy", "xy", "xx")
    eye_x = torch.eye(gx_all.shape[0], dtype=torch.float64, device=device)
    wx_shared = torch.linalg.solve(gx_all + lam_rule(gx_all) * eye_x, cx_all)
    bx_shared = myx_all - mx_all @ wx_shared
    linear_pt = folder / "linear.pt"
    linear_check = None
    if linear_pt.exists():
        saved = torch.load(linear_pt, map_location="cpu", weights_only=False)["state_dict"]["decoder.weight"]
        linear_check = float((w_shared.T.float().cpu() - saved).norm() / saved.norm())

    # Linear-perch and per-channel x ridge
    timing = {}
    t0 = time.perf_counter()
    w_perch, b_perch, lam_perch = per_channel_ridge(c["gz"], c["cz"], c["mz"], c["my"])
    torch.cuda.synchronize()
    timing["perch_solve_seconds"] = time.perf_counter() - t0
    wx_perch, bx_perch, _ = per_channel_ridge(c["gx"], c["cx"], c["mx"], c["my"])

    # Linear-delta for each mu
    deltas = {}
    for factor in MU_FACTORS:
        t0 = time.perf_counter()
        wc, info = delta_fit(c["gz"], c["cz"], lam, lam * factor)
        bc = c["my"] - torch.einsum("cp,cpl->cl", c["mz"], wc)
        torch.cuda.synchronize()
        info["solve_seconds"] = time.perf_counter() - t0
        deltas[factor] = (wc, bc, info)

    # validation pass (same windows / mask seed as gate.fidelity)
    vstarts = window_starts(len(valid_values), config.seq_len, VALIDATION_WINDOWS)
    zero = lambda: torch.zeros(channels, dtype=torch.float64, device=device)  # noqa: E731
    sse = {k: zero() for k in ["linear", "perch", "x_shared", "x_perch", *[f"delta_{f:g}" for f in MU_FACTORS]]}
    ysum, ysq, cnt = zero(), zero(), 0
    for _, z, x, y, _, _, _ in triples(core, valid_values, vstarts, VALIDATION_MASK_SEED, config.seq_len, device):
        z, x, y = z.double(), x.double(), y.double()
        preds = {"linear": z @ w_shared + b_shared,
                 "perch": torch.einsum("bcp,cpl->bcl", z, w_perch) + b_perch,
                 "x_shared": x @ wx_shared + bx_shared,
                 "x_perch": torch.einsum("bcp,cpl->bcl", x, wx_perch) + bx_perch}
        for factor, (wc, bc, _) in deltas.items():
            preds[f"delta_{factor:g}"] = torch.einsum("bcp,cpl->bcl", z, wc) + bc
        for key, pred in preds.items():
            sse[key] += ((pred - y) ** 2).sum((0, 2))
        ysum += y.sum((0, 2))
        ysq += (y ** 2).sum((0, 2))
        cnt += y.shape[0] * y.shape[2]
    sst = ysq - ysum ** 2 / cnt
    validation = {}
    for key, value in sse.items():
        r2 = [None if float(t) <= 0 else 1 - float(e) / float(t) for e, t in zip(value, sst)]
        validation[key] = {"normalized_mse": float(value.sum()) / (cnt * channels), "per_channel_r2": r2}
    mse = {factor: validation[f"delta_{factor:g}"]["normalized_mse"] for factor in MU_FACTORS}
    chosen = min(MU_FACTORS, key=lambda f: mse[f])
    w_delta, b_delta, delta_info = deltas[chosen]

    # save arms and verify the built models reproduce the fitted heads on frozen features
    arms = {"lindelta": (w_delta, b_delta), "linperch": (w_perch, b_perch)}
    check = {}
    cstarts = window_starts(len(valid_values), config.seq_len, 16)[:16]
    batch, z, _, _, _, stdev, mean = next(iter(triples(core, valid_values, cstarts, 17200, config.seq_len, device)))
    for arm, (w, b) in arms.items():
        model = build_channel(core, config, w.transpose(1, 2).float(), b.float()).to(device).eval()
        torch.manual_seed(17200)
        with torch.inference_mode():
            out = model(batch)[0]
        expected = (torch.einsum("bcp,cpl->bcl", z.double(), w) + b).float().transpose(1, 2) * stdev + mean
        check[arm] = float((out - expected).abs().max() / expected.abs().max())
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "channels": int(channels), "latent_width": int(width)}, folder / f"{arm}.pt")
        check[f"{arm}_parameters"] = sum(p.numel() for p in model.parameters())
        del model
    if max(check["lindelta"], check["linperch"]) > 1e-4:
        raise AssertionError(f"Built channel heads disagree with fitted heads: {check}")

    def summary(r2):
        v = np.array([np.nan if x is None else x for x in r2], dtype=float)
        ok = v[np.isfinite(v)]
        return {"min": float(ok.min()), "median": float(np.median(ok)), "max": float(ok.max()),
                "below_0_98": int((ok < 0.98).sum()), "defined": int(len(ok)), "undefined": int((~np.isfinite(v)).sum())}

    record = {"dataset": name, "seed": seed, "channels": int(channels), "latent_width": int(width),
              "windows_per_mask": windows_per_mask, "rows_per_channel": int(s["n"]), "collect_seconds": collect_seconds,
              "lambda": lam, "lambda_perch": lam_perch, "mu_factors": list(MU_FACTORS),
              "validation_mse_by_mu_factor": {f"{f:g}": mse[f] for f in MU_FACTORS},
              "chosen_mu_factor": chosen, "chosen_mu": lam * chosen, "delta_info": delta_info,
              "delta_info_all": {f"{f:g}": deltas[f][2] for f in MU_FACTORS}, "timing": timing,
              "fit_seconds_lindelta": collect_seconds + delta_info["solve_seconds"],
              "fit_seconds_linperch": collect_seconds + timing["perch_solve_seconds"],
              "shared_linear_rel_diff_to_linear_pt": linear_check, "build_check": check,
              "validation": validation,
              "diagnostic_r2_summary": {
                  "x_to_y_perch": summary(validation["x_perch"]["per_channel_r2"]),
                  "z_to_y_perch": summary(validation["perch"]["per_channel_r2"]),
                  "x_to_y_shared": summary(validation["x_shared"]["per_channel_r2"]),
                  "z_to_y_shared": summary(validation["linear"]["per_channel_r2"])},
              "validation_windows": int(len(vstarts))}
    save_json(folder / "FIT_highch.json", record)
    print("HIGHCH_FIT_PASS", name, seed, json.dumps({k: record[k] for k in (
        "lambda", "chosen_mu_factor", "validation_mse_by_mu_factor", "shared_linear_rel_diff_to_linear_pt",
        "build_check", "diagnostic_r2_summary")}), json.dumps({k: v["normalized_mse"] for k, v in validation.items()}),
        flush=True)


def linear(name, seed):
    """Shared Linear with exactly f2b.py's fit (gate.fit_linear), but without its one-off test scoring: SMD's official
    detect_label holds ~21 GB of window labels in host memory, so test scoring is left to measure.py alone."""
    from gate import assert_same_features, build_linear, fidelity, fit_linear
    torch.set_num_threads(1)
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    for path in (folder / "linear.pt", folder / "FIT_linear_highch.json", folder / "F2b_RESULT.json"):
        if path.exists():
            raise FileExistsError(path)
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    torch.cuda.synchronize()
    began = time.perf_counter()
    weight, bias, info = fit_linear(core, fit_values, learner.config, device)
    torch.cuda.synchronize()
    info["fit_seconds"] = time.perf_counter() - began
    model = build_linear(core, learner.config, weight, bias).to(device).eval()
    assert_same_features(core, model, valid_values, learner.config, device)
    info["fidelity"] = fidelity(core, model, valid_values, learner.config, device)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, folder / "linear.pt")
    save_json(folder / "FIT_linear_highch.json", {"dataset": name, "seed": seed, "linear_fit": info,
                                                  "procedure": "gate.fit_linear (same as f2b.py), no test scoring"})
    print("HIGHCH_LINEAR_PASS", name, seed, json.dumps(info), flush=True)


def outputs(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    result = {}
    for arm in ("original", "linear"):
        a, b = folder / f"{arm}_outputs.npz", folder / f"F2_{arm}_outputs.npz"
        if a.exists() and b.exists():
            x, y = np.load(a), np.load(b)
            result[arm] = {"alarms_equal": bool(np.array_equal(x["alarms"], y["alarms"])),
                           "scores_close": bool(np.allclose(x["scores"], y["scores"], rtol=1e-5, atol=1e-6)),
                           "max_abs_score_diff": float(np.max(np.abs(x["scores"] - y["scores"])))}
    ok = all(v["alarms_equal"] and v["scores_close"] for v in result.values()) if result else None
    print("HIGHCH_OUTPUTS", name, seed, json.dumps(result), "HIGHCH_OUTPUTS_MATCH", ok, flush=True)


if __name__ == "__main__":
    {"fit": fit, "linear": linear, "outputs": outputs}[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
