"""catch-why-msl H2 split + H5: closed-form ridge fits on the saved MSL original only (no training).

python why_msl.py <seed>  -> analysis/why/MSL_H5_s<seed>.json, msl_h5_<variant>_s<seed>_outputs.npz,
                              MSL_s<seed>_<variant>_perchannel.npy, msl_h5_s<seed>_weights.pt

Same fit windows / mask seeds / validation windows / ridge rule as why_fits.py. Row = (window, channel).
Groups: channel 0 (the only continuous channel) vs channels 1-54 (binary or constant), and constant vs non-constant
channel-window (raw window variance 0, so the RevIN-normalized input is exactly 0).
Variants of the teacher approximation on validation:
  linear = z -> y shared (equals linear.pt), qv = x -> y shared (equals qv.pt), zx = [z, x] -> y shared,
  qv_perch = one x -> y ridge per channel, qv_ch0 = own ridge for channel 0 + shared qv for the rest,
  qvmix = saved qvmix.pt (shared temporal + same-time channel mixing).
Also: R^2(x -> z) per group, and how well z or x linearly encodes channel identity (channel-0 indicator) and the
constant-window indicator. qv_perch and qv_ch0 are scored once on test with the official detect_label path
(inference seed 1000+seed), and per-channel errors on the non-overlapping test windows of analysis/score_decomp.py are
saved for the channel/constant gap split (test labels there are post-hoc clues only).
"""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gate import (CATCH_MODULE, FIT_MASK_SEEDS, FIT_WINDOWS, VALIDATION_MASK_SEED, VALIDATION_WINDOWS,  # noqa: E402
                  load_unit, metrics, original, train_val_split, window_starts)
from stage2 import load_original  # noqa: E402
from f2 import QVMixCATCH  # noqa: E402
from why_fits import triples  # noqa: E402
from score_decomp import channel_errors  # noqa: E402
from ts_benchmark.baselines.catch.layers.RevIN import RevIN  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

NAME = "MSL"
GROUPS = ("ch0_nonconst", "ch0_const", "bin_nonconst", "bin_const")


class PerChannelQV(torch.nn.Module):
    """RevIN -> per-channel L x L linear map on the normalized window -> RevIN denorm."""

    def __init__(self, config, weight, bias):
        super().__init__()
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.register_buffer("weight", weight)  # (C, L_out, L_in)
        self.register_buffer("bias", bias)  # (C, L_out)

    def forward(self, values):
        normalized = self.revin_layer(values, "norm").transpose(1, 2)  # (B, C, L)
        out = torch.einsum("bci,coi->bco", normalized, self.weight) + self.bias
        return self.revin_layer(out.transpose(1, 2), "denorm"), None, None


def ridge_from(gram, cross, sx, sy, n):
    mean_x, mean_y = sx / n, sy / n
    g = gram - n * torch.outer(mean_x, mean_x)
    c = cross - n * torch.outer(mean_x, mean_y)
    lam = max(float(torch.diagonal(g).mean()), 1e-12) * 1e-4
    w = torch.linalg.solve(g + lam * torch.eye(len(g), dtype=g.dtype, device=g.device), c)
    return w, mean_y - mean_x @ w


def joint_ridge(stats, pred, target, blocks):
    n, s, g = stats["n"], stats["s"], stats["g"]
    mean = s / n
    gram = g[np.ix_(pred, pred)] - n * torch.outer(mean[pred], mean[pred])
    cross = g[np.ix_(pred, target)] - n * torch.outer(mean[pred], mean[target])
    lam = torch.empty(len(pred), dtype=gram.dtype, device=gram.device)
    offset = 0
    for size in blocks:
        lam[offset:offset + size] = max(float(torch.diagonal(gram)[offset:offset + size].mean()), 1e-12) * 1e-4
        offset += size
    w = torch.linalg.solve(gram + torch.diag(lam), cross)
    return w, mean[target] - mean[pred] @ w


def per_channel_contrib(batch, output, criterion, lam):
    """(B, C) per-channel window score contributions; their channel mean is window_scores()."""
    temporal = (batch - output) ** 2
    frequency = torch.nan_to_num(criterion(batch, output))
    return (temporal + lam * frequency).mean(1)


def main(seed):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    target_json = HERE / f"MSL_H5_s{seed}.json"
    if target_json.exists():
        raise FileExistsError(target_json)
    folder, learner, core = load_original(NAME, seed, device)
    config = learner.config
    L = config.seq_len
    frame, split = load_unit(NAME)
    train, test = frame.iloc[:split], frame.iloc[split:]
    fit_part, valid_part = train_val_split(train.drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    C = fit_values.shape[1]

    # ---- one pass over the fit windows: shared joint Gram + per-channel x/y Grams
    starts = window_starts(len(fit_values), L, FIT_WINDOWS)
    stats = {"n": 0, "s": None, "g": None}
    pc = {"n": 0, "sx": torch.zeros(C, L, dtype=torch.float64, device=device),
          "sy": torch.zeros(C, L, dtype=torch.float64, device=device),
          "xx": torch.zeros(C, L, L, dtype=torch.float64, device=device),
          "xy": torch.zeros(C, L, L, dtype=torch.float64, device=device)}
    ind0 = torch.zeros(C, device=device)
    ind0[0] = 1
    dz = None
    const_fit = 0
    for mask_seed in FIT_MASK_SEEDS:
        for batch, z, x, y, _, _, _ in triples(core, fit_values, starts, mask_seed, L, device):
            dz = z.shape[-1]
            b = z.shape[0]
            const = (batch.var(1, unbiased=False) == 0).float()  # (B, C)
            const_fit += int(const.sum())
            extra = torch.stack([ind0.expand(b, C), const], -1)  # (B, C, 2)
            v = torch.cat([z, x, y, extra], -1).reshape(b * C, -1).double()
            if stats["s"] is None:
                stats["s"], stats["g"] = v.sum(0), v.T @ v
            else:
                stats["s"], stats["g"] = stats["s"] + v.sum(0), stats["g"] + v.T @ v
            stats["n"] += len(v)
            xd, yd = x.double(), y.double()
            pc["sx"] += xd.sum(0)
            pc["sy"] += yd.sum(0)
            pc["xx"] += torch.einsum("bci,bcj->cij", xd, xd)
            pc["xy"] += torch.einsum("bci,bcj->cij", xd, yd)
            pc["n"] += b
    Z, X, Y = np.arange(dz), np.arange(dz, dz + L), np.arange(dz + L, dz + 2 * L)
    I0, IC = np.array([dz + 2 * L]), np.array([dz + 2 * L + 1])
    fits = {"linear": joint_ridge(stats, Z, Y, [dz]), "qv": joint_ridge(stats, X, Y, [L]),
            "zx": joint_ridge(stats, np.concatenate([Z, X]), Y, [dz, L]), "x_to_z": joint_ridge(stats, X, Z, [L]),
            "z_to_ch0": joint_ridge(stats, Z, I0, [dz]), "x_to_ch0": joint_ridge(stats, X, I0, [L]),
            "z_to_const": joint_ridge(stats, Z, IC, [dz]), "x_to_const": joint_ridge(stats, X, IC, [L])}
    perch_w = torch.empty(C, L, L, dtype=torch.float64, device=device)
    perch_b = torch.empty(C, L, dtype=torch.float64, device=device)
    for c in range(C):
        perch_w[c], perch_b[c] = ridge_from(pc["xx"][c], pc["xy"][c], pc["sx"][c], pc["sy"][c], pc["n"])
    ch0_w, ch0_b = fits["qv"][0].unsqueeze(0).repeat(C, 1, 1), fits["qv"][1].unsqueeze(0).repeat(C, 1)
    ch0_w[0], ch0_b[0] = perch_w[0], perch_b[0]

    lin = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
    qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    mix_state = torch.load(folder / "qvmix.pt", map_location="cpu", weights_only=False)["state_dict"]
    mix_w = mix_state["mix.weight"].double().to(device)  # (C_out, C_in)
    mix_b = mix_state["mix.bias"].double().to(device)

    def rel(a, b):
        return float((a.float().cpu() - b).norm() / b.norm())

    check = {"linear_vs_linear_pt": rel(fits["linear"][0].T, lin["decoder.weight"]),
             "qv_vs_qv_pt": rel(fits["qv"][0].T, qv["decoder.weight"]),
             "qvmix_temporal_equals_qv_pt": bool(torch.equal(mix_state["decoder.weight"], qv["decoder.weight"]))}

    def predict(kind, z, x):
        if kind in ("linear", "qv", "zx"):
            src = {"linear": z, "qv": x, "zx": torch.cat([z, x], -1)}[kind]
            w, b = fits[kind]
            return src @ w + b
        if kind == "qv_perch":
            return torch.einsum("bci,cio->bco", x, perch_w) + perch_b
        if kind == "qv_ch0":
            return torch.einsum("bci,cio->bco", x, ch0_w) + ch0_b
        if kind == "qvmix":
            w, b = fits["qv"]
            return x @ w + b + torch.einsum("oc,bcl->bol", mix_w, x) + mix_b[None, :, None]
        raise KeyError(kind)

    kinds = ("linear", "qv", "zx", "qv_perch", "qv_ch0", "qvmix")
    criterion = CATCH_MODULE.frequency_criterion(config)
    lam_score = config.score_lambda

    # ---- validation pass
    vstarts = window_starts(len(valid_values), L, VALIDATION_WINDOWS)
    zero = {g: 0.0 for g in GROUPS}
    se = {k: dict(zero) for k in kinds}
    ysum, ysq, ycnt = dict(zero), dict(zero), dict(zero)
    zres, zsum, zsq, zcnt = dict(zero), {g: 0 for g in GROUPS}, {g: 0 for g in GROUPS}, dict(zero)
    ind_acc = {k: [0.0, 0.0, 0.0, 0] for k in ("z_to_ch0", "x_to_ch0", "z_to_const", "x_to_const")}
    teacher_contrib, contrib = [], {k: [] for k in kinds}
    const_rows = []
    mixcheck = None
    for batch, z, x, y, output, stdev, mean in triples(core, valid_values, vstarts, VALIDATION_MASK_SEED, L, device):
        zd, xd, yd = z.double(), x.double(), y.double()
        b = zd.shape[0]
        const = batch.var(1, unbiased=False) == 0  # (B, C)
        const_rows.append(const.cpu())
        is0 = torch.zeros_like(const)
        is0[:, 0] = True
        masks = {"ch0_nonconst": is0 & ~const, "ch0_const": is0 & const,
                 "bin_nonconst": ~is0 & ~const, "bin_const": ~is0 & const}
        teacher_contrib.append(per_channel_contrib(batch, output, criterion, lam_score).cpu())
        zp = xd @ fits["x_to_z"][0] + fits["x_to_z"][1]
        for g, m in masks.items():
            mm = m.unsqueeze(-1)
            ysum[g] += float((yd * mm).sum())
            ysq[g] += float((yd ** 2 * mm).sum())
            ycnt[g] += float(m.sum()) * L
            zres[g] += float((((zp - zd) ** 2) * mm).sum())
            zsum[g] = zsum[g] + (zd * mm).sum((0, 1))
            zsq[g] = zsq[g] + (zd ** 2 * mm).sum((0, 1))
            zcnt[g] += float(m.sum())
        targets = {"ch0": is0.double(), "const": const.double()}
        for k, acc in ind_acc.items():
            src, tgt = k.split("_to_")
            w, bb = fits[k]
            p = ((zd if src == "z" else xd) @ w + bb).squeeze(-1)
            t = targets[tgt]
            acc[0] += float(((p - t) ** 2).sum())
            acc[1] += float(t.sum())
            acc[2] += float((t ** 2).sum())
            acc[3] += t.numel()
        for k in kinds:
            pred = predict(k, zd, xd)
            err = (pred - yd) ** 2
            for g, m in masks.items():
                se[k][g] += float((err * m.unsqueeze(-1)).sum())
            student = pred.float().transpose(1, 2) * stdev + mean
            contrib[k].append(per_channel_contrib(batch, student, criterion, lam_score).cpu())
            if k == "qvmix" and mixcheck is None:
                model = QVMixCATCH(config)
                model.load_state_dict(mix_state)
                model = model.to(device).eval()
                with torch.no_grad():
                    ref = model(batch)[0]
                mixcheck = float((ref - student).abs().max())
    t_c = torch.cat(teacher_contrib).numpy()
    const_v = torch.cat(const_rows).numpy()
    validation = {}
    for k in kinds:
        s_c = torch.cat(contrib[k]).numpy()
        cell = {}
        for g in GROUPS:
            sst = ysq[g] - ysum[g] ** 2 / ycnt[g] if ycnt[g] else float("nan")
            cell[g] = {"mse": se[k][g] / ycnt[g] if ycnt[g] else None,
                       "r2": 1 - se[k][g] / sst if ycnt[g] and sst > 0 else None}
        tot_se = sum(se[k].values())
        tot_n = sum(ycnt.values())
        tot_sst = sum(ysq.values()) - sum(ysum.values()) ** 2 / tot_n
        validation[k] = {
            "mse": tot_se / tot_n, "r2": 1 - tot_se / tot_sst, "groups": cell,
            "score_spearman": float(spearmanr(t_c.mean(1), s_c.mean(1))[0]),
            "score_spearman_ch0_term": float(spearmanr(t_c[:, 0], s_c[:, 0])[0]),
            "score_spearman_bin_term": float(spearmanr(t_c[:, 1:].mean(1), s_c[:, 1:].mean(1))[0]),
            "score_abs_error_share_ch0": float(np.abs(t_c[:, 0] - s_c[:, 0]).sum() / np.abs(t_c - s_c).sum()),
        }
    teacher = {"y_var_by_group": {g: (ysq[g] / ycnt[g] - (ysum[g] / ycnt[g]) ** 2) if ycnt[g] else None
                                  for g in GROUPS},
               "y_meansq_by_group": {g: ysq[g] / ycnt[g] if ycnt[g] else None for g in GROUPS},
               "rows_by_group": {g: zcnt[g] for g in GROUPS},
               "score_share_ch0": float(t_c[:, 0].sum() / t_c.sum()),
               "score_share_const_rows": float(t_c[const_v].sum() / t_c.sum()),
               "fit_const_row_fraction": const_fit / stats["n"],
               "valid_const_row_fraction": float(const_v.mean())}
    r2_xz = {}
    for g in GROUPS:
        if zcnt[g]:
            sst = float((zsq[g] - zsum[g] ** 2 / zcnt[g]).sum())
            r2_xz[g] = 1 - zres[g] / sst if sst > 0 else None
    r2_xz["all"] = 1 - sum(zres.values()) / float(
        (sum(zsq.values()) - sum(zsum.values()) ** 2 / sum(zcnt.values())).sum())
    identity = {k: 1 - a[0] / (a[2] - a[1] ** 2 / a[3]) for k, a in ind_acc.items()}

    # ---- test: official detect_label for the two new channel-specific QV variants
    test_x = test.drop(columns="label")
    labels = test.label.to_numpy().astype(np.int64)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns,
                              index=fit_part.index)

    def evaluate(model):
        model = model.to(device).eval()
        learner.model = model
        learner.train_data_loader = anomaly_detection_data_provider(
            normalized, batch_size=config.batch_size, win_size=L, step=1, mode="train")
        learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
        fix_random_seed(1000 + seed)
        with original.aggregation("device"), redirect_stdout(io.StringIO()):
            alarms, scores = learner.detect_label(test_x)
        return np.asarray(next(iter(alarms.values()))), np.asarray(scores)

    revin = core.revin_layer.state_dict()
    models = {"qv_perch": PerChannelQV(config, perch_w.transpose(1, 2).float(), perch_b.float()),
              "qv_ch0": PerChannelQV(config, ch0_w.transpose(1, 2).float(), ch0_b.float())}
    torch.save({k: {"weight": m.weight.cpu(), "bias": m.bias.cpu()} for k, m in models.items()},
               HERE / f"msl_h5_s{seed}_weights.pt")
    test_metrics = {}
    test_vals = learner.scaler.transform(test_x.values)
    count = len(test_vals) // L
    windows = torch.as_tensor(test_vals[: count * L].reshape(count, L, -1), dtype=torch.float32, device=device)
    for k, m in models.items():
        m.revin_layer.load_state_dict(revin)
        alarms, scores = evaluate(m)
        np.savez_compressed(HERE / f"msl_h5_{k}_s{seed}_outputs.npz", alarms=alarms, scores=scores, labels=labels)
        test_metrics[k] = metrics(labels, alarms, scores)
        temporal, frequency = channel_errors(m.to(device).eval(), windows, config, seed)
        combined = (temporal + config.score_lambda * frequency).reshape(-1, C)
        np.save(HERE / f"MSL_s{seed}_{k}_perchannel.npy", combined.astype(np.float32))
    check["qvmix_formula_max_abs_diff"] = mixcheck

    record = {"dataset": NAME, "seed": seed, "feature_dim": int(dz), "seq_len": int(L), "fit_rows": int(stats["n"]),
              "consistency": check, "validation": validation, "teacher": teacher,
              "r2_x_to_z_by_group": r2_xz, "linear_encoding_r2": identity, "test_metrics": test_metrics}
    with target_json.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print("WHY_MSL_PASS", seed, json.dumps({"check": check, "test": test_metrics}), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
