"""Development-only comparison of a few principled A variants on CalIt2/GECCO/PSM/MSL (never SMD). AUROC/AP on non-overlapping test windows."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from a_detector import ADetector, WIDTH  # noqa: E402
from gate import load_unit, train_val_split, window_starts  # noqa: E402


def robust_tensor(x, dim):
    median = x.median(dim=dim, keepdim=True).values
    mad = 1.4826 * (x - median).abs().median(dim=dim, keepdim=True).values
    return median, torch.clamp(mad, min=1e-8)


def pieces(det, batch):
    mean = batch.mean(1, keepdim=True)
    var = batch.var(1, unbiased=False, keepdim=True) + det.t_floor2
    norm = (batch - mean) / torch.sqrt(var)
    res = torch.einsum("blc,ml->bmc", norm, det.t_proj)
    return var.expand_as(batch), res ** 2, (batch - mean) ** 2


def variants(det, fit_values, test_values, device):
    fit = torch.as_tensor(fit_values, dtype=torch.float32, device=device)
    starts = window_starts(len(fit_values), WIDTH, 5000)
    fb = fit[torch.as_tensor(starts, device=device)[:, None] + torch.arange(WIDTH, device=device)[None, :]]
    fvar, fres2, fdev2 = pieces(det, fb)
    stats = {
        "logvar": robust_tensor(torch.log(fvar).reshape(-1, fvar.shape[-1]), 0),
        "res2": robust_tensor(fres2.reshape(-1, fres2.shape[-1]), 0),
        "var": robust_tensor(fvar.reshape(-1, fvar.shape[-1]), 0),
        "err": robust_tensor((fvar * fres2).reshape(-1, fres2.shape[-1]), 0),
        "dev2": robust_tensor(fdev2.reshape(-1, fdev2.shape[-1]), 0),
    }
    test = torch.as_tensor(test_values, dtype=torch.float32, device=device)
    count = len(test_values) // WIDTH
    tb = test[: count * WIDTH].reshape(count, WIDTH, -1)
    var, res2, dev2 = pieces(det, tb)
    z = lambda x, key: (x - stats[key][0]) / stats[key][1]
    out = {
        "A0_log_mean (pre-dev rule)": det.score_windows(tb),
        "A1_log_channel_max": (z(torch.log(var), "logvar") + (torch.log(res2 + 1e-6) - 0)).max(-1).values,
        "A2_linear_additive_mean": (z(var, "var") + z(res2, "res2")).mean(-1),
        "A3_linear_additive_max": (z(var, "var") + z(res2, "res2")).max(-1).values,
        "B_product_standardized_mean": z(var * res2, "err").mean(-1),
        "C_mean0_standardized_mean": z(dev2, "dev2").mean(-1),
    }
    return {k: v.reshape(-1).cpu().numpy() for k, v in out.items()}, count


def main():
    results = {}
    for name in ("CalIt2", "GECCO", "PSM", "MSL"):
        frame, split = load_unit(name)
        train, test = frame.iloc[:split], frame.iloc[split:]
        fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
        mean, std = fit_part.values.mean(0), fit_part.values.std(0)
        std = np.where(std > 0, std, 1.0)
        fit_values = (fit_part.values - mean) / std
        test_values = (test.drop(columns="label").values - mean) / std
        det = ADetector(fit_values, torch.device("cuda"))
        scores, count = variants(det, fit_values, test_values, torch.device("cuda"))
        labels = test.label.to_numpy()[: count * WIDTH]
        results[name] = {k: {"auroc": float(roc_auc_score(labels, s)), "ap": float(average_precision_score(labels, s))}
                         for k, s in scores.items()}
        print(name, {k: (round(v["auroc"], 3), round(v["ap"], 3)) for k, v in results[name].items()}, flush=True)
    (Path(__file__).resolve().parent / "A_VARIANTS_DEV.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
