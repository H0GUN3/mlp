"""slr-teacherfree reference arm OLS-AR (arXiv 2602.00672 sec. 3.1-3.2 style): python ols_ar.py <dataset>.

Standardized series (seed-0 scaler), features = all-channel lags 1..p, ridge (lambda = 1e-4 * mean diag of the
centered gram, bias unregularized), score = squared one-step residual per time point. p from {16, 32, 64, 128} by
validation MSE (last 20% of the training span, no labels). Threshold = (100 - anomaly_ratio) percentile of fit-part
plus test scores, alarms = score > threshold. Writes runs/<dataset>/seed0/slr_exec/OLS_AR.json.
"""

import resource
import sys
import time

import numpy as np
import torch

from gate import ROOT, load_unit, metrics, save_json, train_val_split

LAGS = (16, 32, 64, 128)
CHUNK = 8192


def lag_features(series, begin, end, p):
    segment = series[begin - p:end]
    lags = segment.unfold(0, p, 1)[:end - begin].flip(-1)
    return lags.permute(0, 2, 1).reshape(end - begin, -1)


def accumulate(series, begin, end, p):
    n, sx, sy, xtx, xty = 0, 0, 0, 0, 0
    for a in range(begin, end, CHUNK):
        b = min(a + CHUNK, end)
        x, y = lag_features(series, a, b, p), series[a:b]
        n, sx, sy = n + (b - a), sx + x.sum(0), sy + y.sum(0)
        xtx, xty = xtx + x.T @ x, xty + x.T @ y
    return n, sx, sy, xtx, xty


def solve(stats, width):
    n, sx, sy, xtx, xty = stats
    mx, my = sx[:width] / n, sy / n
    gram = xtx[:width, :width] - n * torch.outer(mx, mx)
    cross = xty[:width] - n * torch.outer(mx, my)
    ridge = max(float(torch.trace(gram)) / width, 1e-12) * 1e-4
    weight = torch.linalg.solve(gram + ridge * torch.eye(width, dtype=gram.dtype, device=gram.device), cross)
    return weight, my - mx @ weight, ridge


def residual_scores(series, begin, end, p, weight, bias):
    out = []
    for a in range(begin, end, CHUNK):
        b = min(a + CHUNK, end)
        predicted = lag_features(series, a, b, p) @ weight + bias
        out.append(((series[a:b] - predicted) ** 2).sum(1))
    return torch.cat(out)


def main(name):
    folder = ROOT / "runs" / name / "seed0"
    target = folder / "slr_exec" / "OLS_AR.json"
    if target.exists():
        raise FileExistsError(target)
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    ratio = float(saved["config"]["anomaly_ratio"])
    frame, split = load_unit(name)
    labels = frame.label.to_numpy()[split:].astype(np.int64)
    values = frame.drop(columns="label").to_numpy(dtype=np.float64)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_end = len(fit_part)
    device = "cuda"
    series = torch.as_tensor((values - mean) / scale, dtype=torch.float64, device=device)
    channels = series.shape[1]

    began = time.perf_counter()
    stats = accumulate(series, max(LAGS), fit_end, max(LAGS))
    validation = {}
    for p in LAGS:
        weight, bias, ridge = solve(stats, channels * p)
        validation[p] = float(residual_scores(series, fit_end, split, p, weight, bias).mean() / channels)
    p = min(validation, key=lambda lag: validation[lag])
    weight, bias, ridge = solve(stats, channels * p)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - began

    records, result = [], (np.zeros(0, dtype=np.int64), np.zeros(0), 0.0)
    for repetition in range(4):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        train_scores = residual_scores(series, p, fit_end, p, weight, bias)
        test_scores = residual_scores(series, split, len(series), p, weight, bias)
        combined = torch.cat([train_scores, test_scores]).cpu().numpy()
        threshold = np.percentile(combined, 100 - ratio)
        scores = test_scores.cpu().numpy()
        alarms = (scores > threshold).astype(np.int64)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        if repetition and not np.array_equal(result[0], alarms):
            raise AssertionError("Repeated scoring disagrees.")
        result = (alarms, scores, float(threshold))
        if repetition:
            records.append({"seconds": seconds, "peak_allocated": torch.cuda.max_memory_allocated()})
    alarms, scores, threshold = result
    record = {"dataset": name, "arm": "olsar", "lag": p, "validation_mse": validation, "ridge": ridge,
              "parameters": int(weight.numel() + bias.numel()), "fit_seconds": fit_seconds,
              "threshold": threshold, "anomaly_ratio": ratio,
              "cost": {"seconds_median": float(np.median([r["seconds"] for r in records])),
                       "peak_allocated_mib": max(r["peak_allocated"] for r in records) / 2**20, "passes": records,
                       "host_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                       "gpu": torch.cuda.get_device_name(0)},
              "metrics": metrics(labels, alarms, scores)}
    save_json(target, record)
    print("OLS_AR_PASS", name, p, {k: round(v, 4) for k, v in record["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
