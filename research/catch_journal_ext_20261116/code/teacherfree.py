"""slr-teacherfree fits (PROTOCOL.md "slr-teacherfree"): python teacherfree.py <dataset>.

Fits two teacher-free closed-form ridge maps of the same size as SLR-I (192x192 + 192, channel shared) on
RevIN-normalized windows of the fit part (first 80% of the training span), no labels, no test data:
  tfmr: masked reconstruction, zero-diagonal ridge (EASE closed form)
  tfar: in-window autoregression, strictly lower-triangular ridge per row
Same lambda rule as SLR-I: max(trace(centered gram)/L, 1e-12) * 1e-4. Saves runs/<dataset>/seed0/{tfmr,tfar}.pt.
"""

import sys
import time

import numpy as np
import torch

from f1_analysis import normalized_windows
from gate import ROOT, FIT_WINDOWS, load_unit, save_json, train_val_split


def scaler(folder):
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    return np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"]), saved["config"]["seq_len"]


def main(name):
    base = ROOT / "runs" / name
    folder = base / "seed0"
    target = folder / "FIT_teacherfree.json"
    if target.exists():
        raise FileExistsError(target)
    mean, scale, width = scaler(folder)
    same_scaler = {}
    for seed in (1, 2):
        other = base / f"seed{seed}"
        if (other / "original.pt").exists():
            m, s, _ = scaler(other)
            same_scaler[seed] = bool(np.array_equal(m, mean) and np.array_equal(s, scale))
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    scaled = (fit_part.values - mean) / scale
    began = time.perf_counter()
    windows = normalized_windows(scaled, width, FIT_WINDOWS)
    mu = windows.mean(0)
    centered = windows - mu
    gram = centered.T @ centered
    del windows, centered
    ridge = max(float(np.trace(gram)) / width, 1e-12) * 1e-4
    shared_seconds = time.perf_counter() - began
    record = {"same_scaler_as_seed0": same_scaler, "ridge": ridge, "fit_windows_limit": FIT_WINDOWS, "channels": int(scaled.shape[1])}

    began = time.perf_counter()
    precision = np.linalg.inv(gram + ridge * np.eye(width))
    b = np.eye(width) - precision / np.diag(precision)[None, :]   # x_hat(row) = x(row) @ b, diag(b) = 0
    np.fill_diagonal(b, 0.0)
    weight_mr = b.T                                                # Linear: out = W x + bias
    seconds_mr = shared_seconds + time.perf_counter() - began

    began = time.perf_counter()
    weight_ar = np.zeros((width, width))
    for t in range(1, width):
        block = gram[:t, :t]
        weight_ar[t, :t] = np.linalg.solve(block + ridge * np.eye(t), gram[:t, t])
    seconds_ar = shared_seconds + time.perf_counter() - began

    for arm, weight, seconds in (("tfmr", weight_mr, seconds_mr), ("tfar", weight_ar, seconds_ar)):
        bias = mu - weight @ mu
        state = {"decoder.weight": torch.as_tensor(weight, dtype=torch.float32),
                 "decoder.bias": torch.as_tensor(bias, dtype=torch.float32)}
        torch.save({"state_dict": state}, folder / f"{arm}.pt")
        record[arm] = {"fit_seconds": seconds, "max_abs_diag": float(np.abs(np.diag(weight)).max()),
                       "upper_nonzero": int(np.count_nonzero(np.triu(weight)))}
    save_json(target, record)
    print("TF_FIT_PASS", name, record, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
