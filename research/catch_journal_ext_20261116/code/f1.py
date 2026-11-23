"""F1 teacher-free arms: python f1.py <dataset> <seed>. Fits wiener, mean0, inputlin, pcaerr from training windows only."""

import sys
import time

import numpy as np
import torch

from f1_analysis import normalized_windows
from gate import ROOT, load_unit, save_json, train_val_split, FIT_WINDOWS
from ts_benchmark.baselines.catch.layers.RevIN import RevIN

GUARD = 1e-6
OUTPUT_GUARD = 1e-4
ARMS = ("f1wiener", "f1mean0", "f1inputlin", "f1pcaerr")


class WindowLinear(torch.nn.Module):
    def __init__(self, config, output_guard=False):
        super().__init__()
        self.output_guard = output_guard
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.decoder = torch.nn.Linear(config.seq_len, config.seq_len)

    def forward(self, values):
        normalized = self.revin_layer(values, "norm").transpose(1, 2)
        if self.output_guard:
            return self.revin_layer(self.decoder(normalized).transpose(1, 2), "denorm") + OUTPUT_GUARD, None, None
        return self.revin_layer(self.decoder(normalized).transpose(1, 2) + GUARD, "denorm"), None, None


class PCAError(torch.nn.Module):
    def __init__(self, config, output_guard=False):
        super().__init__()
        self.guard = OUTPUT_GUARD if output_guard else GUARD
        self.projector = torch.nn.Linear(config.c_in, config.c_in)

    def forward(self, values):
        return self.projector(values) + self.guard, None, None


def build(arm, config, state):
    output_guard = arm.endswith("v2")
    base = arm.removesuffix("v2")
    model = (PCAError if base == "f1pcaerr" else WindowLinear)(config, output_guard)
    model.load_state_dict(state)
    return model


def main(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    if (folder / "FIT_f1.json").exists():
        raise FileExistsError(folder / "FIT_f1.json")
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    width = saved["config"]["seq_len"]
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    scaled = (fit_part.values - mean) / scale
    record = {}
    began = time.perf_counter()
    windows = normalized_windows(scaled, width, FIT_WINDOWS)
    sigma = windows.T @ windows / len(windows)
    level = np.trace(sigma) / width
    covariance_seconds = time.perf_counter() - began
    matrices = {"f1wiener": lambda: sigma @ np.linalg.inv(sigma + level * np.eye(width)),
                "f1mean0": lambda: np.zeros((width, width)),
                "f1inputlin": lambda: sigma @ np.linalg.inv(sigma + 1e-4 * level * np.eye(width))}
    for arm, make in matrices.items():
        began = time.perf_counter()
        matrix = make()
        seconds = covariance_seconds + time.perf_counter() - began
        state = {"decoder.weight": torch.as_tensor(matrix, dtype=torch.float32),
                 "decoder.bias": torch.zeros(width)}
        torch.save({"state_dict": state}, folder / f"{arm}.pt")
        record[arm] = {"fit_seconds": seconds}
    began = time.perf_counter()
    channel_mean = scaled.mean(0)
    eigval, eigvec = np.linalg.eigh(np.cov(scaled, rowvar=False).reshape(scaled.shape[1], scaled.shape[1]))
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    k = int(np.searchsorted(np.cumsum(eigval) / eigval.sum(), 0.95) + 1)
    projector = eigvec[:, :k] @ eigvec[:, :k].T
    state = {"projector.weight": torch.as_tensor(projector, dtype=torch.float32),
             "projector.bias": torch.as_tensor(channel_mean - projector @ channel_mean, dtype=torch.float32)}
    torch.save({"state_dict": state}, folder / "f1pcaerr.pt")
    record["f1pcaerr"] = {"fit_seconds": time.perf_counter() - began, "k": k, "channels": int(scaled.shape[1])}
    save_json(folder / "FIT_f1.json", record)
    print("F1_FIT_PASS", name, seed, record, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
