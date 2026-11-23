"""F1 design check on validation windows only: python f1_design.py <dataset,...>."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr

from f1_analysis import normalized_windows
from gate import CATCH_MODULE, ROOT, load_unit, train_val_split, FIT_WINDOWS

LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def raw_windows(values, width, limit):
    from gate import window_starts
    starts = window_starts(len(values), width, limit)
    return np.stack([values[i:i + width] for i in starts])


def scores(batch, normalized_output, config):
    mean = batch.mean(1, keepdim=True)
    std = torch.sqrt(batch.var(1, keepdim=True, unbiased=False) + 1e-5)
    output = (normalized_output * std + mean).float()
    batch = batch.float()
    temporal = torch.mean((batch - output) ** 2, dim=-1)
    frequency = torch.mean(CATCH_MODULE.frequency_criterion(config)(batch, output), dim=-1)
    return np.nan_to_num((temporal + config.score_lambda * frequency).mean(-1).numpy(), nan=0.0)


def apply(matrix, batch):
    mean = batch.mean(1, keepdim=True)
    std = torch.sqrt(batch.var(1, keepdim=True, unbiased=False) + 1e-5)
    normalized = ((batch - mean) / std).transpose(1, 2)
    return (normalized @ matrix.T).transpose(1, 2)


def ease(gram, lam):
    p = np.linalg.inv(gram + lam * np.eye(len(gram)))
    return np.eye(len(gram)) - p / np.diag(p)


def design(name):
    saved = torch.load(ROOT / "runs" / name / "seed0" / "original.pt", map_location="cpu", weights_only=False)
    config = SimpleNamespace(**saved["config"])
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    train = normalized_windows((fit_part.values - mean) / scale, config.seq_len, FIT_WINDOWS)
    valid_norm = normalized_windows((valid_part.values - mean) / scale, config.seq_len, 5000)
    batch = torch.as_tensor(raw_windows((valid_part.values - mean) / scale, config.seq_len, 5000), dtype=torch.float64)
    width = config.seq_len
    sigma = train.T @ train / len(train)
    level = np.trace(sigma) / width
    candidates = {"mean0": np.zeros((width, width)),
                  "wiener": sigma @ np.linalg.inv(sigma + level * np.eye(width)),
                  "input_target": sigma @ np.linalg.inv(sigma + 1e-4 * level * np.eye(width))}
    ease_mse = {}
    for lam in LAMBDA_GRID:
        matrix = ease(sigma, lam * level)
        ease_mse[lam] = float(np.mean((valid_norm @ matrix.T - valid_norm) ** 2))
    best = min(ease_mse, key=lambda k: ease_mse[k])
    candidates["ease"] = ease(sigma, best * level)
    result = {"ease_validation_mse": ease_mse, "ease_lambda": best, "agreement_with_qv": {}}
    candidate_scores = {k: scores(batch, apply(torch.as_tensor(m), batch), config) for k, m in candidates.items()}
    for seed in (0, 1, 2):
        qv = torch.load(ROOT / "runs" / name / f"seed{seed}" / "qv.pt", map_location="cpu", weights_only=False)
        a = qv["state_dict"]["decoder.weight"].double()
        b = qv["state_dict"]["decoder.bias"].double()
        qv_scores = scores(batch, apply(a, batch) + b.view(1, -1, 1), config)
        result["agreement_with_qv"][seed] = {k: float(spearmanr(qv_scores, v)[0]) for k, v in candidate_scores.items()}
    return result


if __name__ == "__main__":
    output = {name: design(name) for name in sys.argv[1].split(",")}
    (ROOT / "results" / "F1_DESIGN_VALIDATION.json").write_text(json.dumps(output, indent=1))
    print(json.dumps(output, indent=1))
