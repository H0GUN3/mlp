"""F1 analysis on training/validation windows only: python f1_analysis.py <dataset,...>."""

import json
import sys

import numpy as np
import torch

from gate import ROOT, load_unit, train_val_split, window_starts, FIT_WINDOWS


def normalized_windows(values, width, limit):
    starts = window_starts(len(values), width, limit)
    windows = np.stack([values[i:i + width] for i in starts]).transpose(0, 2, 1).reshape(-1, width)
    mean = windows.mean(1, keepdims=True)
    std = np.sqrt(windows.var(1, keepdims=True) + 1e-5)
    return (windows - mean) / std


def analyse(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    a = qv["decoder.weight"].double().numpy()
    width = a.shape[0]
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    train = normalized_windows((fit_part.values - mean) / scale, width, FIT_WINDOWS)
    valid = normalized_windows((valid_part.values - mean) / scale, width, 5000)

    dft = np.fft.fft(np.eye(width)) / np.sqrt(width)
    g = dft @ a @ dft.conj().T
    gains = np.abs(np.diag(g))[: width // 2 + 1]
    offdiag = 1 - np.sum(np.abs(np.diag(g)) ** 2) / np.sum(np.abs(g) ** 2)

    s = np.linalg.svd(a, compute_uv=False)
    p = s / s.sum()
    effective_rank = float(np.exp(-(p * np.log(p + 1e-300)).sum()))

    covariance = np.cov(train, rowvar=False)
    eigval, eigvec = np.linalg.eigh(covariance)
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    explained = np.cumsum(eigval) / eigval.sum()
    errors = []
    for k in range(1, width + 1):
        projector = eigvec[:, :k] @ eigvec[:, :k].T
        errors.append(float(np.linalg.norm(a - projector) / np.linalg.norm(a)))
    best_k = int(np.argmin(errors)) + 1
    k95, k99 = int(np.searchsorted(explained, 0.95) + 1), int(np.searchsorted(explained, 0.99) + 1)

    def recon_mse(matrix, data):
        return float(np.mean((data @ matrix.T - data) ** 2))

    pca_best = eigvec[:, :best_k] @ eigvec[:, :best_k].T
    valid_teacher_free = {f"pca_k{k}": recon_mse(eigvec[:, :k] @ eigvec[:, :k].T, valid) for k in (k95, k99, best_k)}
    agreement = float(np.mean((valid @ a.T - valid @ pca_best.T) ** 2) / np.mean((valid @ a.T) ** 2))
    cutoff = int(np.argmax(gains < 0.5)) if np.any(gains < 0.5) else width // 2 + 1
    return {
        "frequency_gain": [round(float(x), 4) for x in gains],
        "gain_below_half_from_bin": cutoff,
        "offdiagonal_energy_fraction": float(offdiag),
        "singular_values_top10": [round(float(x), 4) for x in s[:10]],
        "singular_values_above_half": int((s > 0.5).sum()),
        "effective_rank_entropy": effective_rank,
        "pca_k95": k95, "pca_k99": k99,
        "projector_best_k": best_k, "projector_best_relative_error": errors[best_k - 1],
        "projector_relative_error_at_k95": errors[k95 - 1], "projector_relative_error_at_k99": errors[k99 - 1],
        "validation_relative_gap_qv_vs_pca_best": agreement,
        "validation_reconstruction_mse_pca": valid_teacher_free,
        "symmetry_relative_error": float(np.linalg.norm(a - a.T) / np.linalg.norm(a)),
    }


if __name__ == "__main__":
    output = {name: {seed: analyse(name, seed) for seed in (0, 1, 2)} for name in sys.argv[1].split(",")}
    (ROOT / "results" / "F1_ANALYSIS.json").write_text(json.dumps(output, indent=1))
    for name, seeds in output.items():
        for seed, r in seeds.items():
            print(name, seed, {k: v for k, v in r.items() if k != "frequency_gain"})
            print("  gain bins 0..12:", r["frequency_gain"][:13], " last:", r["frequency_gain"][-5:])
