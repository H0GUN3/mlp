"""Axis 1: compare the teacher (QV) quadratic form with teacher-free forms in the normal-data eigenbasis (training windows only)."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from f1_analysis import normalized_windows  # noqa: E402
from gate import ROOT, load_unit, train_val_split  # noqa: E402

WINDOWS = 5000


def wiener_weights(eigval, lam):
    return (lam / (eigval + lam)) ** 2


def analyse(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    state = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    a = state["decoder.weight"].double().numpy()
    bias = state["decoder.bias"].double().numpy()
    width = a.shape[0]
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    windows = normalized_windows((fit_part.values - mean) / scale, width, WINDOWS)
    sigma = windows.T @ windows / len(windows)
    eigval, eigvec = np.linalg.eigh(sigma)
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = np.clip(eigval[order], 0, None), eigvec[:, order]
    level = eigval.sum() / width

    residual = np.eye(width) - a
    q = residual.T @ residual
    q_eig = eigvec.T @ q @ eigvec
    a_eig = eigvec.T @ a @ eigvec
    teacher_w = np.diag(q_eig)
    gain = np.diag(a_eig)
    offdiag_a = 1 - np.sum(gain ** 2) / np.sum(a_eig ** 2)
    offdiag_q = 1 - np.sum(teacher_w ** 2) / np.sum(q_eig ** 2)

    grid = level * np.logspace(-3, 3, 241)
    errors = [np.mean((teacher_w - wiener_weights(eigval, lam)) ** 2) for lam in grid]
    best = int(np.argmin(errors))
    fitted = wiener_weights(eigval, grid[best])
    r2 = 1 - np.sum((teacher_w - fitted) ** 2) / np.sum((teacher_w - teacher_w.mean()) ** 2)

    energy = eigval / eigval.sum()
    cumulative = np.cumsum(energy)
    bands = {"top1": slice(0, 1), "top2_5": slice(1, 5), "top6_20": slice(5, 20), "rest": slice(20, width)}
    return {
        "eigval_top5": [round(float(x), 4) for x in eigval[:5]],
        "energy_top1": float(energy[0]), "k95": int(np.searchsorted(cumulative, 0.95) + 1),
        "teacher_weight_by_band": {k: float(teacher_w[s].mean()) for k, s in bands.items()},
        "teacher_gain_by_band": {k: float(gain[s].mean()) for k, s in bands.items()},
        "spearman_weight_vs_eigval": float(spearmanr(teacher_w, eigval)[0]),
        "offdiag_energy_A_in_eigbasis": float(offdiag_a), "offdiag_energy_Q_in_eigbasis": float(offdiag_q),
        "implied_wiener_lambda_over_mean_var": float(grid[best] / level), "wiener_fit_r2": float(r2),
        "mean0_weight": 1.0, "fixed_wiener_weight_by_band": {k: float(wiener_weights(eigval, level)[s].mean())
                                                             for k, s in bands.items()},
        "bias_norm_over_sqrt_width": float(np.linalg.norm(bias) / np.sqrt(width)),
        "trace_q_over_width": float(np.trace(q) / width),
    }


if __name__ == "__main__":
    out = {}
    for name in ("CalIt2", "GECCO", "PSM", "MSL"):
        out[name] = {seed: analyse(name, seed) for seed in (0, 1, 2)}
        print(name, json.dumps(out[name][0]), flush=True)
    target = Path(__file__).resolve().parent / "QUADFORM.json"
    target.write_text(json.dumps(out, indent=1))
