"""Label-free properties of the training split (80% part) that could separate MSL from PSM/CalIt2/GECCO."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from gate import load_unit, train_val_split, window_starts  # noqa: E402


def props(name):
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    values = fit_part.values.astype(np.float64)
    scaled = (values - values.mean(0)) / np.where(values.std(0) > 0, values.std(0), 1.0)
    channels = values.shape[1]
    unique = np.array([len(np.unique(values[:, c])) for c in range(channels)])
    starts = window_starts(len(values), 192, 5000)
    windows = np.stack([scaled[i:i + 192] for i in starts])
    window_std = windows.std(1)
    constant = window_std < 1e-3
    normalized_energy = np.where(constant, 0.0, 1.0).mean()
    corr = np.corrcoef(scaled, rowvar=False)
    corr = np.nan_to_num(corr)
    off = np.abs(corr[~np.eye(channels, dtype=bool)]) if channels > 1 else np.array([0.0])
    eig = np.sort(np.clip(np.linalg.eigvalsh(np.cov(scaled, rowvar=False).reshape(channels, channels)), 0, None))[::-1]
    k95 = int(np.searchsorted(np.cumsum(eig) / eig.sum(), 0.95) + 1)
    lag_corr = []
    for lag in (1, 8, 32):
        a, b = scaled[:-lag], scaled[lag:]
        c = np.nan_to_num(np.corrcoef(a.T, b.T)[:channels, channels:])
        lag_corr.append(float(np.abs(c[~np.eye(channels, dtype=bool)]).mean()) if channels > 1 else 0.0)
    return {"channels": channels, "binary_or_constant_channels": int((unique <= 2).sum()),
            "channels_le_10_values": int((unique <= 10).sum()),
            "constant_window_fraction": float(constant.mean()),
            "nonconstant_window_fraction": float(normalized_energy),
            "mean_abs_cross_corr": float(off.mean()), "max_abs_cross_corr": float(off.max()),
            "channel_pca_k95": k95, "channel_pca_top1_share": float(eig[0] / eig.sum()),
            "mean_abs_lagged_cross_corr_1_8_32": lag_corr}


if __name__ == "__main__":
    out = {name: props(name) for name in ("CalIt2", "GECCO", "PSM", "MSL")}
    (Path(__file__).resolve().parent / "DATA_PROPS.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        print(name, r)
