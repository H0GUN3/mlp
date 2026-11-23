"""Label-free checks of advisory (Fable) hypotheses on normal training/validation windows only.

(a) teacher gain profile in the normal eigenbasis: Wiener form vs early-stopping form 1-exp(-c*lambda);
(b) MSL ch0: shared QV vs ch0-only ridge vs +same-time binary vs +lagged binary features, against the teacher's ch0 output;
(c) correlation of log window variance and log shape residual (window-PCA k95) on normal windows.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from f1_analysis import normalized_windows  # noqa: E402
from gate import CATCH_MODULE, ROOT, load_unit, train_val_split, window_starts  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent


def eigen_setup(name, seed=0):
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    mean, scale = np.asarray(saved["scaler"]["mean_"]), np.asarray(saved["scaler"]["scale_"])
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    return folder, saved, (fit_part.values - mean) / scale, (valid_part.values - mean) / scale


def r2(target, fitted):
    return float(1 - np.sum((target - fitted) ** 2) / np.sum((target - target.mean()) ** 2))


def gain_forms(name):
    folder, _, fit_scaled, _ = eigen_setup(name)
    a = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]["decoder.weight"].double().numpy()
    windows = normalized_windows(fit_scaled, a.shape[0], 5000)
    eigval, eigvec = np.linalg.eigh(windows.T @ windows / len(windows))
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = np.clip(eigval[order], 0, None), eigvec[:, order]
    gain = np.diag(eigvec.T @ a @ eigvec)
    grid = np.logspace(-4, 3, 400)
    wiener = max((r2(gain, eigval / (eigval + t)), t) for t in grid)
    early = max((r2(gain, 1 - np.exp(-c * eigval)), c) for c in grid)
    return {"wiener_gain_r2": wiener[0], "wiener_tau2": wiener[1], "earlystop_gain_r2": early[0], "earlystop_c": early[1],
            "gain_top5": [round(float(g), 3) for g in gain[:5]], "eig_top5": [round(float(e), 2) for e in eigval[:5]]}


def log_factor_corr(name):
    _, _, fit_scaled, valid_scaled = eigen_setup(name)
    windows = normalized_windows(fit_scaled, 192, 5000)
    eigval, eigvec = np.linalg.eigh(windows.T @ windows / len(windows))
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    k = int(np.searchsorted(np.cumsum(eigval) / eigval.sum(), 0.95) + 1)
    projector = eigvec[:, :k] @ eigvec[:, :k].T
    starts = window_starts(len(valid_scaled), 192, 3000)
    raw = np.stack([valid_scaled[i:i + 192] for i in starts]).transpose(0, 2, 1).reshape(-1, 192)
    variance = raw.var(1)
    keep = variance > 1e-8
    norm = (raw[keep] - raw[keep].mean(1, keepdims=True)) / np.sqrt(variance[keep][:, None] + 1e-5)
    h = np.mean((norm - norm @ projector.T) ** 2, 1)
    from scipy.stats import spearmanr
    return {"k95": k, "nonconstant_windows": int(keep.sum()), "constant_windows": int((~keep).sum()),
            "spearman_logvar_logshape": float(spearmanr(np.log(variance[keep]), np.log(h + 1e-12))[0])}


def ridge(x, y, scale=1e-4):
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    gram = xc.T @ xc
    lam = max(np.trace(gram) / len(gram), 1e-12) * scale
    w = np.linalg.solve(gram + lam * np.eye(len(gram)), xc.T @ (y - ym))
    return lambda z: (z - xm) @ w + ym


def msl_channel0():
    folder, saved, fit_scaled, valid_scaled = eigen_setup("MSL")
    learner = CATCH_MODULE.CATCH(**saved["config"])
    model = CATCH_MODULE.CATCHModel(learner.config)
    model.load_state_dict(saved["state_dict"])
    model = model.cuda().eval()
    qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    qa, qb = qv["decoder.weight"].double().numpy(), qv["decoder.bias"].double().numpy()

    def collect(values, limit, seed):
        starts = window_starts(len(values), 192, limit)
        captured = {}
        h1 = model.revin_layer.register_forward_hook(
            lambda _m, args, out: captured.__setitem__("x", out.detach()) if args[1] == "norm" else None)
        h2 = model.revin_layer.register_forward_pre_hook(
            lambda _m, args: captured.__setitem__("y", args[0].detach()) if args[1] == "denorm" else None)
        xs, ys = [], []
        tensor = torch.as_tensor(values, dtype=torch.float32, device="cuda")
        fix_random_seed(seed)
        with torch.no_grad():
            for b in range(0, len(starts), 64):
                batch = torch.stack([tensor[i:i + 192] for i in starts[b:b + 64]])
                model(batch)
                xs.append(captured["x"].cpu().numpy())
                ys.append(captured["y"].cpu().numpy())
        h1.remove()
        h2.remove()
        return np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64)

    xt, yt = collect(fit_scaled, 4000, 17100)
    xv, yv = collect(valid_scaled, 1500, 17110)

    def lagged(x, lags=(0, 1, -1, 8, -8)):
        binary = x[:, :, 1:]
        feats = [np.roll(binary, lag, axis=1) for lag in lags]
        return np.concatenate(feats, axis=2).reshape(-1, binary.shape[2] * len(lags))

    target_t, target_v = yt[:, :, 0], yv[:, :, 0]
    x0t, x0v = xt[:, :, 0], xv[:, :, 0]
    qv_v = x0v @ qa.T + qb
    a0 = ridge(x0t, target_t)
    a0_v, a0_t = a0(x0v), a0(x0t)
    res_t = (target_t - a0_t).reshape(-1)
    same_t, same_v = xt[:, :, 1:].reshape(-1, xt.shape[2] - 1), xv[:, :, 1:].reshape(-1, xv.shape[2] - 1)
    mix_same = ridge(same_t, res_t[:, None])
    v_same = a0_v.reshape(-1) + mix_same(same_v)[:, 0]
    mix_lag = ridge(lagged(xt), res_t[:, None])
    v_lag = a0_v.reshape(-1) + mix_lag(lagged(xv))[:, 0]

    def mse(pred):
        return float(np.mean((target_v.reshape(-1) - pred.reshape(-1)) ** 2))

    base = mse(qv_v)
    result = {"valid_windows": int(len(xv)), "ch0_constant_window_fraction_valid": float(np.mean(xv[:, :, 0].std(1) < 1e-6)),
              "mse_shared_qv": base, "mse_ch0_only_ridge": mse(a0_v), "mse_ch0_plus_same_time_binary": mse(v_same),
              "mse_ch0_plus_lagged_binary": mse(v_lag), "mse_zero_predictor": mse(np.zeros_like(target_v))}
    result["fraction_of_qv_error_removed"] = {k: 1 - v / base for k, v in result.items() if k.startswith("mse_ch0")}
    return result


if __name__ == "__main__":
    out = {"gain_forms": {n: gain_forms(n) for n in ("CalIt2", "GECCO", "PSM", "MSL")},
           "log_factor_corr": {n: log_factor_corr(n) for n in ("CalIt2", "GECCO", "PSM", "MSL")},
           "msl_channel0": msl_channel0()}
    (OUT / "FABLE_CHECKS.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
