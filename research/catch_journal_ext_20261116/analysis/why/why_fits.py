"""catch-why H1/H2: closed-form ridge fits on saved originals only (no training).

python why_fits.py <dataset> <seed>  -> analysis/why/FITS_<dataset>_s<seed>.json, featinput_s<seed>_<dataset>_outputs.npz

One pass over the same fit windows/mask seeds as code/gate.py collects (z = frozen CATCH features, x = RevIN-normalized
input window, y = teacher normalized reconstruction) per channel-window row. Ridge rule = PROTOCOL (centered, unpenalized
bias, lambda = mean diagonal of the predictor Gram x 1e-4; for [z, x] each block gets its own block-mean lambda).
Validation (last 20% of train, same 5000 windows and mask seed as gate fidelity) reports normalized MSE, R^2 and window-score
Spearman against the teacher. The missing H1 cell (features -> input target) is also evaluated once on the test split with
the official detect_label path (inference seed 1000+seed), plus a replay of the saved linear.pt as a pipeline check.
"""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gate import (FIT_MASK_SEEDS, FIT_WINDOWS, VALIDATION_MASK_SEED, VALIDATION_WINDOWS, LinearCATCH,  # noqa: E402
                  build_linear, load_unit, metrics, original, train_val_split, window_scores, window_starts)
from stage2 import load_original  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent


def triples(core, values, starts, seed, width, device):
    """Yield (batch, z, x, y, teacher_output, stdev, mean); z/x/y are (batch, C, dim)."""
    cap = {}

    def latent_hook(_m, args):
        h = args[0].detach()
        patches = h.shape[0] // cap["b"]
        cap["z"] = h.reshape(cap["b"], patches, values.shape[1], -1).permute(0, 2, 1, 3).flatten(-2)

    def norm_hook(_m, args, output):
        if args[1] == "norm":
            cap["x"] = output.detach().transpose(1, 2)

    def denorm_hook(_m, args):
        if args[1] == "denorm":
            cap["y"] = args[0].detach().transpose(1, 2)

    handles = [core.frequency_transformer.mlp_head.register_forward_pre_hook(latent_hook),
               core.revin_layer.register_forward_hook(norm_hook),
               core.revin_layer.register_forward_pre_hook(denorm_hook)]
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    try:
        with torch.inference_mode():
            for begin in range(0, len(starts), 128):
                chunk = starts[begin:begin + 128]
                batch = torch.stack([tensor[i:i + width] for i in chunk])
                cap["b"] = len(chunk)
                output = core(batch)[0]
                yield (batch, cap["z"], cap["x"], cap["y"], output,
                       core.revin_layer.stdev.clone(), core.revin_layer.mean.clone())
    finally:
        for h in handles:
            h.remove()


def ridge(stats, pred, target, blocks):
    """Closed-form centered ridge from joint sums. pred/target: index arrays into the joint vector."""
    n, s, g = stats["n"], stats["s"], stats["g"]
    mean = s / n
    gram = g[np.ix_(pred, pred)] - n * torch.outer(mean[pred], mean[pred])
    cross = g[np.ix_(pred, target)] - n * torch.outer(mean[pred], mean[target])
    lam = torch.empty(len(pred), dtype=gram.dtype, device=gram.device)
    offset = 0
    for size in blocks:
        diag = torch.diagonal(gram)[offset:offset + size]
        lam[offset:offset + size] = max(float(diag.mean()), 1e-12) * 1e-4
        offset += size
    w = torch.linalg.solve(gram + torch.diag(lam), cross)
    b = mean[target] - mean[pred] @ w
    return w, b, [float(v) for v in lam[[0, -1]]]


def main(name, seed):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    target_json = OUT / f"FITS_{name}_s{seed}.json"
    if target_json.exists():
        raise FileExistsError(target_json)
    folder, learner, core = load_original(name, seed, device)
    config = learner.config
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    fit_part, valid_part = train_val_split(train.drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)

    starts = window_starts(len(fit_values), config.seq_len, FIT_WINDOWS)
    stats = {"n": 0, "s": None, "g": None}
    dz = None
    for mask_seed in FIT_MASK_SEEDS:
        for _, z, x, y, _, _, _ in triples(core, fit_values, starts, mask_seed, config.seq_len, device):
            dz = z.shape[-1]
            v = torch.cat([z, x, y], -1).reshape(-1, dz + 2 * x.shape[-1]).double()
            if stats["s"] is None:
                stats["s"], stats["g"] = v.sum(0), v.T @ v
            else:
                stats["s"], stats["g"] = stats["s"] + v.sum(0), stats["g"] + v.T @ v
            stats["n"] += len(v)
    L = config.seq_len
    Z, X, Y = np.arange(dz), np.arange(dz, dz + L), np.arange(dz + L, dz + 2 * L)
    ZX = np.concatenate([Z, X])
    fits = {"z_to_y": ridge(stats, Z, Y, [dz]), "x_to_y": ridge(stats, X, Y, [L]),
            "zx_to_y": ridge(stats, ZX, Y, [dz, L]), "z_to_x": ridge(stats, Z, X, [dz]),
            "x_to_z": ridge(stats, X, Z, [L])}

    lin = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
    qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]

    def rel(a, b):
        return float((a.float().cpu() - b).norm() / b.norm())

    check = {"z_to_y_vs_linear_pt": rel(fits["z_to_y"][0].T, lin["decoder.weight"]),
             "x_to_y_vs_qv_pt": rel(fits["x_to_y"][0].T, qv["decoder.weight"])}

    vstarts = window_starts(len(valid_values), config.seq_len, VALIDATION_WINDOWS)
    names_y = ("z_to_y", "x_to_y", "zx_to_y", "z_to_x")
    acc = {k: {"se": 0.0, "scores": []} for k in names_y}
    teacher_scores, n_el = [], 0
    sum_y, sum_y2 = 0.0, 0.0
    r2acc = {"x_to_z": [0.0, 0.0, 0.0, 0], "z_to_x": [0.0, 0.0, 0.0, 0]}
    for batch, z, x, y, output, stdev, mean in triples(core, valid_values, vstarts, VALIDATION_MASK_SEED,
                                                      config.seq_len, device):
        zd, xd, yd = z.double(), x.double(), y.double()
        inputs = {"z_to_y": zd, "x_to_y": xd, "zx_to_y": torch.cat([zd, xd], -1), "z_to_x": zd}
        teacher_scores.append(window_scores(batch, output, config).cpu())
        n_el += yd.numel()
        sum_y += float(yd.sum())
        sum_y2 += float((yd ** 2).sum())
        for k in names_y:
            w, b, _ = fits[k]
            pred = inputs[k] @ w + b
            acc[k]["se"] += float(((pred - yd) ** 2).sum())
            student = pred.float().transpose(1, 2) * stdev + mean
            acc[k]["scores"].append(window_scores(batch, student, config).cpu())
        for k, (src, dst) in {"x_to_z": (xd, zd), "z_to_x": (zd, xd)}.items():
            w, b, _ = fits[k]
            pred = src @ w + b
            r = r2acc[k]
            r[0] += float(((pred - dst) ** 2).sum())
            r[1] = r[1] + dst.reshape(-1, dst.shape[-1]).sum(0)
            r[2] = r[2] + (dst.reshape(-1, dst.shape[-1]) ** 2).sum(0)
            r[3] += dst.shape[0] * dst.shape[1]
    t = torch.cat(teacher_scores).numpy()
    var_y = sum_y2 / n_el - (sum_y / n_el) ** 2
    validation = {}
    for k in names_y:
        mse = acc[k]["se"] / n_el
        validation[k] = {"normalized_mse_vs_teacher": mse, "r2_vs_teacher": 1 - mse / var_y,
                         "score_spearman_vs_teacher": float(spearmanr(t, torch.cat(acc[k]["scores"]).numpy())[0])}
    r2 = {}
    for k, (se, s1, s2, cnt) in r2acc.items():
        sst = float((s2 - s1 ** 2 / cnt).sum())
        r2[k] = 1 - se / sst
    teacher_on_x = {}
    se_id, cnt_id = 0.0, 0
    for _, _, x, y, _, _, _ in triples(core, valid_values, vstarts, VALIDATION_MASK_SEED, config.seq_len, device):
        se_id += float(((x.double() - y.double()) ** 2).sum())
        cnt_id += y.numel()
    teacher_on_x["identity_mse"] = se_id / cnt_id
    teacher_on_x["identity_r2"] = 1 - (se_id / cnt_id) / var_y

    test_x = test.drop(columns="label")
    labels = test.label.to_numpy().astype(np.int64)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns,
                              index=fit_part.index)

    def evaluate(model):
        model = model.to(device).eval()
        learner.model = model
        learner.train_data_loader = anomaly_detection_data_provider(
            normalized, batch_size=config.batch_size, win_size=config.seq_len, step=1, mode="train")
        learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
        fix_random_seed(1000 + seed)
        with original.aggregation("device"), redirect_stdout(io.StringIO()):
            alarms, scores = learner.detect_label(test_x)
        return np.asarray(next(iter(alarms.values()))), np.asarray(scores)

    w, b, _ = fits["z_to_x"]
    featinput = build_linear(core, config, w.T.float().cpu(), b.float().cpu())
    alarms, scores = evaluate(featinput)
    np.savez_compressed(OUT / f"featinput_{name}_s{seed}_outputs.npz", alarms=alarms, scores=scores, labels=labels)
    test_metrics = {"featinput": metrics(labels, alarms, scores)}
    replay = LinearCATCH(config, dz)
    replay.load_state_dict(lin)
    ra, rs = evaluate(replay)
    saved_linear = folder / "linear_outputs.npz"
    ref = np.load(saved_linear if saved_linear.exists() else folder / "F2_linear_outputs.npz")
    check["linear_replay_matches_saved_outputs"] = bool(np.array_equal(ref["alarms"], ra)
                                                        and np.allclose(ref["scores"], rs, rtol=1e-5, atol=1e-6))

    record = {"dataset": name, "seed": seed, "feature_dim": int(dz), "seq_len": int(L), "fit_rows": int(stats["n"]),
              "ridge_lambda_first_last": {k: v[2] for k, v in fits.items()}, "consistency": check,
              "validation_vs_teacher": validation, "validation_r2_between_inputs": r2, "teacher_vs_input": teacher_on_x,
              "teacher_target_variance": var_y, "test_metrics": test_metrics}
    with target_json.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print("WHY_FITS_PASS", name, seed, json.dumps({"check": check, "val": validation, "r2": r2,
                                                    "test": test_metrics}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
