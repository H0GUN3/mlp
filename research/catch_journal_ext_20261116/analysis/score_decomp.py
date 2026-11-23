"""Axes 2-3: per-channel errors on test scoring windows; score-variant and channel-swap diagnostics (test labels = post-hoc clues only).

Usage: python score_decomp.py <dataset> <seed> <arm,arm,...>
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from gate import CATCH_MODULE, LinearCATCH, ROOT, load_unit  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent / "score_decomp"


def build(arm, folder, config):
    if arm == "original":
        model = CATCH_MODULE.CATCHModel(config)
        model.load_state_dict(torch.load(folder / "original.pt", map_location="cpu", weights_only=False)["state_dict"])
        return model
    state = torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=False)["state_dict"]
    if arm == "linear":
        model = LinearCATCH(config, state["decoder.weight"].shape[1])
    elif arm == "qv":
        from stage2 import QVCATCH
        model = QVCATCH(config)
    elif arm == "qvmix":
        from f2 import QVMixCATCH
        model = QVMixCATCH(config)
    else:
        from f1 import build as build_f1
        return build_f1(arm, config, state)
    model.load_state_dict(state)
    return model


def channel_errors(model, windows, config, seed):
    criterion = CATCH_MODULE.frequency_criterion(config)
    temporal, frequency = [], []
    fix_random_seed(1000 + seed)
    with torch.no_grad():
        for start in range(0, len(windows), 64):
            batch = windows[start:start + 64]
            output = model(batch)[0]
            temporal.append(((batch - output) ** 2).cpu())
            frequency.append(torch.nan_to_num(criterion(batch, output)).cpu())
    return torch.cat(temporal).numpy(), torch.cat(frequency).numpy()


def metrics(labels, score):
    return {"auroc": float(roc_auc_score(labels, score)), "ap": float(average_precision_score(labels, score))}


def main(name, seed, arms):
    OUT.mkdir(exist_ok=True)
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    config = learner.config
    frame, split = load_unit(name)
    test = frame.iloc[split:]
    values = learner.scaler.transform(test.drop(columns="label").values)
    labels_all = test.label.to_numpy().astype(np.int64)
    width = config.seq_len
    count = len(values) // width
    windows = torch.as_tensor(values[: count * width].reshape(count, width, -1), dtype=torch.float32, device="cuda")
    labels = labels_all[: count * width]
    std2 = windows.var(1, unbiased=False, keepdim=True).expand_as(windows).cpu().numpy().reshape(-1, windows.shape[-1])
    result = {"windows": count, "channels": int(windows.shape[-1]), "anomaly_points": int(labels.sum()), "arms": {}}
    per_channel = {}
    for arm in arms:
        model = build(arm, folder, config).cuda().eval()
        temporal, frequency = channel_errors(model, windows, config, seed)
        del model
        torch.cuda.empty_cache()
        temporal = temporal.reshape(-1, temporal.shape[-1])
        frequency = frequency.reshape(-1, frequency.shape[-1])
        combined = temporal + config.score_lambda * frequency
        per_channel[arm] = combined
        shape = combined / np.maximum(std2, 1e-12)
        variants = {"official": combined.mean(1), "temporal_only": temporal.mean(1), "frequency_only": frequency.mean(1),
                    "channel_max": combined.max(1), "shape_only_no_scale": shape.mean(1),
                    "lambda_0.5": (temporal + 0.5 * frequency).mean(1)}
        result["arms"][arm] = {k: metrics(labels, v) for k, v in variants.items()}
        np.save(OUT / f"{name}_s{seed}_{arm}_perchannel.npy", combined.astype(np.float32))
    result["window_variance_only"] = metrics(labels, std2.mean(1))
    if "original" in per_channel and len(per_channel) > 1:
        reference = per_channel["original"]
        for arm, combined in per_channel.items():
            if arm == "original":
                continue
            base = metrics(labels, combined.mean(1))
            gains = []
            for c in range(combined.shape[1]):
                swapped = combined.copy()
                swapped[:, c] = reference[:, c]
                gains.append(metrics(labels, swapped.mean(1))["auroc"] - base["auroc"])
            order = np.argsort(gains)[::-1]
            share = np.abs(reference - combined).sum(0)
            result[f"swap_{arm}"] = {"base_auroc": base["auroc"],
                                     "top_channels": [[int(c), round(float(gains[c]), 4)] for c in order[:8]],
                                     "sum_positive_gain": float(np.sum(np.clip(gains, 0, None))),
                                     "abs_diff_share_top8": float(np.sort(share)[::-1][:8].sum() / share.sum())}
    target = OUT / f"{name}_s{seed}.json"
    target.write_text(json.dumps(result, indent=1))
    print("DECOMP_PASS", name, seed, json.dumps(result)[:3000], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","))
