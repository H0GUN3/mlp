"""slr-measure 5: CATCH INT8 post-training quantization reference (PROTOCOL.md section slr-measure).

python int8_catch.py <dataset> <seed> [fp32]  -> analysis/slr_measure/INT8_<dataset>_s<seed>[_fp32check].json
Fake quantization on FP32 kernels (no INT8 kernel, so no timing): every nn.Linear weight per-output-channel symmetric
INT8, every nn.Linear input per-tensor affine UINT8 from min/max over 1,000 fit windows (mask seed 17100, no labels).
FFT, attention einsums, softmax, norms, RevIN and the score stay FP32. 'fp32' runs the same path without quantization
and compares with the saved harness outputs of the original model.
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

from gate import (CATCH_MODULE, VALIDATION_MASK_SEED, VALIDATION_WINDOWS, load_unit, metrics, original,  # noqa: E402
                  train_val_split, window_scores, window_starts)
from harness import IMPLEMENTATIONS  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent
CALIBRATION_WINDOWS = 1000
CALIBRATION_MASK_SEED = 17100


def main(name, seed, fp32_check):
    target = OUT / (f"INT8_{name}_s{seed}" + ("_fp32check" if fp32_check else "") + ".json")
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    folder = ROOT / "runs" / name / f"seed{seed}"
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = IMPLEMENTATIONS["harness"](**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    model = CATCH_MODULE.CATCHModel(learner.config)
    model.load_state_dict(saved["state_dict"])
    del saved
    model = model.to(device).eval()
    config = learner.config
    L = config.seq_len
    fit_part, valid_part = train_val_split(train.drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_tensor = torch.as_tensor(learner.scaler.transform(valid_part.values), dtype=torch.float32, device=device)
    valid_starts = window_starts(len(valid_tensor), L, VALIDATION_WINDOWS)

    def validation_scores():
        torch.manual_seed(VALIDATION_MASK_SEED)
        scores = []
        with torch.inference_mode():
            for b in range(0, len(valid_starts), 128):
                batch = torch.stack([valid_tensor[i:i + L] for i in valid_starts[b:b + 128]])
                scores.append(window_scores(batch, model(batch)[0], config).cpu())
        return torch.cat(scores).numpy()

    teacher_validation_scores = validation_scores()
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    linear_weight_ids = {id(m.weight) for m in linears.values()}
    fp32_parameters = {}
    for n, p in model.named_parameters():
        if id(p) not in linear_weight_ids:
            owner = n.rsplit(".", 1)[0]
            fp32_parameters[owner] = fp32_parameters.get(owner, 0) + p.numel()

    linear_macs = {n: 0 for n in linears}

    def count_hook(n):
        def hook(module, args):
            linear_macs[n] += args[0].numel() // module.in_features * module.in_features * module.out_features
        return hook

    handles = [m.register_forward_pre_hook(count_hook(n)) for n, m in linears.items()]
    one = torch.as_tensor(fit_values[:L], dtype=torch.float32, device=device).unsqueeze(0)
    with torch.inference_mode():
        model(one)
    for h in handles:
        h.remove()

    record = {"dataset": name, "seed": seed, "fp32_check": fp32_check, "linear_layers": len(linears),
              "linear_macs_per_window": int(sum(linear_macs.values())),
              "quantized_modules": {n: {"in": m.in_features, "out": m.out_features, "weight_params": m.weight.numel(),
                                         "macs_per_window": int(linear_macs[n])} for n, m in linears.items()},
              "fp32_parameters_by_module": fp32_parameters,
              "fp32_operations": ["torch.fft.fft (input)", "torch.fft.ifft (head)", "attention einsums q.k^T, attn.v, "
                                  "q_norm.k_norm", "softmax", "LayerNorm", "RevIN", "channel mask", "all biases",
                                  "score (time MSE + frequency criterion FFTs)"],
              "parameters": sum(p.numel() for p in model.parameters()),
              "fp32_bytes": sum(p.numel() * 4 for p in model.parameters())}

    if not fp32_check:
        ranges = {n: [float("inf"), float("-inf")] for n in linears}

        def range_hook(n):
            def hook(_m, args):
                ranges[n][0] = min(ranges[n][0], float(args[0].min()))
                ranges[n][1] = max(ranges[n][1], float(args[0].max()))
            return hook

        handles = [m.register_forward_pre_hook(range_hook(n)) for n, m in linears.items()]
        tensor = torch.as_tensor(fit_values, dtype=torch.float32, device=device)
        starts = window_starts(len(fit_values), L, CALIBRATION_WINDOWS)
        torch.manual_seed(CALIBRATION_MASK_SEED)
        with torch.inference_mode():
            for b in range(0, len(starts), 128):
                model(torch.stack([tensor[i:i + L] for i in starts[b:b + 128]]))
        for h in handles:
            h.remove()

        weight_error = {}
        with torch.no_grad():
            for n, m in linears.items():
                w = m.weight
                scale = (w.abs().amax(dim=1) / 127.5).clamp_min(1e-12)
                q = torch.fake_quantize_per_channel_affine(w, scale.float(), torch.zeros_like(scale, dtype=torch.int32), 0, -128, 127)
                weight_error[n] = float((q - w).abs().max() / w.abs().max().clamp_min(1e-12))
                w.copy_(q)

        def act_hook(n):
            low, high = min(ranges[n][0], 0.0), max(ranges[n][1], 0.0)
            scale = max((high - low) / 255.0, 1e-12)
            zero = int(min(max(round(-low / scale), 0), 255))

            def hook(_m, args):
                return (torch.fake_quantize_per_tensor_affine(args[0], scale, zero, 0, 255),) + tuple(args[1:])
            return hook

        for n, m in linears.items():
            m.register_forward_pre_hook(act_hook(n))
        quantized_weights = sum(m.weight.numel() for m in linears.values())
        scales = sum(m.out_features for m in linears.values())
        record.update({"calibration_windows": int(len(starts)), "activation_ranges": ranges,
                       "max_relative_weight_error": max(weight_error.values()),
                       "quantized_weight_params": int(quantized_weights),
                       "int8_bytes": int(quantized_weights * 1 + scales * 4
                                         + (record["parameters"] - quantized_weights) * 4)})

    student_validation_scores = validation_scores()
    record["D3_score_spearman_vs_fp32"] = float(spearmanr(teacher_validation_scores, student_validation_scores)[0])
    record["validation_windows"] = int(len(valid_starts))

    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=config.batch_size, win_size=L, step=1, mode="train")
    learner.model = model
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
    fix_random_seed(1000 + seed)
    with original.aggregation("device"), redirect_stdout(io.StringIO()):
        alarms, scores = learner.detect_label(test.drop(columns="label"))
    alarms, scores = np.asarray(next(iter(alarms.values()))), np.asarray(scores)
    reference = np.load(folder / "slr_exec" / "original_harness_outputs.npz")
    record["matches_fp32_harness_outputs"] = bool(np.array_equal(alarms, reference["alarms"])
                                                  and np.allclose(scores, reference["scores"], rtol=1e-4, atol=1e-6))
    record["max_abs_score_diff_vs_fp32"] = float(np.max(np.abs(scores - reference["scores"])))
    record["metrics"] = metrics(labels, alarms, scores)
    record["fp32_metrics"] = json.loads((folder / "slr_exec" / "MEASURE_original_harness.json").read_text())["metrics"]
    record["timing"] = "not measured: INT8 unsupported (fake quantization runs on FP32 kernels)"
    np.savez_compressed(OUT / (target.stem + "_outputs.npz"), alarms=alarms, scores=scores)
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("INT8_PASS", name, seed, fp32_check, json.dumps({k: record[k] for k in ("matches_fp32_harness_outputs", "D3_score_spearman_vs_fp32", "metrics")}),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "fp32")
