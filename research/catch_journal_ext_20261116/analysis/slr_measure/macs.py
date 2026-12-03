"""slr-measure 4: MACs counting scope (PROTOCOL.md section slr-measure).

python macs.py <dataset>  -> analysis/slr_measure/MACS_<dataset>.json   (seed 0 models, CPU, one test window)
Rule: 1 MAC = one multiply-add. Matmul/linear/einsum = FlopCounterMode / 2. One complex 1-D FFT of length N =
2.5 N log2 N MACs (FFTW 5 N log2 N flop convention / 2), real inputs counted as complex. Elementwise ops are not counted.
FFT calls are logged by wrapping torch.fft.fft/ifft, so the counted transforms are the ones the code actually runs.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from gate import CATCH_MODULE, load_unit, train_val_split  # noqa: E402
from measure_h import load_arm  # noqa: E402
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention  # noqa: E402

OUT = Path(__file__).resolve().parent
ARMS = ("original", "linear", "qv", "qvpaper")
FFT_LOG = []
_fft, _ifft = torch.fft.fft, torch.fft.ifft


def fft_macs(length):
    return 2.5 * length * math.log2(length)


def logged(function, kind):
    def wrapper(values, *args, **kwargs):
        dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
        length = values.shape[dim]
        FFT_LOG.append((kind, length, values.numel() // length))
        return function(values, *args, **kwargs)
    return wrapper


def logged_fft_macs(start):
    return sum(count * fft_macs(length) for _, length, count in FFT_LOG[start:])


def main(name):
    target = OUT / f"MACS_{name}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    torch.fft.fft, torch.fft.ifft = logged(_fft, "fft"), logged(_ifft, "ifft")
    folder = ROOT / "runs" / name / "seed0"
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    config = learner.config
    L = config.seq_len
    window = torch.as_tensor(learner.scaler.transform(test.drop(columns="label").values[:L]), dtype=torch.float32).unsqueeze(0)
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    windows_per_call = {"fit": len(fit_part) - L + 1, "test": len(test) - L + 1}
    windows_per_call["total"] = windows_per_call["fit"] + 2 * windows_per_call["test"]

    criterion = CATCH_MODULE.frequency_criterion(config)
    start = len(FFT_LOG)
    with torch.inference_mode():
        criterion(window, window + 0.01)
    score = {"fft_macs": logged_fft_macs(start), "fft_calls": FFT_LOG[start:]}

    record = {"dataset": name, "channels": int(window.shape[-1]), "seq_len": L, "windows_per_call": windows_per_call,
              "score_per_window": score, "arms": {}}
    for arm in ARMS:
        model = load_arm(folder, arm, config).eval()
        attention_names = {n for n, m in model.named_modules() if isinstance(m, c_Attention)}
        start = len(FFT_LOG)
        counter = FlopCounterMode(display=False)
        with torch.inference_mode(), counter:
            model(window)
        total = counter.get_total_flops() // 2
        model_fft = logged_fft_macs(start)
        counts = counter.get_flop_counts()
        by_op = {str(op): int(v) // 2 for op, v in counts["Global"].items()}
        attention_bmm = sum(int(v) // 2 for key, ops in counts.items()
                            if key != "Global" and key.split(".", 1)[-1] in attention_names
                            for op, v in ops.items() if "bmm" in str(op))
        record["arms"][arm] = {
            "flopcounter_macs": int(total),
            "flopcounter_macs_by_op": by_op,
            "of_which_attention_einsum_macs": attention_bmm,
            "attention_modules": len(attention_names),
            "model_fft_macs": model_fft,
            "model_fft_calls": FFT_LOG[start:],
            "model_macs_with_fft": total + model_fft,
            "model_plus_score_macs": total + model_fft + score["fft_macs"],
            "per_call_model_plus_score_macs": (total + model_fft + score["fft_macs"]) * windows_per_call["total"],
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        del model
    with target.open("x") as f:
        json.dump(record, f, indent=2, default=list)
    print("MACS_PASS", name, json.dumps({a: {k: v for k, v in r.items() if "calls" not in k} for a, r in record["arms"].items()}),
          "score_fft", score["fft_macs"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
