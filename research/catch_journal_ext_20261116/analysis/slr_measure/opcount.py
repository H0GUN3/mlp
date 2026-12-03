"""slr-measure 7: per-window operation mix and memory-access estimate (PROTOCOL.md "보조 측정 6·7").

python opcount.py <dataset>  -> analysis/slr_measure/OPCOUNT_<dataset>.json   (seed 0, CPU, batch 1)
Every aten op executed by model forward + score for one test window is classified: MAC ops (mm/addmm/bmm/baddbmm/
convolution, multiply-adds), FFT ops (2.5 N log2 N per 1-D transform), view ops (schema returns a non-writing alias:
no data movement, not counted) and all other ops (one operation per output element). Memory bytes = input + output
tensor bytes of every non-view op (no cache reuse, no fusion: an upper bound).
"""

import io
import json
import math
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

from gate import CATCH_MODULE, load_unit, original, window_scores  # noqa: E402
from measure_h import load_arm  # noqa: E402

OUT = Path(__file__).resolve().parent
ARMS = ("original", "linear", "qv", "qvpaper")
MAC_OPS = {"mm", "addmm", "bmm", "baddbmm", "convolution"}
FFT_OPS = {"_fft_r2c", "_fft_c2c", "_fft_c2r"}


def tensors(tree):
    return [t for t in tree_flatten(tree)[0] if isinstance(t, torch.Tensor)]


def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def is_view(func):
    return any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns)


def mac_count(name, args, out):
    if name == "mm":
        (m, k), n = args[0].shape, args[1].shape[1]
        return m * k * n
    if name == "addmm":
        (m, k), n = args[1].shape, args[2].shape[1]
        return m * k * n
    if name == "bmm":
        (b, m, k), n = args[0].shape, args[1].shape[2]
        return b * m * k * n
    if name == "baddbmm":
        (b, m, k), n = args[1].shape, args[2].shape[2]
        return b * m * k * n
    weight = args[1]
    return out.numel() * weight[0].numel()


def fft_macs(args):
    x, dims = args[0], args[1]
    length = math.prod(x.shape[d] for d in dims)
    transforms = x.numel() // length
    return transforms * sum(2.5 * x.shape[d] * math.log2(x.shape[d]) * (length // x.shape[d]) for d in dims)


class Counter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.macs = 0
        self.fft = 0.0
        self.elementwise = defaultdict(int)
        self.bytes = defaultdict(int)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if is_view(func):
            return out
        moved = nbytes(tensors((args, kwargs))) + nbytes(tensors(out))
        if name in MAC_OPS:
            self.macs += mac_count(name, args, out)
            self.bytes["mac"] += moved
        elif name in FFT_OPS:
            self.fft += fft_macs(args)
            self.bytes["fft"] += moved
        else:
            self.elementwise[name] += sum(t.numel() for t in tensors(out))
            self.bytes["elementwise"] += moved
        return out

    def snapshot(self):
        ew = sum(self.elementwise.values())
        total = self.macs + self.fft + ew
        return {"macs": self.macs, "fft_macs": self.fft, "elementwise_ops": ew,
                "elementwise_by_op": dict(sorted(self.elementwise.items(), key=lambda kv: -kv[1])),
                "mac_ratio": self.macs / total if total else None,
                "bytes": dict(self.bytes), "bytes_total": sum(self.bytes.values())}


def main(name):
    target = OUT / f"OPCOUNT_{name}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    folder = ROOT / "runs" / name / "seed0"
    frame, split = load_unit(name)
    test = frame.iloc[split:].drop(columns="label")
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    del saved
    config = learner.config
    window = torch.as_tensor(learner.scaler.transform(test.values[:config.seq_len]), dtype=torch.float32).unsqueeze(0)
    macs_ref = json.loads((OUT / f"MACS_{name}.json").read_text())
    record = {"dataset": name, "channels": int(window.shape[-1]), "batch": 1, "arms": {}}
    for arm in ARMS:
        model = load_arm(folder, arm, config).eval()
        counter = Counter()
        torch.manual_seed(1000)
        with torch.no_grad(), original.aggregation("device"), redirect_stdout(io.StringIO()):
            with counter:
                output = model(window)[0]
            model_part = counter.snapshot()
            counter.reset()
            with counter:
                window_scores(window, output, config)
            score_part = counter.snapshot()
        ref = macs_ref["arms"][arm]
        record["arms"][arm] = {"model": model_part, "score": score_part,
                               "check_macs_equals_flopcounter": model_part["macs"] == ref["flopcounter_macs"],
                               "check_model_fft_equals_macs_json": abs(model_part["fft_macs"] - ref["model_fft_macs"]) < 1e-6,
                               "check_score_fft_equals_macs_json": abs(score_part["fft_macs"] - macs_ref["score_per_window"]["fft_macs"]) < 1e-6,
                               "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}
        del model
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    summary = {a: {"model_mac_ratio": round(r["model"]["mac_ratio"], 4), "score_mac_ratio": r["score"]["mac_ratio"],
                   "checks": [r["check_macs_equals_flopcounter"], r["check_model_fft_equals_macs_json"],
                              r["check_score_fft_equals_macs_json"]]} for a, r in record["arms"].items()}
    print("OPCOUNT_PASS", name, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
