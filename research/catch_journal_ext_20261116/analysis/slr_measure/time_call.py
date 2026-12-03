"""slr-measure 1: SLR-I detect_label call time on CPU or GPU with the same harness (PROTOCOL.md section slr-measure).

python time_call.py <dataset> <seed> <cpu|gpu> <threads>  -> analysis/slr_measure/TIME_<dataset>_s<seed>_<device>_t<threads>.json
Scope = measure_h.py (saved model, scaler, training-score loader, harness implementation, aggregation 'device').
"""

import json
import resource
import subprocess
import sys
import time
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gate import load_unit, original, train_val_split  # noqa: E402
from harness import IMPLEMENTATIONS  # noqa: E402
from measure_h import load_arm  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent
LONG_CALL_SECONDS = 600


def host_load():
    top = subprocess.run(["top", "-b", "-n", "2", "-d", "1", "-w", "200"], capture_output=True, text=True).stdout
    last = top.split("\ntop - ")[-1].splitlines()
    header = next(i for i, line in enumerate(last) if line.lstrip().startswith("PID"))
    me = subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
    others = mine = 0.0
    for line in last[header + 1:]:
        cols = line.split()
        if len(cols) < 12:
            continue
        cpu = float(cols[8].replace(",", "."))
        if cols[1] == me:
            mine += cpu
        else:
            others += cpu
    return {"loadavg_1m": float(open("/proc/loadavg").read().split()[0]),
            "other_users_cpu_percent": others, "my_cpu_percent_incl_this": mine}


def main(name, seed, device_name, threads):
    target = OUT / f"TIME_{name}_s{seed}_{device_name}_t{threads}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(threads)
    device = torch.device("cuda" if device_name == "gpu" else "cpu")
    on_gpu = device.type == "cuda"

    def sync():
        if on_gpu:
            torch.cuda.synchronize()

    folder = ROOT / "runs" / name / f"seed{seed}"
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = IMPLEMENTATIONS["harness"](**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    del saved
    learner.device = device
    model = load_arm(folder, "qv", learner.config).to(device).eval()
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.model = model
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
    test_features = test.drop(columns="label")
    reference = np.load(folder / "slr_exec" / "qv_harness_outputs.npz")

    def call():
        fix_random_seed(1000 + seed)
        sync()
        with original.aggregation("device"), redirect_stdout(io.StringIO()):
            began = time.perf_counter()
            alarms, scores = learner.detect_label(test_features)
            sync()
            seconds = time.perf_counter() - began
        alarms, scores = np.asarray(next(iter(alarms.values()))), np.asarray(scores)
        same = bool(np.array_equal(alarms, reference["alarms"])
                    and np.allclose(scores, reference["scores"], rtol=1e-4, atol=1e-6))
        return seconds, same, float(np.max(np.abs(scores - reference["scores"])))

    before = host_load()
    first = call()
    passes = [first]
    long_call = first[0] > LONG_CALL_SECONDS
    cpu_long = long_call and not on_gpu
    for _ in range(0 if cpu_long else 1 if long_call else 3):
        passes.append(call())

    forward_seconds, forward_calls, windows = 0.0, 0, 0
    inner = model.forward

    def timed_forward(values):
        nonlocal forward_seconds, forward_calls, windows
        sync()
        began = time.perf_counter()
        result = inner(values)
        sync()
        forward_seconds += time.perf_counter() - began
        forward_calls += 1
        windows += values.shape[0]
        return result

    model.forward = timed_forward
    instrumented = call()
    model.forward = inner
    after = host_load()
    if cpu_long:
        measured = passes + [instrumented]
    else:
        measured = passes if long_call else passes[1:]

    record = {"dataset": name, "seed": seed, "arm": "qv", "device": device_name, "threads": torch.get_num_threads(),
              "implementation": "harness", "aggregation": "device",
              "rule": ("warm-up + 3 (median of 3)" if not long_call else
                       "CPU first call > 600 s: first + instrumented call (no sync on CPU), both measured" if cpu_long else
                       "first call > 600 s: 2 calls, both measured"),
              "passes_seconds": [p[0] for p in passes], "measured_seconds": [p[0] for p in measured],
              "seconds_median": float(np.median([p[0] for p in measured])),
              "outputs_match_saved_qv_harness": all(p[1] for p in passes + [instrumented]),
              "max_abs_score_diff": max(p[2] for p in passes + [instrumented]),
              "instrumented_call_seconds": instrumented[0], "forward_seconds": forward_seconds,
              "forward_calls": forward_calls, "forward_windows": windows,
              "forward_share_of_instrumented_call": forward_seconds / instrumented[0],
              "host_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
              "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if on_gpu else None,
              "cpu_model": next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
              "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
              "host_before": before, "host_after": after}
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("TIME_CALL_PASS", json.dumps({k: v for k, v in record.items() if k not in ("host_before", "host_after")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
