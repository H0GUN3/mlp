"""slr-measure 6: batch-1 latency per window (PROTOCOL.md "보조 측정 6·7").

python latency1.py <dataset> <gpu|cpu> <threads>  -> analysis/slr_measure/LAT1_<dataset>_<device>_t<threads>.json
GPU: CATCH, CATCH+SLR, SLR-I, QV-LD. CPU: SLR-I only. 100 warm-up + 1,024 measured consecutive step-1 test windows.
Per window: (a) host->device copy, (b) model forward, (c) official score (aggregation 'device'), (d) score->host,
synchronized at every boundary. model = (b), common = (a)+(c)+(d), total = (a)..(d).
"""

import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gate import CATCH_MODULE, load_unit, original, window_scores  # noqa: E402
from measure_h import load_arm  # noqa: E402

OUT = Path(__file__).resolve().parent
WARMUP, MEASURED = 100, 1024


def stats(values):
    a = np.asarray(values) * 1e3
    return {"median_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)), "mean_ms": float(a.mean())}


def main(name, device_name, threads):
    target = OUT / f"LAT1_{name}_{device_name}_t{threads}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(threads)
    device = torch.device("cuda" if device_name == "gpu" else "cpu")
    on_gpu = device.type == "cuda"

    def sync():
        if on_gpu:
            torch.cuda.synchronize()

    folder = ROOT / "runs" / name / "seed0"
    frame, split = load_unit(name)
    test = frame.iloc[split:].drop(columns="label")
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    del saved
    config = learner.config
    L = config.seq_len
    values = learner.scaler.transform(test.values[:WARMUP + MEASURED + L - 1]).astype(np.float32)
    windows = [torch.from_numpy(values[i:i + L]).unsqueeze(0) for i in range(WARMUP + MEASURED)]
    arms = ("original", "linear", "qv", "qvpaper") if on_gpu else ("qv",)
    record = {"dataset": name, "device": device_name, "threads": torch.get_num_threads(), "seed": 0,
              "warmup": WARMUP, "measured": MEASURED, "arms": {}}
    for arm in arms:
        model = load_arm(folder, arm, config).to(device).eval()
        torch.manual_seed(1000)
        parts = {"copy_in": [], "model": [], "score": [], "copy_out": [], "total": []}
        with torch.inference_mode(), original.aggregation("device"), redirect_stdout(io.StringIO()):
            for i, host in enumerate(windows):
                sync()
                t0 = time.perf_counter()
                x = host.to(device)
                sync()
                t1 = time.perf_counter()
                output = model(x)[0]
                sync()
                t2 = time.perf_counter()
                score = window_scores(x, output, config)
                sync()
                t3 = time.perf_counter()
                score.cpu()
                t4 = time.perf_counter()
                if i >= WARMUP:
                    parts["copy_in"].append(t1 - t0)
                    parts["model"].append(t2 - t1)
                    parts["score"].append(t3 - t2)
                    parts["copy_out"].append(t4 - t3)
                    parts["total"].append(t4 - t0)
        common = [a + b + c for a, b, c in zip(parts["copy_in"], parts["score"], parts["copy_out"])]
        record["arms"][arm] = {"model": stats(parts["model"]), "common": stats(common), "total": stats(parts["total"]),
                               "copy_in": stats(parts["copy_in"]), "score": stats(parts["score"]),
                               "copy_out": stats(parts["copy_out"])}
        del model
        if on_gpu:
            torch.cuda.empty_cache()
    record["gpu"] = torch.cuda.get_device_name(0) if on_gpu else None
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("LAT1_PASS", name, device_name, threads,
          json.dumps({a: {k: round(v["median_ms"], 3) for k, v in r.items() if k in ("model", "common", "total")}
                      for a, r in record["arms"].items()}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
