"""catch-why H3: where Linear's extra time over QV goes. python why_profile.py <dataset> <seed> -> PROFILE_<dataset>_s<seed>.json

Same loaders as code/cost_breakdown.py (train 80% fit part, test, thre). Each loop moves the batch to the GPU and copies the
model output back to the CPU per batch, which mimics the per-batch synchronization of detect_label. CUDA events split the
Linear forward into the frozen feature extractor (RevIN norm, FFT, patching, embedding, channel transformer) and the head
(shared linear decoder + RevIN denorm). Wall times are medians of 3 passes after 1 warm-up pass.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gate import CATCH_MODULE, LinearCATCH, load_unit, train_val_split  # noqa: E402
from stage2 import QVCATCH  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402

OUT = Path(__file__).resolve().parent


def split_forward(model, values, events):
    config = model.config
    events[0].record()
    batch, _, channels = values.shape
    spectrum = torch.fft.fft(model.revin_layer(values, "norm").permute(0, 2, 1))
    real = spectrum.real.unfold(-1, config.patch_size, config.patch_stride).permute(0, 2, 1, 3)
    imag = spectrum.imag.unfold(-1, config.patch_size, config.patch_stride).permute(0, 2, 1, 3)
    patches = real.shape[1]
    joined = torch.cat((real.reshape(batch * patches, channels, -1), imag.reshape(batch * patches, channels, -1)), -1)
    hidden, _, _ = model.transformer(model.embedding(joined), model.mask_generator(joined))
    hidden = hidden.reshape(batch, patches, channels, -1).permute(0, 2, 1, 3).flatten(-2)
    events[1].record()
    out = model.revin_layer(model.decoder(hidden).transpose(1, 2), "denorm")
    events[2].record()
    return out


def run(loaders, device, step, seed):
    fix_random_seed(seed)
    torch.cuda.synchronize()
    began = time.perf_counter()
    with torch.no_grad():
        for loader in loaders:
            for batch_x, _ in loader:
                step(batch_x.float().to(device)).cpu()
    torch.cuda.synchronize()
    return time.perf_counter() - began


def main(name, seed):
    target = OUT / f"PROFILE_{name}_s{seed}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    folder = ROOT / "runs" / name / f"seed{seed}"
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    config = learner.config
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    scaled_train = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns)
    scaled_test = pd.DataFrame(learner.scaler.transform(test.drop(columns="label").values))
    loaders = [anomaly_detection_data_provider(scaled_train, batch_size=config.batch_size, win_size=config.seq_len,
                                               step=1, mode="train")]
    loaders += [anomaly_detection_data_provider(scaled_test, batch_size=config.batch_size, win_size=config.seq_len,
                                                step=1, mode=mode) for mode in ("test", "thre")]
    state = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
    linear = LinearCATCH(config, state["decoder.weight"].shape[1])
    linear.load_state_dict(state)
    linear = linear.to(device).eval()
    qv = QVCATCH(config)
    qv.load_state_dict(torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"])
    qv = qv.to(device).eval()

    steps = {"data_only": lambda x: x, "qv_forward": lambda x: qv(x)[0], "linear_forward": lambda x: linear(x)[0]}
    walls = {}
    for key, step in steps.items():
        run(loaders, device, step, 1000 + seed)
        walls[key] = float(np.median([run(loaders, device, step, 1000 + seed) for _ in range(3)]))

    pending = []

    def timed(x):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        pending.append(events)
        return split_forward(linear, x, events)

    run(loaders, device, timed, 1000 + seed)
    pending.clear()
    run(loaders, device, timed, 1000 + seed)
    torch.cuda.synchronize()
    extractor_ms = sum(e[0].elapsed_time(e[1]) for e in pending)
    head_ms = sum(e[1].elapsed_time(e[2]) for e in pending)

    with torch.no_grad():
        probe = next(iter(loaders[0]))[0].float().to(device)
        torch.manual_seed(17300)
        reference = linear(probe)[0]
        torch.manual_seed(17300)
        check = split_forward(linear, probe, [torch.cuda.Event(enable_timing=True) for _ in range(3)])
    same = bool(torch.allclose(reference, check, rtol=1e-5, atol=1e-5))

    measured = {arm: json.loads((folder / f"MEASURE_{arm}.json").read_text())["cost"]["seconds_median"]
                for arm in ("linear", "qv")}
    record = {"dataset": name, "seed": seed, "windows_per_loader": [len(l.dataset) for l in loaders],
              "batches": len(pending), "wall_seconds_median": walls,
              "linear_gpu_seconds": {"extractor": extractor_ms / 1000, "head": head_ms / 1000},
              "split_forward_matches_model": same, "detect_label_seconds_median": measured,
              "derived": {"linear_minus_qv_detect_label": measured["linear"] - measured["qv"],
                          "linear_minus_qv_forward_loop": walls["linear_forward"] - walls["qv_forward"],
                          "qv_forward_minus_data_only": walls["qv_forward"] - walls["data_only"]}}
    with target.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print("WHY_PROFILE_PASS", json.dumps(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
