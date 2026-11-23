"""Fresh-process measurement for slr-exec: python measure_h.py <dataset> <seed> <arm> <official|harness>.

Same scope as measure.py (saved model, scaler, training-score loader; gate.measure = warm-up + 3 seeded
detect_label calls). Adds the thresholds actually used, host peak RSS, state bytes and MACs per window.
Outputs go to runs/<dataset>/seed<k>/slr_exec/ and are never overwritten.
"""

import resource
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from gate import CATCH_MODULE, ROOT, LinearCATCH, load_unit, measure, metrics, save_json, train_val_split
from harness import IMPLEMENTATIONS
from ts_benchmark.baselines.utils import anomaly_detection_data_provider


def load_arm(folder, arm, config):
    def state(file):
        return torch.load(folder / file, map_location="cpu", weights_only=False)

    if arm == "original":
        model = CATCH_MODULE.CATCHModel(config)
        model.load_state_dict(state("original.pt")["state_dict"])
    elif arm == "linear":
        saved = state("linear.pt")["state_dict"]
        model = LinearCATCH(config, saved["decoder.weight"].shape[1])
        model.load_state_dict(saved)
    elif arm in ("qv", "slrf"):
        from stage2 import QVCATCH
        model = QVCATCH(config)
        model.load_state_dict(state(f"{arm}.pt")["state_dict"])
    elif arm == "slra1":
        from slr_variants import A1CATCH
        saved = state("slra1.pt")
        model = A1CATCH(config, saved["continuous"])
        model.load_state_dict(saved["state_dict"])
    elif arm == "qvpaper":
        from qv_paper import QVPaperCATCH
        saved = state("qvpaper.pt")
        model = QVPaperCATCH(saved["seq_len"], saved["channels"])
        model.load_state_dict(saved["state_dict"])
    elif arm in ("lindelta", "linperch"):
        from highch import ChannelLinearCATCH
        saved = state(f"{arm}.pt")
        model = ChannelLinearCATCH(config, saved["channels"], saved["latent_width"])
        model.load_state_dict(saved["state_dict"])
    else:
        raise ValueError(arm)
    return model


def state_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def macs_per_window(model, window):
    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        model(window)
    return counter.get_total_flops() // 2


def main(name, seed, arm, implementation):
    folder = ROOT / "runs" / name / f"seed{seed}"
    out = folder / "slr_exec"
    out.mkdir(exist_ok=True)
    target, outputs_path = out / f"MEASURE_{arm}_{implementation}.json", out / f"{arm}_{implementation}_outputs.npz"
    for path in (target, outputs_path):
        if path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(1)
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = IMPLEMENTATIONS[implementation](**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    del saved
    model = load_arm(folder, arm, learner.config).cuda().eval()
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())

    thresholds, percentile = [], np.percentile

    def recording_percentile(*args, **kwargs):
        value = percentile(*args, **kwargs)
        thresholds.append(float(value))
        return value

    np.percentile = recording_percentile
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() / 2**20
    try:
        (alarms, scores), cost = measure(learner, model, test.drop(columns="label"), 1000 + seed)
    finally:
        np.percentile = percentile
    if len(set(thresholds)) != 1:
        raise AssertionError(f"Thresholds differ across repeated calls: {thresholds}")
    cost.update({"resident_before_call_mib": resident,
                 "host_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                 "state_bytes": state_bytes(model),
                 "gpu": torch.cuda.get_device_name(0)})
    first = torch.as_tensor(learner.scaler.transform(test.drop(columns="label").values[:learner.config.seq_len]),
                            dtype=torch.float32, device="cuda").unsqueeze(0)
    cost["macs_per_window"] = int(macs_per_window(model, first))
    np.savez_compressed(outputs_path, alarms=alarms, scores=scores)
    save_json(target, {"dataset": name, "seed": seed, "arm": arm, "implementation": implementation,
                       "threshold": thresholds[0], "calls": len(thresholds), "cost": cost,
                       "metrics": metrics(labels, alarms, scores)})
    print("MEASURE_H_PASS", name, seed, arm, implementation, round(cost["seconds_median"], 4),
          round(cost["peak_allocated_mib"], 1), cost["parameters"], cost["state_bytes"], cost["macs_per_window"],
          round(cost["host_peak_rss_gib"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
