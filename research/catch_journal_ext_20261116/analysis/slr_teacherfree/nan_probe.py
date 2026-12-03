"""Locate the NaN source in SMD mean0 train-span scoring: python nan_probe.py <dataset> <arm>.

Walks the same train loader the official detect_label uses (fit part, step 1), computes the official window score
per batch, and for the first batch holding a NaN reports which channel and time point produced a zero-error patch
(the 0/0 in frequency_criterion's main_loss.sum(1) / non_zero_cnt).
"""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from gate import CATCH_MODULE, ROOT, load_unit, train_val_split
from harness import IMPLEMENTATIONS
from measure_tf import load_arm
from ts_benchmark.baselines.utils import anomaly_detection_data_provider


def main(name, arm):
    folder = ROOT / "runs" / name / "seed0"
    frame, split = load_unit(name)
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = IMPLEMENTATIONS["harness"](**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    config = learner.config
    model = load_arm(folder, arm, config).cuda().eval()
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns,
                              index=fit_part.index)
    loader = anomaly_detection_data_provider(normalized, batch_size=config.batch_size,
                                             win_size=config.seq_len, step=1, mode="train")
    temporal = torch.nn.MSELoss(reduction="none")
    frequency = CATCH_MODULE.frequency_criterion(config)
    seen = 0
    with torch.inference_mode():
        for batch_x, _ in loader:
            batch = batch_x.float().cuda()
            output = model(batch)[0]
            freq = frequency(batch, output)
            temp = torch.mean(temporal(batch, output), dim=-1)
            score = (temp + config.score_lambda * torch.mean(freq, dim=-1))
            if torch.isnan(score).any():
                bad = torch.nonzero(torch.isnan(freq))
                b, t, c = (int(x) for x in bad[0])
                error = (batch - output)[b, :, c]
                window = batch[b, :, c]
                print("first NaN at global window", seen + b, "time", t, "channel", c, flush=True)
                print("window value range", float(window.min()), float(window.max()),
                      "| window std", float(window.std()))
                print("error: max abs", float(error.abs().max()), "| zeros", int((error == 0).sum()), "of",
                      error.numel())
                patches = error.unfold(0, config.inference_patch_size, config.inference_patch_stride)
                patch_zero = (patches == 0).all(dim=1)
                print("patches with all-zero error", int(patch_zero.sum()), "of", int(patches.shape[0]))
                covering = [i for i in range(patches.shape[0])
                            if i <= t < i + config.inference_patch_size]
                print("patches covering time", t, ":", len(covering),
                      "| all zero-error:", bool(patch_zero[covering].all()))
                print("output sample", float(output[b, t, c]), "batch sample", float(batch[b, t, c]),
                      "| float32 guard survives:", float(output[b, t, c]) != float(batch[b, t, c]))
                print("NaN_PROBE_FOUND", flush=True)
                return
            seen += len(batch)
    print("NAN_PROBE_CLEAN windows", seen, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
