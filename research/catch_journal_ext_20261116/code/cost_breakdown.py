"""Split the full detect_label time into network forward vs everything else: python cost_breakdown.py <dataset> <seed>."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from gate import CATCH_MODULE, ROOT, LinearCATCH, load_unit, save_json, train_val_split
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed


def forward_seconds(model, loaders, device, seed):
    fix_random_seed(seed)
    torch.cuda.synchronize()
    began = time.perf_counter()
    with torch.no_grad():
        for loader in loaders:
            for batch_x, _ in loader:
                model(batch_x.float().to(device))
    torch.cuda.synchronize()
    return time.perf_counter() - began


def main(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    target = folder / "COST_BREAKDOWN.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    device = torch.device("cuda")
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
    windows = [len(loader.dataset) for loader in loaders]
    original = CATCH_MODULE.CATCHModel(config)
    original.load_state_dict(saved["state_dict"])
    state = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
    linear = LinearCATCH(config, state["decoder.weight"].shape[1])
    linear.load_state_dict(state)
    result = {"windows_per_loader": windows}
    for arm, model in (("original", original), ("linear", linear)):
        model = model.to(device).eval()
        forward_seconds(model, loaders, device, 1000 + seed)
        values = [forward_seconds(model, loaders, device, 1000 + seed) for _ in range(3)]
        result[arm] = {"forward_seconds_median": float(np.median(values)), "forward_seconds": values}
        model.cpu()
        torch.cuda.empty_cache()
    for arm in ("original", "linear"):
        measured = __import__("json").loads((folder / f"MEASURE_{arm}.json").read_text())["cost"]["seconds_median"]
        result[arm]["full_call_seconds_median"] = measured
        result[arm]["non_forward_seconds"] = measured - result[arm]["forward_seconds_median"]
    save_json(target, result)
    print("BREAKDOWN_PASS", name, seed, result, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
