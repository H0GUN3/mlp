"""F2b: python f2b.py <dataset> <seed>. Fits our Linear head on a saved original (no retraining) and scores it once."""

import sys
import time

import torch

from gate import (CATCH_MODULE, ROOT, assert_same_features, build_linear, fidelity, fit_linear, load_unit,
                  save_json, train_val_split)
from f2 import score


def main(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    if (folder / "linear.pt").exists() or (folder / "F2b_RESULT.json").exists():
        raise FileExistsError(folder)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    core = CATCH_MODULE.CATCHModel(learner.config)
    core.load_state_dict(saved["state_dict"])
    del saved
    core = core.to(device).eval()
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    torch.cuda.synchronize()
    began = time.perf_counter()
    weight, bias, info = fit_linear(core, fit_values, learner.config, device)
    torch.cuda.synchronize()
    info["fit_seconds"] = time.perf_counter() - began
    linear = build_linear(core, learner.config, weight, bias).to(device).eval()
    assert_same_features(core, linear, valid_values, learner.config, device)
    info["fidelity"] = fidelity(core, linear, valid_values, learner.config, device)
    info["parameters"] = sum(p.numel() for p in linear.parameters())
    torch.save({"state_dict": {k: v.cpu() for k, v in linear.state_dict().items()}}, folder / "linear.pt")
    del core, linear
    torch.cuda.empty_cache()
    record = {"dataset": name, "seed": seed, "linear_fit": info,
              "metrics": {"linear": score(name, seed, folder, "linear", device)}}
    save_json(folder / "F2b_RESULT.json", record)
    print("F2B_PASS", name, seed, record, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
