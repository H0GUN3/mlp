"""Fresh-process cost measurement for one saved arm: python measure.py <dataset> <seed> <original|linear>.

Only the saved model, its scaler and the training-score loader are resident, matching the paper's scope.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from gate import (CATCH_MODULE, ROOT, build_linear, load_unit, measure, metrics, save_json, train_val_split,
                  LinearCATCH)
from ts_benchmark.baselines.utils import anomaly_detection_data_provider


def main(name, seed, arm):
    folder = ROOT / "runs" / name / f"seed{seed}"
    target = folder / f"MEASURE_{arm}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    saved = torch.load(folder / ("small.pt" if arm == "small" else "original.pt"), map_location="cpu",
                       weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    if arm in ("original", "small"):
        model = CATCH_MODULE.CATCHModel(learner.config)
        model.load_state_dict(saved["state_dict"])
    elif arm.startswith("f1"):
        from f1 import build
        model = build(arm, learner.config,
                      torch.load(folder / f"{arm.removesuffix('v2')}.pt", map_location="cpu",
                                 weights_only=False)["state_dict"])
    elif arm == "qvmix":
        from f2 import QVMixCATCH
        model = QVMixCATCH(learner.config)
        model.load_state_dict(torch.load(folder / "qvmix.pt", map_location="cpu", weights_only=False)["state_dict"])
    elif arm in ("lindelta", "linperch"):
        from highch import ChannelLinearCATCH
        saved_arm = torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=False)
        model = ChannelLinearCATCH(learner.config, saved_arm["channels"], saved_arm["latent_width"])
        model.load_state_dict(saved_arm["state_dict"])
    elif arm == "qv":
        from stage2 import QVCATCH
        model = QVCATCH(learner.config)
        model.load_state_dict(torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"])
    else:
        state = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
        model = LinearCATCH(learner.config, state["decoder.weight"].shape[1])
        model.load_state_dict(state)
    del saved
    model = model.cuda().eval()
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() / 2**20
    (alarms, scores), cost = measure(learner, model, test.drop(columns="label"), 1000 + seed)
    cost["resident_before_call_mib"] = resident
    reference_path = folder / f"{arm}_outputs.npz"
    if reference_path.exists():
        reference = np.load(reference_path)
        cost["matches_gate_outputs"] = bool(np.array_equal(reference["alarms"], alarms)
                                            and np.allclose(reference["scores"], scores, rtol=1e-5, atol=1e-6))
    else:
        np.savez_compressed(reference_path, alarms=alarms, scores=scores, labels=labels)
        cost["matches_gate_outputs"] = None
    save_json(target, {"dataset": name, "seed": seed, "arm": arm, "cost": cost,
                       "metrics": metrics(labels, alarms, scores)})
    print("MEASURE_PASS", name, seed, arm, round(cost["seconds_median"], 4), round(cost["peak_allocated_mib"], 1),
          cost["parameters"], "match", cost["matches_gate_outputs"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
