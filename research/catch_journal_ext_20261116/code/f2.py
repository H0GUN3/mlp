"""F2 check: python f2.py <dataset> <seed>. Trains official CATCH, fits QV and QV-mix, scores each arm once."""

from contextlib import redirect_stdout
import io
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from gate import (CATCH_MODULE, ROOT, load_unit, metrics, original as original_module, recipe, save_json,
                  train_val_split, window_starts, FIT_MASK_SEEDS, FIT_WINDOWS)
from stage2 import QVCATCH, fit_qv, input_target_batches
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed


class QVMixCATCH(QVCATCH):
    def __init__(self, config):
        super().__init__(config)
        self.mix = torch.nn.Linear(config.c_in, config.c_in)

    def forward(self, values):
        normalized = self.revin_layer(values, "norm")
        temporal = self.decoder(normalized.transpose(1, 2)).transpose(1, 2)
        return self.revin_layer(temporal + self.mix(normalized), "denorm"), None, None


def train_original(name, seed, folder):
    frame, split = load_unit(name)
    train = frame.iloc[:split]
    fix_random_seed(seed)
    learner = CATCH_MODULE.CATCH(**recipe(name))
    torch.cuda.synchronize()
    began = time.perf_counter()
    with redirect_stdout(io.StringIO()):
        learner.detect_fit(train.drop(columns="label"), train[["label"]])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    state = {k: v.detach().cpu().clone() for k, v in learner.early_stopping.check_point.items()}
    torch.save({"state_dict": state, "scaler": vars(learner.scaler), "config": vars(learner.config)},
               folder / "original.pt")
    record = {"train_seconds": seconds, "best_validation_mse": float(learner.early_stopping.val_loss_min),
              "parameters": sum(v.numel() for v in state.values())}
    del learner
    torch.cuda.empty_cache()
    return record


def fit_mix(name, seed, folder, device):
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    core = CATCH_MODULE.CATCHModel(learner.config)
    core.load_state_dict(saved["state_dict"])
    core = core.to(device).eval()
    qv_state = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    weight, bias = qv_state["decoder.weight"].to(device), qv_state["decoder.bias"].to(device)
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    values = learner.scaler.transform(fit_part.values)
    config = learner.config
    began = time.perf_counter()
    starts = window_starts(len(values), config.seq_len, FIT_WINDOWS)
    n, sx, sy, xtx, xty = 0, 0.0, 0.0, 0.0, 0.0
    for mask_seed in FIT_MASK_SEEDS:
        for _, x, y, _ in input_target_batches(core, values, starts, mask_seed, config.seq_len, device):
            residual = y - (x @ weight.T + bias)
            xs = x.transpose(1, 2).reshape(-1, x.shape[1]).double()
            rs = residual.transpose(1, 2).reshape(-1, x.shape[1]).double()
            sx, sy, xtx, xty = sx + xs.sum(0), sy + rs.sum(0), xtx + xs.T @ xs, xty + xs.T @ rs
            n += len(xs)
    mean_x, mean_y = sx / n, sy / n
    gram = xtx - n * torch.outer(mean_x, mean_x)
    cross = xty - n * torch.outer(mean_x, mean_y)
    ridge = max(float(torch.trace(gram) / len(gram)), 1e-12) * 1e-4
    mix = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=device), cross)
    model = QVMixCATCH(config)
    model.load_state_dict({**qv_state, "mix.weight": mix.T.float().cpu(),
                           "mix.bias": (mean_y - mean_x @ mix).float().cpu()})
    torch.save({"state_dict": model.state_dict()}, folder / "qvmix.pt")
    return {"fit_seconds": time.perf_counter() - began, "rows": n, "ridge": ridge}


def score(name, seed, folder, arm, device):
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    if arm == "original":
        model = CATCH_MODULE.CATCHModel(learner.config)
        model.load_state_dict(saved["state_dict"])
    elif arm == "linear":
        from gate import LinearCATCH
        state = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
        model = LinearCATCH(learner.config, state["decoder.weight"].shape[1])
        model.load_state_dict(state)
    else:
        model = (QVCATCH if arm == "qv" else QVMixCATCH)(learner.config)
        model.load_state_dict(torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=False)["state_dict"])
    del saved
    model = model.to(device).eval()
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.model = model
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
    fix_random_seed(1000 + seed)
    with original_module.aggregation("device"), redirect_stdout(io.StringIO()):
        alarms, scores = learner.detect_label(test.drop(columns="label"))
    alarms, scores = np.asarray(next(iter(alarms.values()))), np.asarray(scores)
    labels = test.label.to_numpy().astype(np.int64)
    np.savez_compressed(folder / f"F2_{arm}_outputs.npz", alarms=alarms, scores=scores, labels=labels)
    del learner, model
    torch.cuda.empty_cache()
    return metrics(labels, alarms, scores)


def main(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "F2_RESULT.json"
    claim = folder / "F2_CLAIM"
    if target.exists() or (folder / "original.pt").exists() or claim.exists():
        raise FileExistsError(folder)
    claim.write_text(str(torch.cuda.get_device_name(0)))
    torch.set_num_threads(1)
    device = torch.device("cuda")
    record = {"dataset": name, "seed": seed, "original_fit": train_original(name, seed, folder)}
    print("F2_TRAINED", name, seed, record["original_fit"], flush=True)
    fit_qv(name, seed)
    record["mix_fit"] = fit_mix(name, seed, folder, device)
    record["metrics"] = {arm: score(name, seed, folder, arm, device) for arm in ("original", "qv", "qvmix")}
    save_json(target, record)
    print("F2_PASS", name, seed, {a: {k: round(v[k], 4) for k in ("auroc", "ap", "f1", "aff_f1")}
                                  for a, v in record["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
