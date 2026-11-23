"""QV-original (QV-원문): Sarfraz et al. ICML 2024 Sec. 4.3 procedure applied to a saved CATCH teacher.

Usage:
  python qv_paper.py check   <dataset> <seed>   # sanity: reproduce saved original outputs, no files written
  python qv_paper.py fit     <dataset> <seed>   # teacher pairs + nn.Linear training -> qvpaper.pt, FIT_qvpaper.json
  python qv_paper.py measure <dataset> <seed>   # fresh-process cost/metrics -> qvpaper_outputs.npz, MEASURE_qvpaper.json
Optional 4th argument for fit/measure: max epochs (default 200 -> arm 'qvpaper'; any other N -> arm 'qvpaper<N>',
PROTOCOL.md section "QV-원문 에포크 상한 민감도").

Rules are fixed in ../PROTOCOL.md, section "정정과 원문 절차 QV 비교 (2026-11-19)". Existing files are never overwritten.
"""

from contextlib import redirect_stdout
import io
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from gate import (CATCH_MODULE, ROOT, load_unit, measure, metrics, original, save_json, train_val_split)
from stage2 import load_original
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed

# QuoVadisTAD (commit 8e2de5a1574d1f8b2b669e2aa81a34fd92bd5b58):
# - quovadis_tad/model_utils/model_def.py L358-360: EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
# - quovadis_tad/model_configs/mlp_small_embedd_32_seq_5.yaml (model: 1_Layer_MLP): epochs 200, adam, lr 0.001, batch 512
MAX_EPOCHS = 200
PATIENCE = 10
LEARNING_RATE = 1e-3
BATCH = 512
VALID_FRACTION = 0.1
SOURCE = {
    "repository": "https://github.com/ssarfraz/QuoVadisTAD",
    "commit": "8e2de5a1574d1f8b2b669e2aa81a34fd92bd5b58",
    "patience": "quovadis_tad/model_utils/model_def.py L358-360: keras.callbacks.EarlyStopping(monitor='val_loss', "
                "patience=10, restore_best_weights=True)",
    "max_epochs": "quovadis_tad/model_configs/mlp_small_embedd_32_seq_5.yaml (model: 1_Layer_MLP, the 1-layer NN "
                  "baseline; optimizer adam, learning_rate 0.001, batch_size 512): epochs 200",
    "not_adopted": "ReduceLROnPlateau(factor 0.9, patience 15) in model_def.py L354-356 is never reached before "
                   "early stopping (patience 10) and is not in the protocol; config weight_decay 1e-4 is not passed "
                   "to the optimizer in model_def.py L257-259 (legacy Adam with learning_rate only).",
}


def arm_name(max_epochs):
    return "qvpaper" if max_epochs == MAX_EPOCHS else f"qvpaper{max_epochs}"


class QVPaperCATCH(torch.nn.Module):
    """L: one fully connected layer 192*C -> 192*C on the scaled input window; no RevIN, no channel sharing."""

    def __init__(self, seq_len, channels):
        super().__init__()
        self.seq_len, self.channels = seq_len, channels
        self.linear = torch.nn.Linear(seq_len * channels, seq_len * channels)

    def forward(self, values):
        return self.linear(values.flatten(1)).view(-1, self.seq_len, self.channels), None, None


def scaled_fit_part(learner, name):
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    return frame, split, fit_part, learner.scaler.transform(fit_part.values)


PAIRS_ON_CPU = "--pairs-on-cpu" in sys.argv  # optional: keep teacher pairs in host memory (SMD size); same values
PAIRS_PREALLOCATE = "--pairs-preallocate" in sys.argv  # optional: preallocated GPU buffers (no list+cat copy); same values


def teacher_pairs(core, values, config, seed, device):
    """All step-1 windows of the training segment in time order (SegLoader 'train' count), eval mode, seed 1000+seed."""
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    count = (len(values) - config.seq_len) // 1 + 1
    if PAIRS_ON_CPU or PAIRS_PREALLOCATE:
        width = config.seq_len * values.shape[1]
        store = device if PAIRS_PREALLOCATE else torch.device("cpu")
        inputs = torch.empty(count, width, dtype=torch.float32, device=store)
        outputs = torch.empty(count, width, dtype=torch.float32, device=store)
        core.eval()
        fix_random_seed(1000 + seed)
        with torch.no_grad():
            for begin in range(0, count, config.batch_size):
                end = min(begin + config.batch_size, count)
                batch = torch.stack([tensor[i:i + config.seq_len] for i in range(begin, end)])
                inputs[begin:end] = batch.flatten(1).to(store)
                outputs[begin:end] = core(batch)[0].flatten(1).to(store)
        return inputs, outputs
    inputs, outputs = [], []
    core.eval()
    fix_random_seed(1000 + seed)
    with torch.no_grad():
        for begin in range(0, count, config.batch_size):
            batch = torch.stack([tensor[i:i + config.seq_len] for i in range(begin, min(begin + config.batch_size, count))])
            inputs.append(batch.flatten(1))
            outputs.append(core(batch)[0].flatten(1))
    return torch.cat(inputs), torch.cat(outputs)


def prepare_learner(learner, model, fit_part):
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())


def check(name, seed):
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    frame, split, fit_part, values = scaled_fit_part(learner, name)
    test = frame.iloc[split:]
    prepare_learner(learner, core, fit_part)
    learner.model = core
    fix_random_seed(1000 + seed)
    with original.aggregation("device"), redirect_stdout(io.StringIO()):
        alarms, scores = learner.detect_label(test.drop(columns="label"))
    alarms, scores = np.asarray(next(iter(alarms.values()))), np.asarray(scores)
    reference = np.load(folder / "original_outputs.npz")
    same = bool(np.array_equal(reference["alarms"], alarms) and np.allclose(reference["scores"], scores, rtol=1e-5, atol=1e-6))
    # Window-level: the same window through the teacher path twice with different RNG states (channel mask is sampled).
    x, y = teacher_pairs(core, values[:learner.config.seq_len + 7],
                         learner.config, seed, device)
    torch.manual_seed(12345)
    with torch.no_grad():
        again = core(x[:1].view(1, learner.config.seq_len, -1))[0].flatten(1)
    print("CHECK", name, seed, "detect_label_matches_original_outputs", same,
          "max_abs_score_diff", float(np.max(np.abs(reference["scores"] - scores))),
          "teacher_window_rng_sensitivity_max_abs", float((again - y[:1]).abs().max()),
          "teacher_output_scale", float(y[:1].abs().mean()), flush=True)
    if not same:
        raise SystemExit("Saved original outputs are not reproduced; stop.")


def fit(name, seed, max_epochs=MAX_EPOCHS):
    arm = arm_name(max_epochs)
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    for target in (f"{arm}.pt", f"FIT_{arm}.json"):
        if (folder / target).exists():
            raise FileExistsError(folder / target)
    config = learner.config
    _, _, _, values = scaled_fit_part(learner, name)
    torch.cuda.synchronize()
    began = time.perf_counter()
    x, y = teacher_pairs(core, values, config, seed, device)
    torch.cuda.synchronize()
    teacher_seconds = time.perf_counter() - began
    del core
    torch.cuda.empty_cache()
    cut = int(round(len(x) * (1 - VALID_FRACTION)))
    x_train, y_train, x_valid, y_valid = x[:cut], y[:cut], x[cut:], y[cut:]

    fix_random_seed(seed)
    model = QVPaperCATCH(config.seq_len, values.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    shuffler = torch.Generator(device="cpu").manual_seed(seed)
    loss_fn = torch.nn.MSELoss()

    def valid_mse():
        model.eval()
        with torch.no_grad():
            total = sum(float(((model.linear(x_valid[i:i + BATCH].to(device)) - y_valid[i:i + BATCH].to(device)) ** 2).sum())
                        for i in range(0, len(x_valid), BATCH))
        model.train()
        return total / y_valid.numel()

    best, best_state, best_epoch, wait, history = float("inf"), None, 0, 0, []
    torch.cuda.synchronize()
    began = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        order = torch.randperm(len(x_train), generator=shuffler).to(device)
        seen, total = 0, 0.0
        for i in range(0, len(order), BATCH):
            index = order[i:i + BATCH].to(x_train.device)  # no-op unless PAIRS_ON_CPU
            optimizer.zero_grad()
            loss = loss_fn(model.linear(x_train[index].to(device)), y_train[index].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss) * len(index)
            seen += len(index)
        val = valid_mse()
        history.append({"epoch": epoch, "train_mse": total / seen, "valid_mse": val})
        if val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - began
    model.load_state_dict(best_state)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "seq_len": config.seq_len, "channels": int(values.shape[1])}, folder / f"{arm}.pt")
    record = {"arm": arm, "dataset": name, "seed": seed, "pairs": int(len(x)), "train_pairs": int(cut),
              "valid_pairs": int(len(x) - cut), "input_dim": int(x.shape[1]),
              "parameters": sum(p.numel() for p in model.parameters()),
              "teacher_seconds": teacher_seconds, "train_seconds": train_seconds,
              "fit_seconds": teacher_seconds + train_seconds, "epochs_run": len(history), "best_epoch": best_epoch,
              "best_valid_mse": best, "stopped_early": len(history) < max_epochs, "history": history,
              "config": {"max_epochs": max_epochs, "patience": PATIENCE, "optimizer": "Adam", "lr": LEARNING_RATE,
                         "batch": BATCH, "valid_fraction": VALID_FRACTION, "split": "chronological, last 10% valid",
                         "init": "torch.nn.Linear default", "training_seed": seed,
                         "teacher_inference_seed": 1000 + seed, "teacher_batch": config.batch_size,
                         "restore_best_weights": True, "source": SOURCE}}
    if PAIRS_PREALLOCATE:
        record["config"]["pairs_storage"] = "preallocated GPU buffers (--pairs-preallocate); same values/order"
    elif PAIRS_ON_CPU:
        record["config"]["pairs_storage"] = "host memory (--pairs-on-cpu); minibatches copied to GPU, same values/order"
    if max_epochs != MAX_EPOCHS:
        record["config"]["max_epochs_note"] = (
            "Sensitivity run (PROTOCOL.md 'QV-원문 에포크 상한 민감도'): cap 100 = epochs in the other "
            "QuoVadisTAD NN configs (MLPmixer, Transformer, gcn_lstm yaml); 'source.max_epochs' describes the main 200 run.")
    save_json(folder / f"FIT_{arm}.json", record)
    print("QVPAPER_FIT_PASS", arm, name, seed, {k: record[k] for k in ("pairs", "epochs_run", "best_epoch", "best_valid_mse",
                                                                    "fit_seconds", "parameters")}, flush=True)


def measure_arm(name, seed, max_epochs=MAX_EPOCHS):
    """Same scope as measure.py (fresh process): saved model, its scaler and the training-score loader only."""
    arm = arm_name(max_epochs)
    folder = ROOT / "runs" / name / f"seed{seed}"
    target = folder / f"MEASURE_{arm}.json"
    reference_path = folder / f"{arm}_outputs.npz"
    for path in (target, reference_path):
        if path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(1)
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    del saved
    state = torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=False)
    model = QVPaperCATCH(state["seq_len"], state["channels"])
    model.load_state_dict(state["state_dict"])
    model = model.cuda().eval()
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    prepare_learner(learner, model, fit_part)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() / 2**20
    (alarms, scores), cost = measure(learner, model, test.drop(columns="label"), 1000 + seed)
    cost["resident_before_call_mib"] = resident
    cost["matches_gate_outputs"] = None
    np.savez_compressed(reference_path, alarms=alarms, scores=scores, labels=labels)
    save_json(target, {"dataset": name, "seed": seed, "arm": arm, "cost": cost,
                       "metrics": metrics(labels, alarms, scores)})
    print("MEASURE_PASS", name, seed, arm, round(cost["seconds_median"], 4), round(cost["peak_allocated_mib"], 1),
          cost["parameters"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    argv = [a for a in sys.argv if a not in ("--pairs-on-cpu", "--pairs-preallocate")]
    extra = [int(argv[4])] if len(argv) > 4 else []
    {"check": check, "fit": fit, "measure": measure_arm}[argv[1]](argv[2], int(argv[3]), *extra)
