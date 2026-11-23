"""Stage 2 comparison arms: python stage2.py <qv|small> <dataset> <seed>. See ../PROTOCOL.md (Stage 2)."""

import json
import sys
import time

import numpy as np
import torch

from gate import (CATCH_MODULE, ROOT, load_unit, recipe, save_json, train_val_split, window_starts, window_scores,
                  FIT_MASK_SEEDS, FIT_WINDOWS, VALIDATION_MASK_SEED, VALIDATION_WINDOWS)
from scipy.stats import spearmanr
from ts_benchmark.baselines.catch.layers.RevIN import RevIN
from ts_benchmark.utils.random_utils import fix_random_seed


class QVCATCH(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.decoder = torch.nn.Linear(config.seq_len, config.seq_len)

    def forward(self, values):
        normalized = self.revin_layer(values, "norm").transpose(1, 2)
        return self.revin_layer(self.decoder(normalized).transpose(1, 2), "denorm"), None, None


def head_parameters(d_model, patch_num, seq_len):
    nf = 2 * d_model * patch_num
    return 2 * (3 * (nf * nf + nf) + nf * seq_len + seq_len)


def input_target_batches(core, values, starts, seed, width, device):
    captured = {}

    def norm_hook(_module, args, output):
        if args[1] == "norm":
            captured["input"] = output.detach().transpose(1, 2)

    def target_hook(_module, args):
        if args[1] == "denorm":
            captured["target"] = args[0].detach().transpose(1, 2)

    handles = [core.revin_layer.register_forward_hook(norm_hook),
               core.revin_layer.register_forward_pre_hook(target_hook)]
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    try:
        with torch.inference_mode():
            for begin in range(0, len(starts), 128):
                batch = torch.stack([tensor[i:i + width] for i in starts[begin:begin + 128]])
                output = core(batch)[0]
                yield batch, captured["input"], captured["target"], output
    finally:
        for handle in handles:
            handle.remove()


def load_original(name, seed, device):
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    core = CATCH_MODULE.CATCHModel(learner.config)
    core.load_state_dict(saved["state_dict"])
    return folder, learner, core.to(device).eval()


def fit_qv(name, seed):
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    if (folder / "qv.pt").exists():
        raise FileExistsError(folder / "qv.pt")
    frame, split = load_unit(name)
    fit_part, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    config = learner.config
    torch.cuda.synchronize()
    began = time.perf_counter()
    starts = window_starts(len(fit_values), config.seq_len, FIT_WINDOWS)
    n, sx, sy, xtx, xty = 0, 0.0, 0.0, 0.0, 0.0
    for mask_seed in FIT_MASK_SEEDS:
        for _, x, y, _ in input_target_batches(core, fit_values, starts, mask_seed, config.seq_len, device):
            x = x.reshape(-1, x.shape[-1]).double()
            y = y.reshape(-1, y.shape[-1]).double()
            sx, sy, xtx, xty = sx + x.sum(0), sy + y.sum(0), xtx + x.T @ x, xty + x.T @ y
            n += len(x)
    mean_x, mean_y = sx / n, sy / n
    gram = xtx - n * torch.outer(mean_x, mean_x)
    cross = xty - n * torch.outer(mean_x, mean_y)
    ridge = max(float(torch.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=device), cross)
    bias = mean_y - mean_x @ weights
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - began
    model = QVCATCH(config)
    model.revin_layer.load_state_dict(core.revin_layer.state_dict())
    with torch.no_grad():
        model.decoder.weight.copy_(weights.T.float())
        model.decoder.bias.copy_(bias.float())
    model = model.to(device).eval()
    squared, count, teacher_scores, student_scores = 0.0, 0, [], []
    vstarts = window_starts(len(valid_values), config.seq_len, VALIDATION_WINDOWS)
    for batch, x, y, output in input_target_batches(core, valid_values, vstarts, VALIDATION_MASK_SEED,
                                                    config.seq_len, device):
        with torch.inference_mode():
            predicted = model.decoder(x)
            squared += float(((predicted - y) ** 2).sum())
            count += y.numel()
            student = predicted.transpose(1, 2) * core.revin_layer.stdev + core.revin_layer.mean
            teacher_scores.append(window_scores(batch, output, config).cpu())
            student_scores.append(window_scores(batch, student, config).cpu())
    rho = spearmanr(torch.cat(teacher_scores).numpy(), torch.cat(student_scores).numpy())[0]
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, folder / "qv.pt")
    record = {"arm": "qv", "fit_seconds": fit_seconds, "pairs": n, "ridge": ridge,
              "fidelity": {"normalized_mse": squared / count, "window_score_spearman": float(rho)}}
    save_json(folder / "FIT_qv.json", record)
    print("QV_FIT_PASS", name, seed, record, flush=True)


def train_small(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    if (folder / "small.pt").exists():
        raise FileExistsError(folder / "small.pt")
    config = recipe(name)
    patch_num = int((config["seq_len"] - config["patch_size"]) / config["patch_stride"] + 1)
    linear_width = config["cf_dim"] * patch_num * config["seq_len"] + config["seq_len"]
    d_model = 1
    while head_parameters(d_model * 2, patch_num, config["seq_len"]) <= linear_width:
        d_model *= 2
    config["d_model"] = d_model
    frame, split = load_unit(name)
    train = frame.iloc[:split]
    torch.set_num_threads(1)
    fix_random_seed(seed)
    learner = CATCH_MODULE.CATCH(**config)
    torch.cuda.synchronize()
    began = time.perf_counter()
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        learner.detect_fit(train.drop(columns="label"), train[["label"]])
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - began
    state = {k: v.detach().cpu().clone() for k, v in learner.early_stopping.check_point.items()}
    torch.save({"state_dict": state, "scaler": vars(learner.scaler), "config": vars(learner.config)}, folder / "small.pt")
    record = {"arm": "small", "d_model": d_model, "train_seconds": train_seconds,
              "best_validation_mse": float(learner.early_stopping.val_loss_min),
              "parameters": sum(v.numel() for v in state.values()),
              "head_parameters": head_parameters(d_model, patch_num, config["seq_len"]),
              "linear_decoder_parameters": linear_width}
    save_json(folder / "FIT_small.json", record)
    print("SMALL_TRAIN_PASS", name, seed, record, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    {"qv": fit_qv, "small": train_small}[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
