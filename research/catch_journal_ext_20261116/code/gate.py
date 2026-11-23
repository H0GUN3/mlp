"""Gate run: train official-config CATCH for one (dataset, seed), fit the shared linear reconstructor, measure both.

Usage: python gate.py <dataset> <seed>   (dataset = CSV stem in ../data, e.g. CalIt2, GECCO)
Outputs go to ../runs/<dataset>/seed<seed>/ and are never overwritten. See ../PROTOCOL.md.
"""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import shlex
import sys
import time
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
EFF = ROOT.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(EFF))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import experiment as original
from ts_benchmark.baselines.utils import train_val_split
from ts_benchmark.utils.random_utils import fix_random_seed
from ts_benchmark.baselines.catch.layers.RevIN import RevIN
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention, c_Transformer

VENDOR = original.VENDOR
CATCH_MODULE = original.CATCH_MODULE
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
from affiliation.generics import convert_vector_to_events
from affiliation.metrics import pr_from_events

FIT_WINDOWS = 20000
VALIDATION_WINDOWS = 5000
FIT_MASK_SEEDS = (17100, 17101, 17102)
VALIDATION_MASK_SEED = 17110
MEASURED_PASSES = 3


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)


def recipe(name):
    script = VENDOR / f"scripts/multivariate_detection/detect_label/{name}_script/CATCH.sh"
    args = shlex.split(script.read_text())
    return json.loads(args[args.index("--model-hyper-params") + 1])


def load_unit(name):
    spec = importlib.util.spec_from_file_location("tab_data_utils", VENDOR / "ts_benchmark/data/utils.py")
    if spec is None or spec.loader is None:
        raise ImportError("TAB data utilities not found.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = module.read_data(str(ROOT / "data" / f"{name}.csv")).reset_index(drop=True)
    meta = pd.read_csv(ROOT / "data/DETECT_META.csv")
    row = meta.loc[meta.file_name == f"{name}.csv"]
    if len(row) != 1:
        raise ValueError(f"Split row for {name} is not unique.")
    split = int(row.iloc[0].train_lens)
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
        raise ValueError("Nonfinite values need an explicit policy.")
    return frame, split


def attention_without_aux(self, x, attn_mask=None):
    batch, channels, _ = x.shape

    def heads(projection):
        return projection(x).reshape(batch, channels, self.heads, self.dim_head).transpose(1, 2)

    q, k, v = heads(self.to_q), heads(self.to_k), heads(self.to_v)
    scores = torch.einsum("b h i d, b h j d -> b h i j", q, k)
    if attn_mask is not None:
        bias = torch.where(attn_mask == 0, -math.log(1e10), 0)
        scores = scores * attn_mask.unsqueeze(1) + bias.unsqueeze(1)
    attention = self.attend(scores * (1 / self.d_k))
    output = torch.einsum("b h i j, b h j d -> b h i d", attention, v)
    output = output.transpose(1, 2).reshape(batch, channels, -1)
    return self.to_out(output), attention, scores.new_zeros(())


class LinearCATCH(torch.nn.Module):
    def __init__(self, config, latent_width):
        super().__init__()
        self.config = config
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.mask_generator = channel_mask_generator(config.patch_size, config.c_in)
        self.embedding = torch.nn.Sequential(torch.nn.Linear(2 * config.patch_size, config.cf_dim),
                                             torch.nn.Dropout(config.dropout))
        self.transformer = c_Transformer(config.cf_dim, config.e_layers, config.n_heads, config.head_dim,
                                         config.d_ff, config.dropout, regular_lambda=config.regular_lambda,
                                         temperature=config.temperature)
        self.decoder = torch.nn.Linear(latent_width, config.seq_len)
        for module in self.transformer.modules():
            if isinstance(module, c_Attention):
                module.forward = MethodType(attention_without_aux, module)

    def forward(self, values):
        batch, _, channels = values.shape
        spectrum = torch.fft.fft(self.revin_layer(values, "norm").permute(0, 2, 1))
        real = spectrum.real.unfold(-1, self.config.patch_size, self.config.patch_stride).permute(0, 2, 1, 3)
        imag = spectrum.imag.unfold(-1, self.config.patch_size, self.config.patch_stride).permute(0, 2, 1, 3)
        patches = real.shape[1]
        joined = torch.cat((real.reshape(batch * patches, channels, -1),
                            imag.reshape(batch * patches, channels, -1)), -1)
        hidden, _, _ = self.transformer(self.embedding(joined), self.mask_generator(joined))
        hidden = hidden.reshape(batch, patches, channels, -1).permute(0, 2, 1, 3).flatten(-2)
        normalized = self.decoder(hidden).transpose(1, 2)
        return self.revin_layer(normalized, "denorm"), None, None


def build_linear(core, config, weight, bias):
    model = LinearCATCH(config, weight.shape[1])
    model.revin_layer.load_state_dict(core.revin_layer.state_dict())
    model.mask_generator.load_state_dict(core.mask_generator.state_dict())
    model.embedding.load_state_dict(core.frequency_transformer.to_patch_embedding.state_dict())
    model.transformer.load_state_dict(core.frequency_transformer.transformer.state_dict())
    with torch.no_grad():
        model.decoder.weight.copy_(weight)
        model.decoder.bias.copy_(bias)
    return model


def window_starts(length, width, limit):
    count = length - width + 1
    if count <= limit:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, limit).round().astype(np.int64))


def teacher_batches(core, values, starts, seed, width, device):
    captured = {}

    def latent_hook(_module, args):
        h = args[0].detach()
        patches = h.shape[0] // captured["batch"]
        captured["latent"] = h.reshape(captured["batch"], patches, values.shape[1], -1).permute(0, 2, 1, 3).flatten(-2)

    def target_hook(_module, args):
        if args[1] == "denorm":
            captured["target"] = args[0].detach().transpose(1, 2)

    handles = [core.frequency_transformer.mlp_head.register_forward_pre_hook(latent_hook),
               core.revin_layer.register_forward_pre_hook(target_hook)]
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    try:
        with torch.inference_mode():
            for begin in range(0, len(starts), 128):
                chunk = starts[begin:begin + 128]
                batch = torch.stack([tensor[i:i + width] for i in chunk])
                captured["batch"] = len(chunk)
                output = core(batch)[0]
                yield batch, captured["latent"], captured["target"], output
    finally:
        for handle in handles:
            handle.remove()


def fit_linear(core, values, config, device):
    starts = window_starts(len(values), config.seq_len, FIT_WINDOWS)
    n, sx, sy, xtx, xty = 0, None, None, None, None
    for seed in FIT_MASK_SEEDS:
        for _, latent, target, _ in teacher_batches(core, values, starts, seed, config.seq_len, device):
            x = latent.reshape(-1, latent.shape[-1]).double()
            y = target.reshape(-1, target.shape[-1]).double()
            if xtx is None:
                sx, sy = x.sum(0), y.sum(0)
                xtx, xty = x.T @ x, x.T @ y
            else:
                sx, sy, xtx, xty = sx + x.sum(0), sy + y.sum(0), xtx + x.T @ x, xty + x.T @ y
            n += len(x)
    mean_x, mean_y = sx / n, sy / n
    gram = xtx - n * torch.outer(mean_x, mean_x)
    cross = xty - n * torch.outer(mean_x, mean_y)
    ridge = max(float(torch.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=gram.device), cross)
    bias = mean_y - mean_x @ weights
    return weights.T.float(), bias.float(), {"pairs": n, "windows_per_mask": int(len(starts)), "ridge": ridge}


def window_scores(batch, output, config):
    temporal = torch.mean((batch - output) ** 2, dim=-1)
    frequency = torch.mean(CATCH_MODULE.frequency_criterion(config)(batch, output), dim=-1)
    return (temporal + config.score_lambda * frequency).mean(-1)


def fidelity(core, linear, values, config, device):
    starts = window_starts(len(values), config.seq_len, VALIDATION_WINDOWS)
    squared, count, teacher_scores, student_scores = 0.0, 0, [], []
    for batch, latent, target, output in teacher_batches(core, values, starts, VALIDATION_MASK_SEED,
                                                         config.seq_len, device):
        with torch.inference_mode():
            predicted = linear.decoder(latent)
            squared += float(((predicted - target) ** 2).sum())
            count += target.numel()
            student = predicted.transpose(1, 2) * core.revin_layer.stdev + core.revin_layer.mean
            teacher_scores.append(window_scores(batch, output, config).cpu())
            student_scores.append(window_scores(batch, student, config).cpu())
    rho = spearmanr(torch.cat(teacher_scores).numpy(), torch.cat(student_scores).numpy())[0]
    return {"normalized_mse": squared / count, "window_score_spearman": float(rho), "windows": int(len(starts))}


def assert_same_features(core, linear, values, config, device):
    starts = window_starts(len(values), config.seq_len, 16)[:16]
    batch, latent, _, _ = next(iter(teacher_batches(core, values, starts, 17200, config.seq_len, device)))
    seen = []
    handle = linear.decoder.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach()))
    torch.manual_seed(17200)
    try:
        with torch.inference_mode():
            linear(batch)
    finally:
        handle.remove()
    torch.testing.assert_close(seen[0], latent, rtol=1e-5, atol=1e-5)


def pad(values, total):
    return np.pad(np.asarray(values), (0, total - len(values)), constant_values=0)


def metrics(labels, alarms, scores):
    scores, alarms = pad(scores, len(labels)), pad(alarms, len(labels))
    precision, recall, f1, _ = precision_recall_fscore_support(labels, alarms, average="binary", zero_division=0)
    affiliation = pr_from_events(convert_vector_to_events(alarms), convert_vector_to_events(labels), (0, len(labels)))
    ap, ar = float(affiliation["precision"]), float(affiliation["recall"])
    return {"auroc": float(roc_auc_score(labels, scores)), "ap": float(average_precision_score(labels, scores)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "aff_precision": ap, "aff_recall": ar, "aff_f1": 2 * ap * ar / (ap + ar) if ap + ar else 0.0}


def measure(learner, model, test, inference_seed):
    learner.model = model
    learner.early_stopping.check_point = model.state_dict()
    records, outputs = [], None
    for repetition in range(MEASURED_PASSES + 1):
        fix_random_seed(inference_seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with original.aggregation("device"), redirect_stdout(io.StringIO()):
            began = time.perf_counter()
            alarms, scores = learner.detect_label(test)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - began
        current = (np.asarray(next(iter(alarms.values()))), np.asarray(scores))
        if outputs is not None and not (np.array_equal(current[0], outputs[0]) and np.allclose(current[1], outputs[1])):
            raise AssertionError("Repeated seeded calls disagree.")
        outputs = current
        if repetition:
            records.append({"seconds": seconds, "peak_allocated": torch.cuda.max_memory_allocated()})
    return outputs, {"seconds_median": float(np.median([r["seconds"] for r in records])),
                     "peak_allocated_mib": max(r["peak_allocated"] for r in records) / 2**20,
                     "passes": records,
                     "parameters": sum(p.numel() for p in model.parameters())}


def main(name, seed):
    out = ROOT / "runs" / name / f"seed{seed}"
    if out.exists():
        raise FileExistsError(f"Preserve existing run {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    config = recipe(name)
    log = {"dataset": name, "seed": seed, "recipe": config, "train_rows": split, "test_rows": len(test),
           "channels": frame.shape[1] - 1, "test_anomaly_ratio": float(labels.mean()), "gpu": torch.cuda.get_device_name(0)}

    fix_random_seed(seed)
    learner = CATCH_MODULE.CATCH(**config)
    torch.cuda.synchronize()
    began = time.perf_counter()
    with redirect_stdout(io.StringIO()):
        learner.detect_fit(train.drop(columns="label"), train[["label"]])
    torch.cuda.synchronize()
    log["train_seconds"] = time.perf_counter() - began
    log["best_validation_mse"] = float(learner.early_stopping.val_loss_min)
    core = learner.model
    core.load_state_dict(learner.early_stopping.check_point)
    core.eval()
    original_state = {k: v.detach().cpu().clone() for k, v in learner.early_stopping.check_point.items()}
    torch.save({"state_dict": original_state, "scaler": vars(learner.scaler), "config": vars(learner.config)},
               out / "original.pt")

    features = train.drop(columns="label")
    fit_part, valid_part = train_val_split(features, 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    torch.cuda.synchronize()
    began = time.perf_counter()
    weight, bias, fit_info = fit_linear(core, fit_values, learner.config, device)
    torch.cuda.synchronize()
    fit_info["fit_seconds"] = time.perf_counter() - began
    linear = build_linear(core, learner.config, weight, bias).to(device).eval()
    assert_same_features(core, linear, valid_values, learner.config, device)
    log["linear_fit"] = fit_info
    log["fidelity"] = fidelity(core, linear, valid_values, learner.config, device)
    torch.save({"state_dict": {k: v.cpu() for k, v in linear.state_dict().items()}}, out / "linear.pt")

    test_features = test.drop(columns="label")
    arms = {}
    for arm, model in (("original", core), ("linear", linear)):
        (alarms, scores), cost = measure(learner, model, test_features, 1000 + seed)
        np.savez_compressed(out / f"{arm}_outputs.npz", alarms=alarms, scores=scores, labels=labels)
        arms[arm] = {"metrics": metrics(labels, alarms, scores), "cost": cost}
        learner.model = core
        torch.cuda.empty_cache()
    log["arms"] = arms
    save_json(out / "RESULT.json", log)
    o, s = arms["original"], arms["linear"]
    print("GATE_RUN_PASS", name, seed,
          {k: (round(o["metrics"][k], 4), round(s["metrics"][k], 4)) for k in ("auroc", "ap", "f1", "aff_f1")},
          "sec", round(o["cost"]["seconds_median"], 3), round(s["cost"]["seconds_median"], 3),
          "MiB", round(o["cost"]["peak_allocated_mib"], 1), round(s["cost"]["peak_allocated_mib"], 1),
          "params", o["cost"]["parameters"], s["cost"]["parameters"], "fidelity", log["fidelity"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
