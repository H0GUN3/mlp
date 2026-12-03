"""slr-measure 2: SLR-I fit time split (PROTOCOL.md section slr-measure).

python fit_split.py <dataset> <seed> <rep>  -> analysis/slr_measure/FIT_SPLIT_<dataset>_s<seed>_r<rep>.json

Same computation as stage2.fit_qv (20,000 fit windows x mask seeds 17100-17102, teacher batch 128), timed in phases:
(a) teacher forward, (b) gram/cross accumulation, (c) closed-form solve. GPU is synchronized at every phase boundary.
No model file is written; the solved weights are compared with the saved qv.pt.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402

from gate import FIT_MASK_SEEDS, FIT_WINDOWS, load_unit, train_val_split, window_starts  # noqa: E402
from stage2 import load_original  # noqa: E402

OUT = Path(__file__).resolve().parent


def main(name, seed, rep):
    torch.set_num_threads(1)
    target = OUT / f"FIT_SPLIT_{name}_s{seed}_r{rep}.json"
    if target.exists():
        raise FileExistsError(target)
    device = torch.device("cuda")
    sync = torch.cuda.synchronize
    folder, learner, core = load_original(name, seed, device)
    frame, split = load_unit(name)
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    values = learner.scaler.transform(fit_part.values)
    L = learner.config.seq_len
    captured = {}

    def norm_hook(_m, args, output):
        if args[1] == "norm":
            captured["input"] = output.detach().transpose(1, 2)

    def target_hook(_m, args):
        if args[1] == "denorm":
            captured["target"] = args[0].detach().transpose(1, 2)

    core.revin_layer.register_forward_hook(norm_hook)
    core.revin_layer.register_forward_pre_hook(target_hook)
    t_teacher = t_accum = 0.0
    sync()
    began = time.perf_counter()
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    starts = window_starts(len(values), L, FIT_WINDOWS)
    n, sx, sy, xtx, xty = 0, 0.0, 0.0, 0.0, 0.0
    with torch.inference_mode():
        for mask_seed in FIT_MASK_SEEDS:
            torch.manual_seed(mask_seed)
            for b in range(0, len(starts), 128):
                sync()
                t0 = time.perf_counter()
                batch = torch.stack([tensor[i:i + L] for i in starts[b:b + 128]])
                core(batch)
                sync()
                t1 = time.perf_counter()
                x = captured["input"].reshape(-1, L).double()
                y = captured["target"].reshape(-1, L).double()
                sx, sy, xtx, xty = sx + x.sum(0), sy + y.sum(0), xtx + x.T @ x, xty + x.T @ y
                n += len(x)
                sync()
                t2 = time.perf_counter()
                t_teacher += t1 - t0
                t_accum += t2 - t1
    t3 = time.perf_counter()
    mean_x, mean_y = sx / n, sy / n
    gram = xtx - n * torch.outer(mean_x, mean_x)
    cross = xty - n * torch.outer(mean_x, mean_y)
    ridge = max(float(torch.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=device), cross)
    bias = mean_y - mean_x @ weights
    sync()
    t_solve = time.perf_counter() - t3
    total = time.perf_counter() - began
    saved = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    record = {"dataset": name, "seed": seed, "rep": rep, "fit_windows_per_mask": int(len(starts)),
              "mask_seeds": list(FIT_MASK_SEEDS), "teacher_forwards": int(len(starts)) * len(FIT_MASK_SEEDS),
              "pairs": n, "teacher_seconds": t_teacher, "accumulate_seconds": t_accum, "solve_seconds": t_solve,
              "total_seconds": total, "other_seconds": total - t_teacher - t_accum - t_solve,
              "weight_max_abs_diff_vs_saved": float((weights.T.float().cpu() - saved["decoder.weight"]).abs().max()),
              "bias_max_abs_diff_vs_saved": float((bias.float().cpu() - saved["decoder.bias"]).abs().max()),
              "gpu": torch.cuda.get_device_name(0)}
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("FIT_SPLIT_PASS", json.dumps(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
