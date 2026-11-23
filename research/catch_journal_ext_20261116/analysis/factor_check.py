"""Label-free check on validation windows (train split, last 20%): how much of the original per-point score is explained
by the window-variance factor vs the shape factor, and the scale ratio of temporal vs frequency error components."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from gate import CATCH_MODULE, ROOT, load_unit, train_val_split  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402


def check(name, seed):
    folder = ROOT / "runs" / name / f"seed{seed}"
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    config = learner.config
    model = CATCH_MODULE.CATCHModel(config)
    model.load_state_dict(saved["state_dict"])
    model = model.cuda().eval()
    frame, split = load_unit(name)
    _, valid = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    values = learner.scaler.transform(valid.values)
    count = len(values) // config.seq_len
    windows = torch.as_tensor(values[: count * config.seq_len].reshape(count, config.seq_len, -1),
                              dtype=torch.float32, device="cuda")
    criterion = CATCH_MODULE.frequency_criterion(config)
    fix_random_seed(2000 + seed)
    with torch.no_grad():
        output = torch.cat([model(windows[i:i + 64])[0] for i in range(0, count, 64)])
        temporal = (windows - output) ** 2
        frequency = torch.nan_to_num(criterion(windows, output))
    variance = windows.var(1, unbiased=False, keepdim=True).expand_as(windows)
    score = (temporal + config.score_lambda * frequency).mean(-1).flatten().cpu().numpy()
    shape = ((temporal + config.score_lambda * frequency) / variance.clamp_min(1e-12)).mean(-1).flatten().cpu().numpy()
    var_factor = variance.mean(-1).flatten().cpu().numpy()
    t = temporal.mean(-1).flatten().cpu().numpy()
    f = frequency.mean(-1).flatten().cpu().numpy()
    return {"windows": count, "spearman_score_vs_variance": float(spearmanr(score, var_factor)[0]),
            "spearman_score_vs_shape": float(spearmanr(score, shape)[0]),
            "temporal_over_frequency_std_ratio": float(t.std() / f.std()),
            "temporal_over_frequency_mean_ratio": float(t.mean() / f.mean()),
            "frequency_share_of_official_score": float((config.score_lambda * f).mean() / score.mean())}


if __name__ == "__main__":
    out = {name: check(name, 0) for name in ("CalIt2", "GECCO", "PSM", "MSL")}
    (Path(__file__).resolve().parent / "FACTOR_CHECK.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        print(name, r, flush=True)
