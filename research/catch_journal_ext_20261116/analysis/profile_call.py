"""Axis 4: profile one warm detect_label call (CalIt2 seed 0, original vs linear) to locate time outside the network forward."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from gate import CATCH_MODULE, LinearCATCH, ROOT, load_unit, original, train_val_split  # noqa: E402
from ts_benchmark.baselines.utils import anomaly_detection_data_provider  # noqa: E402
from ts_benchmark.utils.random_utils import fix_random_seed  # noqa: E402


def learner_for(arm, folder, frame, split):
    saved = torch.load(folder / "original.pt", map_location="cpu", weights_only=False)
    learner = CATCH_MODULE.CATCH(**saved["config"])
    vars(learner.scaler).update(saved["scaler"])
    if arm == "original":
        model = CATCH_MODULE.CATCHModel(learner.config)
        model.load_state_dict(saved["state_dict"])
    else:
        state = torch.load(folder / "linear.pt", map_location="cpu", weights_only=False)["state_dict"]
        model = LinearCATCH(learner.config, state["decoder.weight"].shape[1])
        model.load_state_dict(state)
    model = model.cuda().eval()
    fit_part, _ = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    normalized = pd.DataFrame(learner.scaler.transform(fit_part.values), columns=fit_part.columns, index=fit_part.index)
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len, step=1, mode="train")
    learner.model = model
    learner.early_stopping = SimpleNamespace(check_point=model.state_dict())
    return learner


def main():
    torch.set_num_threads(1)
    frame, split = load_unit("CalIt2")
    test = frame.iloc[split:].drop(columns="label")
    folder = ROOT / "runs" / "CalIt2" / "seed0"
    out = {}
    for arm in ("original", "linear"):
        learner = learner_for(arm, folder, frame, split)
        for _ in range(2):
            fix_random_seed(1000)
            with original.aggregation("device"), redirect_stdout(io.StringIO()):
                learner.detect_label(test)
        torch.cuda.synchronize()
        fix_random_seed(1000)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with original.aggregation("device"), redirect_stdout(io.StringIO()):
                learner.detect_label(test)
            torch.cuda.synchronize()
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
        cuda_table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12)
        out[arm] = {"by_cpu": table, "by_cuda": cuda_table}
        del learner
        torch.cuda.empty_cache()
    target = Path(__file__).resolve().parent / "PROFILE_CalIt2.txt"
    target.write_text("\n\n".join(f"=== {arm} by self CPU\n{v['by_cpu']}\n=== {arm} by self CUDA\n{v['by_cuda']}"
                                  for arm, v in out.items()))
    print("PROFILE_PASS", target)


if __name__ == "__main__":
    main()
