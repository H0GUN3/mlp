"""slr-measure 3: D3 for QV-LD, same definition as analysis/slr_check/slr_check.py (PROTOCOL.md section slr-measure).

python d3_qvld.py <dataset> <seed>  -> analysis/slr_measure/D3_QVLD_<dataset>_s<seed>.json
Validation windows = last 20% of train, 5,000 windows, mask seed 17110; labels and test data are not read.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gate import VALIDATION_MASK_SEED, VALIDATION_WINDOWS, load_unit, train_val_split, window_scores, window_starts  # noqa: E402
from qv_paper import QVPaperCATCH  # noqa: E402
from stage2 import QVCATCH, input_target_batches, load_original  # noqa: E402

OUT = Path(__file__).resolve().parent


def main(name, seed):
    torch.set_num_threads(1)
    target = OUT / f"D3_QVLD_{name}_s{seed}.json"
    if target.exists():
        raise FileExistsError(target)
    device = torch.device("cuda")
    folder, learner, core = load_original(name, seed, device)
    config = learner.config
    frame, split = load_unit(name)
    _, valid_part = train_val_split(frame.iloc[:split].drop(columns="label"), 0.8, None)
    valid = learner.scaler.transform(valid_part.values)
    state = torch.load(folder / "qvpaper.pt", map_location="cpu", weights_only=False)
    student = QVPaperCATCH(state["seq_len"], state["channels"])
    student.load_state_dict(state["state_dict"])
    student = student.to(device).eval()
    slri = QVCATCH(config)
    slri.load_state_dict(torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"])
    slri = slri.to(device).eval()
    slri_scores = []
    starts = window_starts(len(valid), config.seq_len, VALIDATION_WINDOWS)
    teacher_scores, student_scores = [], []
    se = sy = sy2 = 0.0
    count = 0
    for batch, _, _, output in input_target_batches(core, valid, starts, VALIDATION_MASK_SEED, config.seq_len, device):
        with torch.inference_mode():
            predicted = student(batch)[0]
            slri_scores.append(window_scores(batch, slri(batch)[0], config).cpu())
        teacher_scores.append(window_scores(batch, output, config).cpu())
        student_scores.append(window_scores(batch, predicted, config).cpu())
        o = output.double()
        se += float(((predicted.double() - o) ** 2).sum())
        sy += float(o.sum())
        sy2 += float((o ** 2).sum())
        count += o.numel()
    teacher = torch.cat(teacher_scores).numpy()
    rho = float(spearmanr(teacher, torch.cat(student_scores).numpy())[0])
    rho_slri = float(spearmanr(teacher, torch.cat(slri_scores).numpy())[0])
    stored = json.loads((ROOT / "analysis" / "slr_check" / f"CHECK_{name}_s{seed}.json").read_text())["D3_score_spearman"]
    record = {"dataset": name, "seed": seed, "arm": "qvpaper", "validation_windows": int(len(starts)),
              "D3_score_spearman": rho, "slri_D3_recomputed": rho_slri, "slri_D3_stored": stored,
              "output_r2_scaled_space": 1 - se / (sy2 - sy ** 2 / count)}
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("D3_QVLD_PASS", json.dumps(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
