"""catch-why-msl gap split (post-hoc clue, uses test labels): python why_msl_gap.py -> MSL_GAP.json

Per-channel point errors on the non-overlapping test windows (analysis/score_decomp/MSL_s<k>_<arm>_perchannel.npy and
analysis/why/MSL_s<k>_<variant>_perchannel.npy). Score = channel mean, as in the official path. For each arm, replace
one block of its per-channel errors with the original's (channel 0, channels 1-54, non-constant channel-windows,
constant channel-windows) and report the AUROC/AP change as a share of the original-minus-arm gap.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from gate import load_unit  # noqa: E402

ARMS = ("linear", "qv", "qvmix", "qv_perch", "qv_ch0")


def load(seed, arm):
    path = ROOT / "analysis" / "score_decomp" / f"MSL_s{seed}_{arm}_perchannel.npy"
    if not path.exists():
        path = HERE / f"MSL_s{seed}_{arm}_perchannel.npy"
    return np.load(path).astype(np.float64)


def score(labels, matrix):
    s = matrix.mean(1)
    return {"auroc": float(roc_auc_score(labels, s)), "ap": float(average_precision_score(labels, s))}


def main():
    frame, split = load_unit("MSL")
    test = frame.iloc[split:]
    values = test.drop(columns="label").to_numpy(dtype=np.float64)
    labels_all = test.label.to_numpy().astype(np.int64)
    width = 192
    count = len(values) // width
    windows = values[: count * width].reshape(count, width, -1)
    const = np.repeat(windows.var(1) == 0, width, axis=0)
    labels = labels_all[: count * width]
    channels = const.shape[1]
    ch0 = np.zeros_like(const)
    ch0[:, 0] = True
    blocks = {"ch0": ch0, "bin": ~ch0, "nonconst": ~const, "const": const,
              "ch0_nonconst": ch0 & ~const, "bin_nonconst": ~ch0 & ~const}
    out = {"windows": count, "channels": channels, "anomaly_points": int(labels.sum()),
           "const_cell_fraction": float(const.mean()), "const_cell_fraction_bin": float(const[:, 1:].mean()),
           "ch0_const_fraction": float(const[:, 0].mean()),
           "anomaly_point_fraction_with_nonconst_bin": float((~const[labels == 1, 1:]).any(1).mean()),
           "normal_point_fraction_with_nonconst_bin": float((~const[labels == 0, 1:]).any(1).mean()),
           "seeds": {}}
    for seed in range(3):
        ref = load(seed, "original")
        rec = {"original": score(labels, ref),
               "original_score_share": {k: float(ref[m].sum() / ref.sum()) for k, m in blocks.items()},
               "arms": {}}
        for arm in ARMS:
            mat = load(seed, arm)
            base = score(labels, mat)
            gap = {k: rec["original"][k] - base[k] for k in base}
            swaps = {}
            for name, mask in blocks.items():
                swapped = np.where(mask, ref, mat)
                s = score(labels, swapped)
                swaps[name] = {k: s[k] for k in s} | {f"{k}_gap_share": (s[k] - base[k]) / gap[k] if gap[k] else None
                                                      for k in s}
            rec["arms"][arm] = {"base": base, "gap_to_original": gap, "swap_in_original": swaps,
                                "abs_diff_share": {k: float(np.abs(ref - mat)[m].sum() / np.abs(ref - mat).sum())
                                                   for k, m in blocks.items()}}
        out["seeds"][seed] = rec
    mean = {}
    for arm in ARMS:
        mean[arm] = {"base": {k: float(np.mean([out["seeds"][s]["arms"][arm]["base"][k] for s in range(3)]))
                              for k in ("auroc", "ap")},
                     "swap": {b: {k: float(np.mean([out["seeds"][s]["arms"][arm]["swap_in_original"][b][k]
                                                    for s in range(3)])) for k in ("auroc", "ap")} for b in blocks}}
    mean["original"] = {k: float(np.mean([out["seeds"][s]["original"][k] for s in range(3)])) for k in ("auroc", "ap")}
    out["mean"] = mean
    (HERE / "MSL_GAP.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k != "seeds"}, indent=1))


if __name__ == "__main__":
    main()
