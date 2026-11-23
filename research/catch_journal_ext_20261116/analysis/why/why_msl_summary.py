"""catch-why-msl summary: FITS_MSL_s*.json + MSL_H5_s*.json + saved test outputs -> MSL_SUMMARY.json."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from gate import metrics  # noqa: E402

KEYS = ("auroc", "ap", "f1", "aff_f1")


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "values": [float(v) for v in a]}


def outputs(seed, arm):
    folder = ROOT / "runs" / "MSL" / f"seed{seed}"
    if arm == "featinput":
        return HERE / f"featinput_MSL_s{seed}_outputs.npz"
    if arm in ("qv_perch", "qv_ch0"):
        return HERE / f"msl_h5_{arm}_s{seed}_outputs.npz"
    return folder / f"F2_{arm}_outputs.npz"


def main():
    test = {}
    for arm in ("original", "linear", "qv", "qvmix", "featinput", "qv_perch", "qv_ch0"):
        per = []
        for seed in range(3):
            data = np.load(outputs(seed, arm))
            per.append(metrics(data["labels"], data["alarms"], data["scores"]))
        test[arm] = {k: stats([m[k] for m in per]) for k in KEYS}
    fits = [json.loads((HERE / f"FITS_MSL_s{s}.json").read_text()) for s in range(3)]
    h5 = [json.loads((HERE / f"MSL_H5_s{s}.json").read_text()) for s in range(3)]
    validation = {k: {m: stats([f["validation_vs_teacher"][k][m] for f in fits])
                      for m in ("normalized_mse_vs_teacher", "r2_vs_teacher", "score_spearman_vs_teacher")}
                  for k in fits[0]["validation_vs_teacher"]}
    between = {k: stats([f["validation_r2_between_inputs"][k] for f in fits])
               for k in fits[0]["validation_r2_between_inputs"]}
    kinds = list(h5[0]["validation"])
    groups = list(h5[0]["validation"]["linear"]["groups"])
    h5_val = {k: {"mse": stats([h["validation"][k]["mse"] for h in h5]),
                  "r2": stats([h["validation"][k]["r2"] for h in h5]),
                  "score_spearman": stats([h["validation"][k]["score_spearman"] for h in h5]),
                  "score_spearman_ch0_term": stats([h["validation"][k]["score_spearman_ch0_term"] for h in h5]),
                  "score_spearman_bin_term": stats([h["validation"][k]["score_spearman_bin_term"] for h in h5]),
                  "groups": {g: {m: stats([h["validation"][k]["groups"][g][m] for h in h5]) for m in ("mse", "r2")}
                             for g in groups}}
              for k in kinds}
    summary = {"test": test, "validation_vs_teacher": validation, "validation_r2_between_inputs": between,
               "teacher_identity_r2": stats([f["teacher_vs_input"]["identity_r2"] for f in fits]),
               "consistency": [f["consistency"] for f in fits] + [h["consistency"] for h in h5],
               "h5_validation": h5_val,
               "r2_x_to_z_by_group": {g: stats([h["r2_x_to_z_by_group"][g] for h in h5])
                                      for g in h5[0]["r2_x_to_z_by_group"]},
               "linear_encoding_r2": {k: stats([h["linear_encoding_r2"][k] for h in h5])
                                      for k in h5[0]["linear_encoding_r2"]},
               "teacher": [h["teacher"] for h in h5]}
    (HERE / "MSL_SUMMARY.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    for arm, t in test.items():
        print(f"test {arm:10s}", " ".join(f"{k} {t[k]['mean']:.4f}±{t[k]['std']:.4f}" for k in KEYS))
    for k, v in validation.items():
        print(f"val {k:8s}", " ".join(f"{m.split('_')[0]}={v[m]['mean']:.5f}" for m in v))
    for k, v in h5_val.items():
        print(f"h5 {k:9s} mse {v['mse']['mean']:.5f} r2 {v['r2']['mean']:.4f} sp {v['score_spearman']['mean']:.4f}"
              f" sp0 {v['score_spearman_ch0_term']['mean']:.4f} spB {v['score_spearman_bin_term']['mean']:.4f} |",
              " ".join(f"{g}:{v['groups'][g]['r2']['mean']:.4f}" for g in groups))
    print("between", {k: round(v["mean"], 4) for k, v in between.items()},
          "identity_r2", round(summary["teacher_identity_r2"]["mean"], 4))
    print("x->z by group", {k: round(v["mean"], 4) for k, v in summary["r2_x_to_z_by_group"].items()})
    print("encoding", {k: round(v["mean"], 4) for k, v in summary["linear_encoding_r2"].items()})


if __name__ == "__main__":
    main()
