"""catch-why summary: 2x2 test table from saved outputs + FITS/PROFILE jsons -> WHY_SUMMARY.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from gate import metrics  # noqa: E402

OUT = Path(__file__).resolve().parent
CELLS = {"features->teacher (Linear)": "linear", "input->teacher (QV)": "qv",
         "input->input (f1inputlinv2)": "f1inputlinv2", "features->input (new)": None, "original": "original"}
KEYS = ("auroc", "ap", "f1", "aff_f1")


def stats(values):
    a = np.asarray(values)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "values": [float(v) for v in a]}


def main():
    summary = {}
    for name in ("CalIt2", "GECCO"):
        table = {}
        for cell, arm in CELLS.items():
            per_seed = []
            for seed in range(3):
                path = (OUT / f"featinput_{name}_s{seed}_outputs.npz" if arm is None
                        else ROOT / "runs" / name / f"seed{seed}" / f"{arm}_outputs.npz")
                data = np.load(path)
                per_seed.append(metrics(data["labels"], data["alarms"], data["scores"]))
            table[cell] = {k: stats([m[k] for m in per_seed]) for k in KEYS}
        fits = [json.loads((OUT / f"FITS_{name}_s{s}.json").read_text()) for s in range(3)]
        validation = {k: {m: stats([f["validation_vs_teacher"][k][m] for f in fits])
                          for m in ("normalized_mse_vs_teacher", "r2_vs_teacher", "score_spearman_vs_teacher")}
                      for k in fits[0]["validation_vs_teacher"]}
        between = {k: stats([f["validation_r2_between_inputs"][k] for f in fits])
                   for k in fits[0]["validation_r2_between_inputs"]}
        stored = [f["test_metrics"]["featinput"] for f in fits]
        recomputed = [table["features->input (new)"][k]["values"] for k in KEYS]
        consistent = all(abs(stored[s][k] - recomputed[i][s]) < 1e-12 for s in range(3) for i, k in enumerate(KEYS))
        summary[name] = {"test_2x2": table, "validation_vs_teacher": validation, "validation_r2_between_inputs": between,
                         "teacher_identity_r2": stats([f["teacher_vs_input"]["identity_r2"] for f in fits]),
                         "feature_dim": fits[0]["feature_dim"], "fit_rows": fits[0]["fit_rows"],
                         "consistency": [f["consistency"] for f in fits], "featinput_metrics_consistent": consistent}
        profile = OUT / f"PROFILE_{name}_s0.json"
        if profile.exists():
            summary[name]["profile_s0"] = json.loads(profile.read_text())
    (OUT / "WHY_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    for name, s in summary.items():
        print(name, "dim", s["feature_dim"], "rows", s["fit_rows"], "consistent", s["featinput_metrics_consistent"])
        for cell, t in s["test_2x2"].items():
            print(f"  {cell:30s}", " ".join(f"{k} {t[k]['mean']:.4f}±{t[k]['std']:.4f}" for k in KEYS))
        for k, v in s["validation_vs_teacher"].items():
            print(f"  val {k:8s}", " ".join(f"{m.split('_')[0]}={v[m]['mean']:.5f}" for m in v))
        print("  between", {k: round(v["mean"], 4) for k, v in s["validation_r2_between_inputs"].items()},
              "identity_r2", round(s["teacher_identity_r2"]["mean"], 3))


if __name__ == "__main__":
    main()
