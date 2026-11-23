"""Verdicts for QV-original (QV-원문), PROTOCOL.md section "정정과 원문 절차 QV 비교 (2026-11-19)".

python judge_qvpaper.py  ->  ../results/QV_PAPER.json (never overwritten)
python judge_qvpaper.py qvpaper100 CalIt2 QV_PAPER100  ->  epoch-cap sensitivity ("QV-원문 에포크 상한 민감도"),
  same rules, plus whether each verdict equals the 200-cap verdict in QV_PAPER.json.
Stage 2 rules (cost_behind, quality_behind, distinction_vanishes) are computed by judge_stage2.judge unchanged.
"""

import json
import sys

import numpy as np

from judge_stage2 import GATE, METRICS, ROOT, arm_table, judge

NAMES = ("CalIt2", "GECCO")
ARM = "qvpaper"
VERDICT_KEYS = ("cost_behind", "quality_behind", "distinction_vanishes", "stop", "reproduces_original",
                "cost_over_1_1x_linear")


def setup_seconds(name, arm=ARM):
    values = []
    for folder in sorted((ROOT / "runs" / name).glob("seed*")):
        result = json.loads((folder / "RESULT.json").read_text())
        values.append(result["train_seconds"] + json.loads((folder / f"FIT_{arm}.json").read_text())["fit_seconds"])
    return float(np.mean(values))


def fit_summary(name, arm=ARM):
    rows = [json.loads((folder / f"FIT_{arm}.json").read_text())
            for folder in sorted((ROOT / "runs" / name).glob("seed*"))]
    return {"epochs_run": [r["epochs_run"] for r in rows], "best_epoch": [r["best_epoch"] for r in rows],
            "best_valid_mse": [r["best_valid_mse"] for r in rows], "fit_seconds": [r["fit_seconds"] for r in rows],
            "pairs": [r["pairs"] for r in rows], "config": rows[0]["config"]}


def main(arm=ARM, names=NAMES, outname="QV_PAPER"):
    target = ROOT / "results" / f"{outname}.json"
    if target.exists():
        raise FileExistsError(target)
    output = {}
    for name in names:
        result = judge(name, [arm])
        verdict = result["verdicts"][arm]
        verdict["reproduces_original"] = all(abs(verdict["quality_minus_original"][k]) <= GATE[k] for k in METRICS)
        verdict["cost_over_1_1x_linear"] = (verdict["time_ratio_to_linear"] > 1.1
                                            or verdict["memory_ratio_to_linear"] > 1.1)
        result["tables"]["qv"] = arm_table(name, "qv")
        if arm != ARM:
            result["tables"][ARM] = arm_table(name, ARM)
        result["setup_seconds"][arm] = setup_seconds(name, arm)
        result["fit"] = fit_summary(name, arm)
        output[name] = result
    v = {name: output[name]["verdicts"][arm] for name in names}
    output["interpretation"] = {
        "datasets": list(names),
        "both_distinction_vanishes": all(v[n]["distinction_vanishes"] for n in names),
        "any_reproduction_failure": any(not v[n]["reproduces_original"] for n in names),
        "reproduces_but_cost_over_1_1x_linear": {n: v[n]["reproduces_original"] and v[n]["cost_over_1_1x_linear"]
                                                 for n in names},
    }
    if arm != ARM:
        main_run = json.loads((ROOT / "results" / "QV_PAPER.json").read_text())
        output["same_verdict_as_qvpaper200"] = {
            n: {k: v[n][k] == main_run[n]["verdicts"][ARM][k] for k in VERDICT_KEYS} for n in names}
    with target.open("x") as stream:
        json.dump(output, stream, indent=2)
    for name in names:
        print("==", name)
        for row in dict.fromkeys(("original", "linear", "qv", ARM, arm)):
            t = output[name]["tables"][row]
            print(f"{row:10s}", " ".join(f"{k}={t[k]['mean']:.4f}±{t[k]['std']:.4f}" for k in METRICS),
                  f"sec={t['seconds_median']['mean']:.3f}±{t['seconds_median']['std']:.3f}",
                  f"MiB={t['peak_allocated_mib']['mean']:.1f}±{t['peak_allocated_mib']['std']:.1f}",
                  f"params={t['parameters']['mean']:.0f}")
        print("VERDICT", arm, json.dumps(v[name]))
    print("INTERPRETATION", json.dumps(output["interpretation"]))
    if arm != ARM:
        print("SAME_AS_200", json.dumps(output["same_verdict_as_qvpaper200"]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1], tuple(sys.argv[2].split(",")), sys.argv[3])
    else:
        main()
