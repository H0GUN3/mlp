"""Verdicts for PROTOCOL.md "고채널 비교와 Linear 채널 변형 (2026-11-19, 결과를 보기 전에 고정)".

python judge_highch.py [SMD,PSM,MSL]  ->  ../results/HIGHCH.json (never overwritten)

Per dataset, three-seed means of the fresh-process MEASURE_<arm>.json files:
- reproduces_original[arm]: |arm - original| within the gate tolerance (AUROC/AP 0.01, F1/Aff-F1 0.02).
- linear_vs_qvpaper: the Stage 2 rules (judge_stage2.judge logic, unchanged) with C = QV-원문, reference = Linear.
- qvpaper_vs_linear (reverse): same rules with C = Linear, reference = QV-원문; its cost_behind = "Linear가 비용에서 앞섬".
- variant_effect: Linear-delta vs shared Linear (AUROC or AP >= +0.005 and no metric lower by more than
  0.005 AUROC/AP, 0.01 F1/Aff-F1). Linear-perch is described with the same differences, no verdict.
Setup seconds (original training + fit) and per-seed mu / diagnostics are descriptive only.
"""

import json
import sys

import numpy as np

from judge_stage2 import GATE, LOWER, METRICS, ROOT, arm_table

ARMS = ("original", "linear", "qvpaper", "lindelta", "linperch")


def rules(c, ref, org):
    """Exactly the judge_stage2.judge verdict arithmetic with an arbitrary reference arm."""
    t = c["seconds_median"]["mean"] / ref["seconds_median"]["mean"]
    m = c["peak_allocated_mib"]["mean"] / ref["peak_allocated_mib"]["mean"]
    cost_behind = (t <= 0.9 and m <= 1.1) or (m <= 0.9 and t <= 1.1)
    diff = {k: c[k]["mean"] - ref[k]["mean"] for k in METRICS}
    quality_behind = (diff["auroc"] >= 0.005 or diff["ap"] >= 0.005) and all(diff[k] >= -LOWER[k] for k in METRICS)
    to_original = {k: c[k]["mean"] - org[k]["mean"] for k in METRICS}
    vanish = t <= 1.1 and m <= 1.1 and all(abs(to_original[k]) <= GATE[k] for k in METRICS)
    return {"time_ratio_to_reference": t, "memory_ratio_to_reference": m, "cost_behind": cost_behind,
            "quality_minus_reference": diff, "quality_behind": quality_behind,
            "quality_minus_original": to_original, "distinction_vanishes": vanish,
            "stop": bool((cost_behind and quality_behind) or vanish)}


def seeds(name):
    return sorted((ROOT / "runs" / name).glob("seed*"))


def train_seconds(folder):
    for file, path in (("RESULT.json", ("train_seconds",)), ("F2_RESULT.json", ("original_fit", "train_seconds")),
                       ("TRAIN.json", ("train_seconds",))):
        if (folder / file).exists():
            value = json.loads((folder / file).read_text())
            for key in path:
                value = value[key]
            return value
    return None


def fit_seconds(folder, arm):
    if arm == "linear":
        for file, path in (("RESULT.json", ("linear_fit", "fit_seconds")), ("F2b_RESULT.json", ("linear_fit", "fit_seconds")),
                           ("FIT_linear_highch.json", ("linear_fit", "fit_seconds"))):
            if (folder / file).exists():
                value = json.loads((folder / file).read_text())
                for key in path:
                    value = value[key]
                return value
        return None
    if arm == "qvpaper":
        return json.loads((folder / "FIT_qvpaper.json").read_text())["fit_seconds"]
    return json.loads((folder / "FIT_highch.json").read_text())[f"fit_seconds_{arm}"]


def judge(name):
    tables = {arm: arm_table(name, arm) for arm in ARMS}
    missing = [arm for arm, t in tables.items() if t is None]
    if missing:
        return {"status": "MISSING", "missing_arms": missing, "seeds": [f.name for f in seeds(name)]}
    org, lin, qvp, dlt = tables["original"], tables["linear"], tables["qvpaper"], tables["lindelta"]
    reproduces = {arm: {"quality_minus_original": {k: tables[arm][k]["mean"] - org[k]["mean"] for k in METRICS}}
                  for arm in ARMS[1:]}
    for arm, r in reproduces.items():
        r["reproduces_original"] = all(abs(r["quality_minus_original"][k]) <= GATE[k] for k in METRICS)
    forward = rules(qvp, lin, org)
    reverse = rules(lin, qvp, org)
    variant = {k: dlt[k]["mean"] - lin[k]["mean"] for k in METRICS}
    variant_effect = (variant["auroc"] >= 0.005 or variant["ap"] >= 0.005) and all(variant[k] >= -LOWER[k] for k in METRICS)
    perch = {k: tables["linperch"][k]["mean"] - lin[k]["mean"] for k in METRICS}
    fits = [json.loads((f / "FIT_highch.json").read_text()) for f in seeds(name)]
    qv_fits = [json.loads((f / "FIT_qvpaper.json").read_text()) for f in seeds(name)]
    setup = {}
    for arm in ARMS:
        values = []
        for folder in seeds(name):
            base = train_seconds(folder)
            extra = 0.0 if arm == "original" else fit_seconds(folder, arm)
            values.append(None if base is None or extra is None else base + extra)
        setup[arm] = values
    return {
        "status": "OK", "seeds": [f.name for f in seeds(name)], "tables": tables,
        "reproduces_original": reproduces,
        "linear_vs_qvpaper": forward,
        "qvpaper_vs_linear": reverse,
        "linear_ahead_in_cost": reverse["cost_behind"],
        "variant_effect": {"lindelta_minus_linear": variant, "effect": variant_effect},
        "linperch_minus_linear": perch,
        "setup_seconds_per_seed": setup,
        "original_train_seconds_per_seed": [train_seconds(f) for f in seeds(name)],
        "chosen_mu": [{"seed": r["seed"], "mu_factor": r["chosen_mu_factor"], "mu": r["chosen_mu"], "lambda": r["lambda"],
                       "validation_mse_by_mu_factor": r["validation_mse_by_mu_factor"]} for r in fits],
        "diagnostic_r2_summary": [{"seed": r["seed"], **r["diagnostic_r2_summary"]} for r in fits],
        "validation_mse": [{"seed": r["seed"], **{k: v["normalized_mse"] for k, v in r["validation"].items()}}
                           for r in fits],
        "qvpaper_fit": [{k: r[k] for k in ("seed", "pairs", "input_dim", "parameters", "epochs_run", "best_epoch",
                                            "best_valid_mse", "fit_seconds", "stopped_early")} for r in qv_fits],
    }


def main(names):
    target = ROOT / "results" / "HIGHCH.json"
    if target.exists():
        raise FileExistsError(target)
    output = {name: judge(name) for name in names}
    interp = {}
    if output.get("SMD", {}).get("status") == "OK":
        s = output["SMD"]
        interp["SMD_linear_ahead_in_cost_and_not_behind_in_quality"] = bool(
            s["linear_ahead_in_cost"] and not s["linear_vs_qvpaper"]["quality_behind"])
        interp["SMD_distinction_vanishes_vs_qvpaper"] = s["linear_vs_qvpaper"]["distinction_vanishes"]
    if output.get("MSL", {}).get("status") == "OK":
        interp["MSL_lindelta_reproduces_original"] = output["MSL"]["reproduces_original"]["lindelta"]["reproduces_original"]
    output["interpretation"] = interp
    with target.open("x") as stream:
        json.dump(output, stream, indent=2)
    for name in names:
        r = output[name]
        print("==", name, r["status"])
        if r["status"] != "OK":
            print("MISSING", r["missing_arms"])
            continue
        for arm in ARMS:
            t = r["tables"][arm]
            print(f"{arm:9s}", " ".join(f"{k}={t[k]['mean']:.4f}±{t[k]['std']:.4f}" for k in METRICS),
                  f"sec={t['seconds_median']['mean']:.3f}±{t['seconds_median']['std']:.3f}",
                  f"MiB={t['peak_allocated_mib']['mean']:.1f}±{t['peak_allocated_mib']['std']:.1f}",
                  f"params={t['parameters']['mean']:.0f}")
        print("REPRODUCES", json.dumps({a: v["reproduces_original"] for a, v in r["reproduces_original"].items()}))
        print("VERDICT C=qvpaper ref=linear", json.dumps(r["linear_vs_qvpaper"]))
        print("VERDICT C=linear ref=qvpaper", json.dumps(r["qvpaper_vs_linear"]))
        print("LINEAR_AHEAD_IN_COST", r["linear_ahead_in_cost"])
        print("VARIANT_EFFECT", json.dumps(r["variant_effect"]))
        print("LINPERCH_MINUS_LINEAR", json.dumps(r["linperch_minus_linear"]))
        print("CHOSEN_MU", json.dumps([(m["seed"], m["mu_factor"]) for m in r["chosen_mu"]]))
    print("INTERPRETATION", json.dumps(interp))


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["SMD", "PSM", "MSL"])
