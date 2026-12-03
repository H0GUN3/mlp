"""slr-teacherfree verdicts exactly as fixed in PROTOCOL.md: python judge_teacherfree.py -> results/SLR_TEACHERFREE.json."""

import json

from gate import ROOT, save_json

DATASETS = ("CalIt2", "GECCO", "PSM", "MSL", "SMD")
METRICS = ("auroc", "ap", "aff_f1")
GATE = {"auroc": 0.01, "ap": 0.01, "aff_f1": 0.02}
PRIMARY = ("tfmr", "tfar")
SECONDARY = ("tfmr", "tfar", "f1mean0v3", "f1pcaerrv2")
COST_KEYS = ("seconds_median", "peak_allocated_mib", "parameters", "state_bytes", "macs_per_window", "host_peak_rss_gib")


def load(path):
    return json.loads(path.read_text())


def verdict(slr, arms, pool, tolerance):
    best = {m: max(arms[a]["metrics"][m] for a in pool) for m in METRICS}
    argbest = {m: max(pool, key=lambda a: arms[a]["metrics"][m]) for m in METRICS}
    delta = {m: slr[m]["mean"] - best[m] for m in METRICS}
    up = any(delta[m] > tolerance[m] for m in METRICS)
    down = any(delta[m] < -tolerance[m] for m in METRICS)
    label = {(True, False): "better", (False, True): "worse", (False, False): "same", (True, True): "mixed"}[(up, down)]
    return {"best": best, "best_arm": argbest, "delta": delta, "label": label}


def overall(labels):
    better, worse = labels.count("better"), labels.count("worse")
    if worse == 0 and better >= 1:
        text = f"SLR-I same or better ({better}/5 better)"
    elif better == 0 and worse >= 1:
        text = f"teacher-free same or better ({worse}/5 worse)"
    elif better == 0 and worse == 0:
        text = "no difference"
    else:
        text = "dataset dependent"
    return {"text": text, "counts": {k: labels.count(k) for k in ("better", "worse", "same", "mixed")}}


def main():
    tables = load(ROOT / "results/SLR_EXEC.json")["tables"]
    out = {"datasets": {}, "overall": {}}
    for name in DATASETS:
        folder = ROOT / "runs" / name / "seed0"
        arms = {a: load(folder / "slr_exec" / f"MEASURE_{a}_harness.json") for a in SECONDARY}
        slr, catch = tables[name]["qv"], tables[name]["original"]
        tolerance = {m: max(GATE[m], slr[m]["std"]) for m in METRICS}
        fit = load(folder / "FIT_teacherfree.json")
        ols = load(folder / "slr_exec" / "OLS_AR.json")
        out["datasets"][name] = {
            "tolerance": tolerance,
            "slr_i": {k: slr[k] for k in ("auroc", "ap", "f1", "aff_f1") + COST_KEYS},
            "catch": {k: catch[k] for k in ("auroc", "ap", "f1", "aff_f1") + COST_KEYS},
            "arms": {a: {"metrics": arms[a]["metrics"], "cost": {k: arms[a]["cost"][k] for k in COST_KEYS if k in arms[a]["cost"]}}
                     for a in SECONDARY},
            "olsar": {"metrics": ols["metrics"], "lag": ols["lag"], "parameters": ols["parameters"],
                      "fit_seconds": ols["fit_seconds"], "cost": ols["cost"], "validation_mse": ols["validation_mse"]},
            "fit": fit,
            "primary": verdict(slr, arms, PRIMARY, tolerance),
            "secondary": verdict(slr, arms, SECONDARY, tolerance),
        }
    for key in ("primary", "secondary"):
        out["overall"][key] = overall([out["datasets"][n][key]["label"] for n in DATASETS])
    save_json(ROOT / "results/SLR_TEACHERFREE.json", out)
    for name in DATASETS:
        d = out["datasets"][name]
        print(name, "primary", d["primary"]["label"], {m: round(v, 4) for m, v in d["primary"]["delta"].items()},
              "| secondary", d["secondary"]["label"], {m: round(v, 4) for m, v in d["secondary"]["delta"].items()})
    print("OVERALL", out["overall"])


if __name__ == "__main__":
    main()
