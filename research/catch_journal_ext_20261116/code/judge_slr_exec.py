"""Verdicts for PROTOCOL.md "slr-exec" from harness measurements only (runs/*/seed*/slr_exec/MEASURE_<arm>_harness.json).

python judge_slr_exec.py -> ../results/SLR_EXEC.json (never overwritten)
"""

import json

import numpy as np

from judge_highch import rules
from judge_stage2 import GATE, LOWER, METRICS, ROOT

DATASETS = ("CalIt2", "GECCO", "PSM", "MSL", "SMD")
ARMS = ("original", "linear", "qv", "qvpaper", "lindelta", "linperch", "slrf", "slra1")
COST = ("seconds_median", "peak_allocated_mib", "parameters", "state_bytes", "macs_per_window", "host_peak_rss_gib")


def arm_table(name, arm):
    rows = []
    for folder in sorted((ROOT / "runs" / name).glob("seed*")):
        path = folder / "slr_exec" / f"MEASURE_{arm}_harness.json"
        if not path.exists():
            return None
        rows.append(json.loads(path.read_text()))
    table = {key: [r["metrics"][key] for r in rows] for key in METRICS}
    table.update({key: [r["cost"][key] for r in rows] for key in COST})
    return {key: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "values": v}
            for key, v in table.items()}


def difference(a, b):
    return {k: a[k]["mean"] - b[k]["mean"] for k in METRICS}


def not_worse(diff):
    return all(diff[k] >= -LOWER[k] for k in METRICS)


def improved(diff):
    return (diff["auroc"] >= 0.005 or diff["ap"] >= 0.005) and not_worse(diff)


def main():
    target = ROOT / "results" / "SLR_EXEC.json"
    if target.exists():
        raise FileExistsError(target)
    tables = {d: {a: t for a in ARMS if (t := arm_table(d, a)) is not None} for d in DATASETS}
    identity = {d: json.loads(p.read_text()) for d in ("CalIt2", "MSL")
                if (p := ROOT / "runs" / d / "seed0" / "slr_exec" / "IDENTITY.json").exists()}

    variants = {}
    for arm in ("slrf", "slra1"):
        per = {}
        for d, t in tables.items():
            if arm in t and "qv" in t:
                diff = difference(t[arm], t["qv"])
                per[d] = {"minus_slri": diff, "minus_catch": difference(t[arm], t["original"]),
                          "within_gate_of_catch": all(abs(v) <= GATE[k]
                                                      for k, v in difference(t[arm], t["original"]).items()),
                          "improved": improved(diff), "not_worse": not_worse(diff)}
        others = [d for d in per if d != "MSL"]
        variants[arm] = {"per_dataset": per,
                         "msl_improved": per.get("MSL", {}).get("improved"),
                         "others_not_worse": {d: per[d]["not_worse"] for d in others},
                         "adopt_candidate": bool(per.get("MSL", {}).get("improved")
                                                 and all(per[d]["not_worse"] for d in others)),
                         "datasets_judged": sorted(per)}

    smd = {}
    t = tables["SMD"]
    if all(a in t for a in ("original", "linear", "qvpaper", "lindelta", "linperch")):
        org, lin, qvp, dlt = t["original"], t["linear"], t["qvpaper"], t["lindelta"]
        reproduces = {a: {"minus_original": difference(t[a], org),
                          "reproduces_original": all(abs(v) <= GATE[k] for k, v in difference(t[a], org).items())}
                      for a in t if a != "original"}
        forward, reverse = rules(qvp, lin, org), rules(lin, qvp, org)
        variant = difference(dlt, lin)
        smd = {"reproduces_original": reproduces, "linear_vs_qvpaper": forward, "qvpaper_vs_linear": reverse,
               "linear_ahead_in_cost": reverse["cost_behind"],
               "variant_effect": {"lindelta_minus_linear": variant, "effect": improved(variant)},
               "linperch_minus_linear": difference(t["linperch"], lin),
               "interpretation": {
                   "linear_ahead_in_cost_and_not_behind_in_quality": bool(reverse["cost_behind"]
                                                                          and not forward["quality_behind"]),
                   "distinction_vanishes_vs_qvpaper": forward["distinction_vanishes"]}}

    output = {"identity": identity, "tables": tables, "variants": variants, "smd_highch": smd}
    with target.open("x") as stream:
        json.dump(output, stream, indent=2)
    for d, arms in tables.items():
        for a, r in arms.items():
            print(f"{d:6s} {a:9s}", " ".join(f"{k}={r[k]['mean']:.4f}" for k in METRICS),
                  f"sec={r['seconds_median']['mean']:.3f} MiB={r['peak_allocated_mib']['mean']:.1f}",
                  f"params={r['parameters']['mean']:.0f} bytes={r['state_bytes']['mean']:.0f}",
                  f"MACs={r['macs_per_window']['mean']:.0f} rss={r['host_peak_rss_gib']['mean']:.2f}")
    print("VARIANTS", json.dumps({a: {k: v[k] for k in ("msl_improved", "others_not_worse", "adopt_candidate")}
                                  for a, v in variants.items()}))
    print("SMD", json.dumps(smd.get("interpretation"), default=str), json.dumps(smd.get("variant_effect")))


if __name__ == "__main__":
    main()
