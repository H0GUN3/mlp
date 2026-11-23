"""slr-exec 1 verdict: python identity_check.py <dataset> <seed> <arm...> -> slr_exec/IDENTITY.json (PROTOCOL criteria)."""

import json
import sys

import numpy as np

from gate import ROOT, save_json


def main(name, seed, arms):
    out = ROOT / "runs" / name / f"seed{seed}" / "slr_exec"
    result = {}
    for arm in arms:
        runs = {i: json.loads((out / f"MEASURE_{arm}_{i}.json").read_text()) for i in ("official", "harness")}
        arrays = {i: np.load(out / f"{arm}_{i}_outputs.npz") for i in ("official", "harness")}
        a, b = arrays["official"], arrays["harness"]
        ca, cb = runs["official"]["cost"], runs["harness"]["cost"]
        result[arm] = {
            "alarms_equal": bool(np.array_equal(a["alarms"], b["alarms"])),
            "scores_equal": bool(np.array_equal(a["scores"], b["scores"])),
            "threshold_equal": runs["official"]["threshold"] == runs["harness"]["threshold"],
            "metrics_equal": runs["official"]["metrics"] == runs["harness"]["metrics"],
            "peak_allocated_equal": ca["peak_allocated_mib"] == cb["peak_allocated_mib"],
            "time_ratio_harness_over_official": cb["seconds_median"] / ca["seconds_median"],
            "seconds": [ca["seconds_median"], cb["seconds_median"]],
            "host_peak_rss_gib": [ca["host_peak_rss_gib"], cb["host_peak_rss_gib"]],
            "peak_allocated_mib": [ca["peak_allocated_mib"], cb["peak_allocated_mib"]]}
        r = result[arm]
        r["pass"] = all(r[k] for k in ("alarms_equal", "scores_equal", "threshold_equal", "metrics_equal",
                                       "peak_allocated_equal"))
    verdict = all(r["pass"] for r in result.values())
    save_json(out / "IDENTITY.json", {"dataset": name, "seed": seed, "arms": result, "pass": verdict})
    print("IDENTITY", name, seed, "PASS" if verdict else "FAIL", json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
