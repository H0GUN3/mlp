import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("auroc", "ap", "f1", "aff_f1")
LIMITS = {"auroc": 0.01, "ap": 0.01, "f1": 0.02, "aff_f1": 0.02}


def summarize(name):
    runs = []
    for path in sorted((ROOT / "runs" / name).glob("seed*/RESULT.json")):
        run = json.loads(path.read_text())
        for arm in ("original", "linear"):
            fresh = json.loads((path.parent / f"MEASURE_{arm}.json").read_text())
            if not fresh["cost"]["matches_gate_outputs"]:
                raise ValueError(f"Fresh measurement differs from gate outputs: {path.parent} {arm}")
            run["arms"][arm]["in_process_cost"] = run["arms"][arm]["cost"]
            run["arms"][arm]["cost"] = fresh["cost"]
        runs.append(run)
    if not runs:
        return None
    table = {"dataset": name, "seeds": [r["seed"] for r in runs]}
    for arm in ("original", "linear"):
        for key in METRICS:
            values = [r["arms"][arm]["metrics"][key] for r in runs]
            table[f"{arm}_{key}"] = (float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, values)
        for key in ("seconds_median", "peak_allocated_mib", "parameters"):
            values = [r["arms"][arm]["cost"][key] for r in runs]
            table[f"{arm}_{key}"] = (float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, values)
    verdict = {}
    for key in METRICS:
        delta = [r["arms"]["linear"]["metrics"][key] - r["arms"]["original"]["metrics"][key] for r in runs]
        mean_delta = float(np.mean(delta))
        verdict[key] = {"delta_mean": mean_delta, "delta_per_seed": delta,
                        "pass": abs(mean_delta) <= LIMITS[key] or abs(mean_delta) <= table[f"original_{key}"][1]}
    time_cut = 1 - table["linear_seconds_median"][0] / table["original_seconds_median"][0]
    mem_cut = 1 - table["linear_peak_allocated_mib"][0] / table["original_peak_allocated_mib"][0]
    verdict["time_reduction"] = {"value": time_cut, "pass": time_cut >= 0.30}
    verdict["memory_reduction"] = {"value": mem_cut, "pass": mem_cut >= 0.50}
    verdict["fidelity"] = [r["fidelity"] for r in runs]
    verdict["train_seconds"] = [r["train_seconds"] for r in runs]
    verdict["linear_fit_seconds"] = [r["linear_fit"]["fit_seconds"] for r in runs]
    verdict["gate_pass"] = len(runs) >= 3 and all(v["pass"] for k, v in verdict.items() if isinstance(v, dict))
    table["verdict"] = verdict
    return table


if __name__ == "__main__":
    output = {name: summarize(name) for name in sys.argv[1:]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "GATE_SUMMARY.json").write_text(json.dumps(output, indent=2))
    for name, table in output.items():
        if table is None:
            print(name, "NO_RUNS")
            continue
        print(f"== {name} seeds={table['seeds']}")
        for key in METRICS + ("seconds_median", "peak_allocated_mib", "parameters"):
            o, s = table[f"original_{key}"], table[f"linear_{key}"]
            print(f"{key:20s} original {o[0]:.4f} ± {o[1]:.4f}   linear {s[0]:.4f} ± {s[1]:.4f}")
        print(json.dumps(table["verdict"], indent=1))
