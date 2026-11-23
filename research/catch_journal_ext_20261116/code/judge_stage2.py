import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("auroc", "ap", "f1", "aff_f1")
GATE = {"auroc": 0.01, "ap": 0.01, "f1": 0.02, "aff_f1": 0.02}
LOWER = {"auroc": 0.005, "ap": 0.005, "f1": 0.01, "aff_f1": 0.01}


def arm_table(name, arm):
    rows = []
    for folder in sorted((ROOT / "runs" / name).glob("seed*")):
        path = folder / f"MEASURE_{arm}.json"
        if not path.exists():
            return None
        rows.append(json.loads(path.read_text()))
    table = {key: [r["metrics"][key] for r in rows] for key in METRICS}
    for key in ("seconds_median", "peak_allocated_mib", "parameters"):
        table[key] = [r["cost"][key] for r in rows]
    return {key: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "values": v} for key, v in table.items()}


def setup_cost(name, arm):
    values = []
    for folder in sorted((ROOT / "runs" / name).glob("seed*")):
        result = json.loads((folder / "RESULT.json").read_text())
        if arm == "original":
            values.append(result["train_seconds"])
        elif arm == "linear":
            values.append(result["train_seconds"] + result["linear_fit"]["fit_seconds"])
        elif arm == "qv":
            values.append(result["train_seconds"] + json.loads((folder / "FIT_qv.json").read_text())["fit_seconds"])
        elif arm == "small":
            values.append(json.loads((folder / "FIT_small.json").read_text())["train_seconds"])
    return float(np.mean(values))


def judge(name, arms):
    tables = {arm: arm_table(name, arm) for arm in ("original", "linear", *arms)}
    lin, org = tables["linear"], tables["original"]
    if lin is None or org is None:
        raise FileNotFoundError(f"Original/linear measurements missing for {name}")
    verdicts = {}
    for arm in arms:
        c = tables[arm]
        if c is None:
            verdicts[arm] = "MISSING"
            continue
        t = c["seconds_median"]["mean"] / lin["seconds_median"]["mean"]
        m = c["peak_allocated_mib"]["mean"] / lin["peak_allocated_mib"]["mean"]
        cost_behind = (t <= 0.9 and m <= 1.1) or (m <= 0.9 and t <= 1.1)
        diff = {k: c[k]["mean"] - lin[k]["mean"] for k in METRICS}
        quality_behind = (diff["auroc"] >= 0.005 or diff["ap"] >= 0.005) and all(diff[k] >= -LOWER[k] for k in METRICS)
        to_original = {k: c[k]["mean"] - org[k]["mean"] for k in METRICS}
        vanish = t <= 1.1 and m <= 1.1 and all(abs(to_original[k]) <= GATE[k] for k in METRICS)
        verdicts[arm] = {"time_ratio_to_linear": t, "memory_ratio_to_linear": m, "cost_behind": cost_behind,
                         "quality_minus_linear": diff, "quality_behind": quality_behind,
                         "quality_minus_original": to_original, "distinction_vanishes": vanish,
                         "stop": bool((cost_behind and quality_behind) or vanish)}
    setup = {arm: setup_cost(name, arm) for arm in ("original", "linear", *arms) if tables.get(arm)}
    return {"tables": tables, "setup_seconds": setup, "verdicts": verdicts}


if __name__ == "__main__":
    arms = sys.argv[2].split(",")
    names = sys.argv[1].split(",")
    output = {name: judge(name, arms) for name in names}
    target = ROOT / "results" / f"STAGE2_{sys.argv[3]}.json"
    target.write_text(json.dumps(output, indent=2))
    for name, result in output.items():
        print("==", name)
        for arm, table in result["tables"].items():
            if table:
                print(f"{arm:9s}", " ".join(f"{k}={table[k]['mean']:.4f}±{table[k]['std']:.4f}" for k in METRICS),
                      f"sec={table['seconds_median']['mean']:.3f} MiB={table['peak_allocated_mib']['mean']:.1f}",
                      f"params={table['parameters']['mean']:.0f} setup_s={result['setup_seconds'].get(arm, float('nan')):.1f}")
        for arm, verdict in result["verdicts"].items():
            print("VERDICT", arm, json.dumps(verdict))
    print("ANY_STOP", any(v != "MISSING" and v["stop"] for r in output.values() for v in r["verdicts"].values()))
