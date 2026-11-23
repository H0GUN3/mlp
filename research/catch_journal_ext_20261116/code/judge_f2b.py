import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("auroc", "ap", "f1", "aff_f1")
ARMS = ("original", "linear", "qv", "qvmix")


def main():
    rows = []
    for seed in (0, 1, 2):
        folder = ROOT / "runs" / "MSL" / f"seed{seed}"
        f2 = json.loads((folder / "F2_RESULT.json").read_text())
        f2b = json.loads((folder / "F2b_RESULT.json").read_text())
        qv_fit = json.loads((folder / "FIT_qv.json").read_text())
        metrics = {**f2["metrics"], **f2b["metrics"]}
        setup = {"original": f2["original_fit"]["train_seconds"],
                 "linear": f2b["linear_fit"]["fit_seconds"], "qv": qv_fit["fit_seconds"],
                 "qvmix": qv_fit["fit_seconds"] + f2["mix_fit"]["fit_seconds"]}
        rows.append({"metrics": metrics, "fit_seconds": setup, "fidelity_linear": f2b["linear_fit"]["fidelity"],
                     "fidelity_qv": qv_fit["fidelity"], "linear_parameters": f2b["linear_fit"]["parameters"]})
    summary = {arm: {k: {"mean": float(np.mean([r["metrics"][arm][k] for r in rows])),
                         "std": float(np.std([r["metrics"][arm][k] for r in rows], ddof=1)),
                         "values": [r["metrics"][arm][k] for r in rows]} for k in METRICS} for arm in ARMS}
    fit = {arm: float(np.mean([r["fit_seconds"][arm] for r in rows])) for arm in ARMS}
    cost = {}
    for arm in ARMS:
        path = ROOT / "runs" / "MSL" / "seed0" / f"MEASURE_{arm}.json"
        if path.exists():
            c = json.loads(path.read_text())["cost"]
            cost[arm] = {k: c[k] for k in ("seconds_median", "peak_allocated_mib", "parameters")}
    verdict = {}
    for k in ("auroc", "ap"):
        lin = abs(summary["linear"][k]["mean"] - summary["original"][k]["mean"])
        qv = abs(summary["qv"][k]["mean"] - summary["original"][k]["mean"])
        verdict[k] = {"linear_gap": lin, "qv_gap": qv, "original_std": summary["original"][k]["std"],
                      "pass": lin < qv and lin <= max(summary["original"][k]["std"], 0.5 * qv)}
    result = {"summary": summary, "fit_seconds_mean_excluding_original_training": fit, "cost_seed0": cost,
              "per_seed": rows, "verdict": verdict, "signal_maintained": all(v["pass"] for v in verdict.values())}
    (ROOT / "results" / "F2b_MSL_LINEAR.json").write_text(json.dumps(result, indent=2))
    for arm in ARMS:
        print(f"{arm:8s}", " ".join(f"{k}={summary[arm][k]['mean']:.4f}±{summary[arm][k]['std']:.4f}" for k in METRICS),
              "fit_s", round(fit[arm], 1), "cost", cost.get(arm))
    print(json.dumps(verdict), "SIGNAL_MAINTAINED", result["signal_maintained"])
    print("fidelity linear", [r["fidelity_linear"] for r in rows])
    print("fidelity qv", [r["fidelity_qv"] for r in rows])


if __name__ == "__main__":
    main()
