import json
from pathlib import Path

import numpy as np

from judge_stage2 import METRICS, arm_table

ROOT = Path(__file__).resolve().parents[1]


def setup_seconds(name, arm):
    values = []
    for folder in sorted((ROOT / "runs" / name).glob("seed*")):
        result = json.loads((folder / "RESULT.json").read_text())
        if arm == "original":
            values.append(result["train_seconds"])
        elif arm == "qv":
            values.append(result["train_seconds"] + json.loads((folder / "FIT_qv.json").read_text())["fit_seconds"])
        else:
            values.append(json.loads((folder / "FIT_f1.json").read_text())[arm.removesuffix("v2")]["fit_seconds"])
    return float(np.mean(values))


def judge_f1():
    arms = ("original", "qv", "f1wienerv2", "f1mean0v2", "f1inputlinv2", "f1pcaerrv2")
    out, passes = {}, []
    for name in ("CalIt2", "GECCO"):
        tables = {arm: arm_table(name, arm) for arm in arms}
        setup = {arm: setup_seconds(name, arm) for arm in arms}
        w, q, o = tables["f1wienerv2"], tables["qv"], tables["original"]
        if w is None or q is None or o is None:
            raise FileNotFoundError(name)
        beats = all(w[k]["mean"] > tables[b][k]["mean"] for b in ("f1pcaerrv2", "f1inputlinv2") for k in ("auroc", "ap"))
        near = all(abs(w[k]["mean"] - q[k]["mean"]) <= o[k]["std"] for k in ("auroc", "ap"))
        passes.append(beats and near)
        out[name] = {"tables": tables, "setup_seconds": setup, "beats_baselines": beats, "within_original_std_of_qv": near}
    out["signal"] = all(passes)
    return out


def judge_f2():
    out, signals = {}, {}
    for name in ("PSM", "MSL"):
        rows = [json.loads(p.read_text()) for p in sorted((ROOT / "runs" / name).glob("seed*/F2_RESULT.json"))]
        if not rows:
            out[name] = "MISSING"
            continue
        table = {arm: {k: [r["metrics"][arm][k] for r in rows] for k in METRICS} for arm in ("original", "qv", "qvmix")}
        summary = {arm: {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "values": v}
                         for k, v in t.items()} for arm, t in table.items()}
        gap = {k: summary["qv"][k]["mean"] - summary["original"][k]["mean"] for k in ("auroc", "ap")}
        signal = any(gap[k] < -summary["original"][k]["std"] for k in ("auroc", "ap"))
        mix_gap = {k: summary["qvmix"][k]["mean"] - summary["original"][k]["mean"] for k in ("auroc", "ap")}
        out[name] = {"seeds": len(rows), "summary": summary, "qv_minus_original": gap, "qvmix_minus_original": mix_gap,
                     "signal": bool(signal and len(rows) >= 3),
                     "original_train_seconds": [r["original_fit"]["train_seconds"] for r in rows]}
        signals[name] = out[name]["signal"]
    out["signal_any"] = any(signals.values())
    return out


if __name__ == "__main__":
    import sys
    which = sys.argv[1]
    result = judge_f1() if which == "f1" else judge_f2()
    (ROOT / "results" / f"{which.upper()}_RESULT.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1)[:6000])
