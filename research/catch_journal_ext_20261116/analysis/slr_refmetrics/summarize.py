import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
NAMES = ["CalIt2", "GECCO", "PSM", "MSL", "SMD"]
ARMS = ["CATCH", "CATCH+SLR", "SLR-I", "QV-LD", "TF-MR", "TF-AR", "mean0", "PCA-Error", "CATCH INT8"]


def load(pattern):
    return [json.loads(p.read_text()) for p in sorted(OUT.glob(pattern))]


def stat(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "n": len(values)}


def main(target):
    summary = {"random": {}, "vus_pr": {}, "ap": {}, "meta": {}}
    for name in NAMES:
        meta = json.loads((OUT / f"META_{name}.json").read_text())
        pi, ratio = meta["test_anomaly_ratio"], meta["anomaly_ratio"]
        q = ratio / 100 * meta["n_thre"] / meta["n_test"]
        meta["theory"] = {"auroc": 0.5, "ap": pi, "f1": 2 * pi * q / (pi + q), "alarm_fraction": q}
        summary["meta"][name] = meta
        randoms = load(f"RANDOM_{name}_s*.json")
        vus_random = load(f"VUS_{name}_random_s*.json")
        assert len(randoms) == 20 and len(vus_random) == 20, (name, len(randoms), len(vus_random))
        row = {k: stat([r["metrics"][k] for r in randoms]) for k in ("auroc", "ap", "f1", "aff_f1", "precision", "recall")}
        row["vus_pr"] = stat([v["vus_pr"] for v in vus_random])
        row["threshold"] = stat([r["threshold"] for r in randoms])
        summary["random"][name] = row
        checks = json.loads((OUT / f"CHECK_{name}.json").read_text())
        assert all(c["ok"] for c in checks), name
        for arm in ARMS:
            tag = arm.replace(" ", "_").replace("+", "p")
            values = load(f"VUS_{name}_{tag}_s*.json")
            summary["vus_pr"].setdefault(arm, {})[name] = stat([v["vus_pr"] for v in values])
            summary["ap"].setdefault(arm, {})[name] = stat([c["ap"] for c in checks if c["arm"] == arm])
        summary["vus_pr"].setdefault("random", {})[name] = row["vus_pr"]
        summary["ap"].setdefault("random", {})[name] = row["ap"]
    with Path(target).open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=1)[:200])


if __name__ == "__main__":
    main(sys.argv[1])
