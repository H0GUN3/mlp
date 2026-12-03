"""slr-refmetrics: random-score baselines and VUS-PR reference values (PROTOCOL.md, slr-refmetrics, 2026-11-24).

Usage: refmetrics.py <dataset> [<dataset> ...]
Per dataset: (0) TSB-AD sliding window from the full-series first channel, (1) pipeline check of every saved
score file against its MEASURE/INT8 JSON, (2) random baseline thresholds + gate.metrics in this process (seeds 0-19),
(3) VUS-PR for all saved arms and the 20 random seeds in a CPU pool of 8. One JSON per item under out/;
existing files are never overwritten (a finished item is skipped).
"""

import importlib.util
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from gate import load_unit, metrics, pad, recipe, train_val_split  # noqa: E402


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TSB = load_path("tsb_basic_metrics", HERE / "tsb_ad_src/basic_metrics.py")
SW = load_path("tsb_sliding_windows", HERE / "tsb_ad_src/slidingWindows_npacf.py")
OUT = HERE / "out"
SEEDS = range(20)
L = 192
ARMS = {"CATCH": ("original_harness", (0, 1, 2)), "CATCH+SLR": ("linear_harness", (0, 1, 2)),
        "SLR-I": ("qv_harness", (0, 1, 2)), "QV-LD": ("qvpaper_harness", (0, 1, 2)),
        "TF-MR": ("tfmr_harness", (0,)), "TF-AR": ("tfar_harness", (0,)),
        "mean0": ("f1mean0v3_harness", (0,)), "PCA-Error": ("f1pcaerrv2_harness", (0,)),
        "CATCH INT8": ("INT8", (0, 1, 2))}


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)


def arm_files(name, arm, seed):
    stem, _ = ARMS[arm]
    if stem == "INT8":
        base = ROOT / "analysis/slr_measure" / f"INT8_{name}_s{seed}"
        return Path(f"{base}_outputs.npz"), Path(f"{base}.json")
    folder = ROOT / "runs" / name / f"seed{seed}" / "slr_exec"
    return folder / f"{stem}_outputs.npz", folder / f"MEASURE_{stem}.json"


def random_test_scores(seed, n_fit, n_test):
    rng = np.random.default_rng(seed)
    u_fit = rng.random(n_fit, dtype=np.float32)
    u_test = rng.random(n_test, dtype=np.float32)
    return u_fit, u_test


def vus_pr(labels, scores, window):
    *_, vus_roc, vus_pr_value = TSB.generate_curve(labels.astype(int), scores, window, "opt", 250)
    return float(vus_pr_value), float(vus_roc)


def vus_job(job):
    target, labels, window, kind, payload = job
    if target.exists():
        return str(target), "skip"
    began = time.perf_counter()
    if kind == "random":
        seed, n_fit = payload
        _, u_test = random_test_scores(seed, n_fit, len(labels))
        n_thre = (len(labels) // L) * L
        scores = pad(u_test[:n_thre], len(labels))
        info = {"seed": seed}
    else:
        npz, arm, seed = payload
        scores = pad(np.load(npz)["scores"], len(labels))
        info = {"arm": arm, "seed": seed, "scores_file": str(npz)}
    value, vus_roc = vus_pr(labels, np.asarray(scores, dtype=np.float64), window)
    save(target, {**info, "vus_pr": value, "vus_roc": vus_roc, "sliding_window": window,
                  "seconds": time.perf_counter() - began})
    return str(target), round(value, 4)


def main(names):
    OUT.mkdir(exist_ok=True)
    for name in names:
        frame, split = load_unit(name)
        train, test = frame.iloc[:split], frame.iloc[split:]
        labels = test.label.to_numpy().astype(np.int64)
        features = frame.drop(columns="label").to_numpy(dtype=np.float64)
        window = int(SW.find_length_rank(features[:, 0].reshape(-1, 1), rank=1))
        ratio = float(recipe(name)["anomaly_ratio"])
        fit, _ = train_val_split(train.drop(columns="label"), 0.8, None)
        n_fit, n_test = len(fit), len(test)
        n_thre = (n_test // L) * L
        meta = OUT / f"META_{name}.json"
        if not meta.exists():
            save(meta, {"dataset": name, "sliding_window": window, "anomaly_ratio": ratio, "n_fit": n_fit,
                        "n_test": n_test, "n_thre": n_thre, "test_anomaly_ratio": float(labels.mean())})
        print("META", name, window, ratio, n_fit, n_test, n_thre, flush=True)

        jobs, checks = [], []
        for arm, (_, seeds) in ARMS.items():
            for seed in seeds:
                npz, ref = arm_files(name, arm, seed)
                stored = np.load(npz)
                again = metrics(labels, stored["alarms"], stored["scores"])
                expected = json.loads(ref.read_text())["metrics"]
                gaps = {k: abs(again[k] - expected[k]) for k in ("auroc", "ap", "aff_f1")}
                ok = max(gaps.values()) <= 1e-9
                checks.append({"arm": arm, "seed": seed, "ok": ok, "max_gap": max(gaps.values()),
                               "ap": again["ap"], "auroc": again["auroc"], "aff_f1": again["aff_f1"]})
                if ok:
                    tag = arm.replace(" ", "_").replace("+", "p")
                    jobs.append((OUT / f"VUS_{name}_{tag}_s{seed}.json", labels, window, "arm", (npz, arm, seed)))
                else:
                    print("CHECK_FAIL", name, arm, seed, gaps, flush=True)
        check_path = OUT / f"CHECK_{name}.json"
        if not check_path.exists():
            save(check_path, checks)
        print("CHECK", name, sum(c["ok"] for c in checks), "/", len(checks), flush=True)

        for seed in SEEDS:
            target = OUT / f"RANDOM_{name}_s{seed}.json"
            if not target.exists():
                began = time.perf_counter()
                u_fit, u_test = random_test_scores(seed, n_fit, n_test)
                windows = np.lib.stride_tricks.sliding_window_view
                combined = np.concatenate([windows(u_fit, L).reshape(-1), windows(u_test, L).reshape(-1)])
                threshold = float(np.percentile(combined, 100 - ratio))
                n_combined = len(combined)
                del combined
                scores = u_test[:n_thre]
                alarms = (scores > threshold).astype(int)
                save(target, {"seed": seed, "threshold": threshold, "combined_len": n_combined,
                              "metrics": metrics(labels, alarms, scores), "seconds": time.perf_counter() - began})
            jobs.append((OUT / f"VUS_{name}_random_s{seed}.json", labels, window, "random", (seed, n_fit)))
        print("RANDOM_DONE", name, flush=True)

        with get_context("fork").Pool(8) as pool:
            for result in pool.imap_unordered(vus_job, jobs):
                print("VUS", *result, flush=True)
        print("DATASET_DONE", name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
