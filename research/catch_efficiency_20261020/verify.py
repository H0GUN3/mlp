"""Verify persisted scores without importing the inference implementation."""

import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_json(name):
    with (RESULTS / name).open() as stream:
        return json.load(stream)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(labels, scores, threshold):
    prediction = scores > threshold
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


def main():
    benchmark = read_json("BENCHMARK.json")
    manifest = read_json("MANIFEST.json")
    train = read_json("TRAIN.json")
    with (ROOT / "config.json").open() as stream:
        config = json.load(stream)
    if file_hash(ROOT / "config.json") != manifest["config_sha256"]:
        raise AssertionError("Configuration changed")
    for name, expected in manifest["data_files"].items():
        if file_hash(ROOT / "data" / name) != expected:
            raise AssertionError(f"Data changed: {name}")
    for name, expected in manifest["source_files"].items():
        if file_hash(ROOT / "vendor/CATCH" / name) != expected:
            raise AssertionError(f"Source changed: {name}")
    checkpoint_hash = file_hash(RESULTS / "checkpoint.pt")
    assert checkpoint_hash == train["checkpoint_sha256"] == benchmark["checkpoint_sha256"]
    calibration = np.load(RESULTS / "calibration.npy", allow_pickle=False)
    threshold = float(np.percentile(calibration, config["threshold_percentile"]))
    assert threshold == benchmark["threshold"] == read_json("CALIBRATION.json")["threshold"]

    labels = np.loadtxt(ROOT / "data/test_label.csv", delimiter=",").astype(np.int64)
    assert len(labels) == manifest["test_shape"][0]
    assert set(np.unique(labels)).issubset({0, 1})
    records = benchmark["records"]
    expected_keys = {(arm, rep) for arm in ("original", "device", "fold") for rep in range(config["measured_passes"])}
    assert {(record["arm"], record["repetition"]) for record in records} == expected_keys
    assert len(records) == len(expected_keys)
    arrays = {}
    for record in records:
        path = RESULTS / record["score_file"]
        assert file_hash(path) == record["score_file_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["scores"]
        expected_length = len(labels) // config["model_overrides"]["seq_len"] * config["model_overrides"]["seq_len"]
        assert scores.shape == (expected_length,)
        assert record["scored_rows"] == expected_length
        assert np.isfinite(scores).all()
        arrays[(record["arm"], record["repetition"])] = scores

    reference = arrays[("original", 0)]
    evaluated_labels = labels[:len(reference)]
    comparisons = []
    baseline_metrics = metrics(evaluated_labels, reference, threshold)
    for (arm, repetition), scores in arrays.items():
        np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=1e-6)
        mismatch = int(np.count_nonzero((scores > threshold) != (reference > threshold)))
        assert mismatch == 0, (arm, repetition, mismatch)
        current_metrics = metrics(evaluated_labels, scores, threshold)
        for name in ("precision", "recall", "f1", "auroc", "auprc"):
            tolerance = 1e-6 if name in ("auroc", "auprc") else 0
            assert abs(current_metrics[name] - baseline_metrics[name]) <= tolerance, name
        comparisons.append({
            "arm": arm,
            "repetition": repetition,
            "max_score_difference": float(np.max(np.abs(scores - reference))),
            "mean_score_difference": float(np.mean(np.abs(scores - reference))),
            "prediction_mismatches": mismatch,
            "metrics": current_metrics,
        })
    performance = {}
    for arm in ("original", "device", "fold"):
        selected = [record for record in records if record["arm"] == arm]
        performance[arm] = {
            "median_wall_seconds": statistics.median(record["wall_seconds"] for record in selected),
            "wall_seconds": [record["wall_seconds"] for record in selected],
            "peak_allocated_bytes": max(record["peak_allocated_bytes"] for record in selected),
            "peak_reserved_bytes": max(record["peak_reserved_bytes"] for record in selected),
        }
    result = {
        "status": "PASS",
        "series": manifest["series"],
        "scored_points": len(reference),
        "native_unscored_tail": len(labels) - len(reference),
        "evaluated_anomalous_points": int(evaluated_labels.sum()),
        "unscored_tail_anomalous_points": int(labels[len(reference):].sum()),
        "threshold": threshold,
        "comparisons": comparisons,
        "performance": performance,
        "source_data_checkpoint_unchanged": True,
        "point_adjustment": False,
        "independence": "Verifier imports neither experiment.py nor optimized.py.",
    }
    with (RESULTS / "VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("VERIFY_PASS", len(reference), "points", len(comparisons), "paired passes")
    for arm, entry in performance.items():
        print(arm, entry)
    print("METRICS", baseline_metrics)


if __name__ == "__main__":
    main()
