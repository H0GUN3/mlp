"""Read saved scores; do not import the affine transformation implementation."""

import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
BASE = ROOT.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "vendor/CATCH/ts_benchmark/evaluation/metrics"))

from verify import metrics as raw_metrics

event_conversion = importlib.import_module("affiliation.generics").convert_vector_to_events
event_metrics = importlib.import_module("affiliation.metrics").pr_from_events


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    provenance = read_json(OUT / "PROVENANCE.json")
    execution = read_json(OUT / "EXECUTION.json")
    fusion = read_json(OUT / "FUSION.json")
    assert provenance["checkpoint_sha256"] == digest(BASE / "results/checkpoint.pt")
    assert execution["checkpoint_sha256_after"] == provenance["checkpoint_sha256"]
    for name, value in provenance["source_files"].items():
        assert digest(BASE / "vendor/CATCH" / name) == value
    for name, value in provenance["data_files"].items():
        assert digest(BASE / "data" / name) == value
    for name, value in provenance["code_sha256"].items():
        assert digest(ROOT / name) == value
    with np.load(BASE / "results/device-0.npz", allow_pickle=False) as archive:
        expected = archive["scores"]
    labels_all = np.loadtxt(BASE / "data/test_label.csv", delimiter=",").astype(np.int64)
    labels = labels_all[:len(expected)]
    threshold = provenance["threshold"]
    assert threshold == read_json(BASE / "results/CALIBRATION.json")["threshold"]
    expected_prediction = expected > threshold
    baseline = raw_metrics(labels, expected, threshold)
    affiliation = event_metrics(
        event_conversion(expected_prediction),
        event_conversion(labels),
        (0, len(labels)),
    )
    p, r = float(affiliation["precision"]), float(affiliation["recall"])
    affiliation_f1 = 2 * p * r / (p + r)
    expected_keys = {
        *(("reference", i) for i in range(3)),
        *(("fused", i) for i in range(3)),
        ("reference_after", 0),
    }
    records = execution["records"]
    assert len(records) == len(expected_keys)
    assert {(v["arm"], v["repetition"]) for v in records} == expected_keys
    comparisons = []
    for row in records:
        path = OUT / row["score_file"]
        assert digest(path) == row["score_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["scores"]
        assert scores.shape == expected.shape and np.isfinite(scores).all()
        np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)
        prediction = scores > threshold
        mismatch = int(np.count_nonzero(prediction != expected_prediction))
        assert mismatch == 0
        observed = raw_metrics(labels, scores, threshold)
        for key in ("precision", "recall", "f1", "auroc", "auprc"):
            tolerance = 1e-6 if key in ("auroc", "auprc") else 0
            assert abs(observed[key] - baseline[key]) <= tolerance, (row["arm"], key)
        comparisons.append({
            "arm": row["arm"],
            "repetition": row["repetition"],
            "max_score_difference": float(np.max(np.abs(scores - expected))),
            "mean_score_difference": float(np.mean(np.abs(scores - expected))),
            "prediction_mismatches": mismatch,
            "raw_metrics": observed,
            "affiliation_f1": affiliation_f1,
            "affiliation_identity_basis": "identical full binary prediction vectors",
        })
    performance = {}
    for arm in ("reference", "fused", "reference_after"):
        rows = [row for row in records if row["arm"] == arm]
        performance[arm] = {
            "median_wall_seconds": statistics.median(row["wall_seconds"] for row in rows),
            "wall_seconds": [row["wall_seconds"] for row in rows],
            "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
            "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
            "parameters": rows[0]["parameters"],
        }
    prep_seconds = sum(fusion[name]["composition_seconds"] for name in ("head_f1", "head_f2"))
    before = performance["reference"]["median_wall_seconds"]
    after = performance["reference_after"]["median_wall_seconds"]
    candidate = performance["fused"]["median_wall_seconds"]
    saving = min(before, after) - candidate
    result = {
        "status": "PASS",
        "scored_points": len(expected),
        "unscored_native_tail": len(labels_all) - len(expected),
        "comparisons": comparisons,
        "performance": performance,
        "composition_seconds": prep_seconds,
        "composition_peak_allocated_bytes": max(
            fusion[name]["composition_peak_allocated_bytes"] for name in ("head_f1", "head_f2")
        ),
        "break_even_calls_conservative": prep_seconds / saving if saving > 0 else None,
        "source_data_checkpoint_unchanged": True,
        "point_adjustment": False,
        "new_training_runs": 0,
        "reference_after_drift_percent": 100 * (after / before - 1),
        "affiliation": {"precision": p, "recall": r, "f1": affiliation_f1},
        "verification_scope": "same learned function at fixed weights; not a standard-compiler or cross-dataset comparison",
    }
    with (OUT / "VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("VERIFY_PASS", len(comparisons), "passes", len(expected), "points")
    print("PERFORMANCE", performance)
    print("COMPOSITION_SECONDS", prep_seconds)
    print("AFFILIATION", result["affiliation"])


if __name__ == "__main__":
    main()
