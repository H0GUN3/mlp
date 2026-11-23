"""Inspect persisted failed scores without weakening or rerunning the gate."""

import json
from pathlib import Path

import numpy as np

from verify_results import BASE, digest, event_conversion, event_metrics, raw_metrics, read_json

OUT = Path(__file__).resolve().parent / "results"


def affiliation(labels, prediction):
    result = event_metrics(
        event_conversion(prediction), event_conversion(labels), (0, len(labels))
    )
    p, r = float(result["precision"]), float(result["recall"])
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r)}


def main():
    provenance = read_json(OUT / "PROVENANCE.json")
    with np.load(BASE / "results/device-0.npz", allow_pickle=False) as archive:
        expected = archive["scores"]
    failed_path = OUT / "fused-0-warm-failure.npz"
    with np.load(failed_path, allow_pickle=False) as archive:
        candidate = archive["scores"]
    assert expected.shape == candidate.shape
    assert np.isfinite(expected).all() and np.isfinite(candidate).all()
    labels = np.loadtxt(BASE / "data/test_label.csv", delimiter=",").astype(np.int64)[:len(expected)]
    threshold = provenance["threshold"]
    assert threshold == read_json(BASE / "results/CALIBRATION.json")["threshold"]
    expected_prediction = expected > threshold
    prediction = candidate > threshold
    diff = np.abs(candidate.astype(np.float64) - expected.astype(np.float64))
    violations = ~np.isclose(candidate, expected, rtol=1e-5, atol=1e-6)
    assert violations.any(), "The recorded failed gate should remain failed."
    biggest = int(np.argmax(diff))
    baseline_metrics = raw_metrics(labels, expected, threshold)
    candidate_metrics = raw_metrics(labels, candidate, threshold)
    result = {
        "status": "ANALYZED_FAILURE",
        "original_score_contract": "FAIL; unchanged rtol=1e-5, atol=1e-6",
        "scored_points": len(expected),
        "tolerance_violations": int(violations.sum()),
        "prediction_mismatches": int(np.count_nonzero(prediction != expected_prediction)),
        "max_absolute_score_difference": float(diff.max()),
        "mean_absolute_score_difference": float(diff.mean()),
        "max_difference_at_violations": float(diff[violations].max()),
        "closest_threshold_margin_at_violations": float(np.min(np.abs(expected[violations] - threshold))),
        "largest_absolute_difference_example": {
            "index": biggest,
            "reference_score": float(expected[biggest]),
            "fused_score": float(candidate[biggest]),
            "label": int(labels[biggest]),
            "violates_tolerance": bool(violations[biggest]),
        },
        "reference_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "metric_differences": {
            name: float(candidate_metrics[name] - baseline_metrics[name])
            for name in ("precision", "recall", "f1", "auroc", "auprc")
        },
        "reference_affiliation": affiliation(labels, expected_prediction),
        "candidate_affiliation": affiliation(labels, prediction),
        "failed_scores_sha256": digest(failed_path),
        "new_inference_runs": 0,
        "performance_comparison": "Not executed after the numerical gate failure.",
    }
    with (OUT / "FAILURE_ANALYSIS.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("FAILURE_ANALYZED", result["tolerance_violations"], "numerical violations",
          result["prediction_mismatches"], "prediction mismatches")
    print("METRIC_DIFFERENCES", result["metric_differences"])
    print("AFFILIATION", result["reference_affiliation"], result["candidate_affiliation"])
    print("SCORE_DIFFERENCES", {key: result[key] for key in (
        "max_absolute_score_difference", "mean_absolute_score_difference",
        "max_difference_at_violations", "closest_threshold_margin_at_violations"
    )})


if __name__ == "__main__":
    main()
