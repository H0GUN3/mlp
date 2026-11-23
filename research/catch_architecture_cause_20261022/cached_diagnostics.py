"""Inspect context variability and error geometry using existing saved outputs."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "catch_calit2_transfer_20261022"
BASE = ROOT.parent / "catch_baseline_reproduction_20261021"
VENDOR = ROOT.parent / "catch_efficiency_20261020/vendor/CATCH"
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
from affiliation.generics import convert_vector_to_events


def context_moments(matrix):
    count, width = matrix.shape
    total = count + width - 1
    sums, squares, coverage = np.zeros(total), np.zeros(total), np.zeros(total)
    for offset in range(width):
        values = matrix[:, offset].astype(np.float64)
        sums[offset:offset + count] += values
        squares[offset:offset + count] += values * values
        coverage[offset:offset + count] += 1
    mean = sums / coverage
    variance = np.maximum(0, squares / coverage - mean * mean)
    return mean, np.sqrt(variance), coverage


def main():
    with np.load(PREV / "component_results/label/COMPONENTS.npz", allow_pickle=False) as archive:
        cal_t, cal_f = archive["calibration_temporal"], archive["calibration_frequency"]
    train_values = 1825 * 192
    assert len(cal_t) == len(cal_f) == 797568
    matrix = (cal_t[train_values:] + 0.05 * cal_f[train_values:]).reshape(2329, 192)
    with np.load(BASE / "results/label/OUTPUTS.npz", allow_pickle=False) as archive:
        labels, pred = archive["labels"], archive["padded_output"]
        native_scores = archive["native_scores"]
    with (PREV / "component_results/label/RESULT.json").open() as stream:
        threshold = json.load(stream)["results"]["combined"]["threshold_from_scores_only"]
    with np.load(PREV / "component_results/label/temporal.npz", allow_pickle=False) as archive:
        temporal_pred = np.pad(archive["native_output"], (0, 24))

    mean, std, coverage = context_moments(matrix)
    # Same physical nonoverlap windows, but a different native stochastic/batch context.
    matched_context = matrix[::192].reshape(-1)
    assert len(matched_context) == len(native_scores) == 2496
    matched_full = np.pad(matched_context, (0, 24))
    matched_pred = np.pad((matched_context > threshold).astype(int), (0, 24))
    event_list = convert_vector_to_events(labels)
    lengths = [end - start for start, end in event_list]
    positives = np.flatnonzero(labels)
    false_positives = np.flatnonzero((pred == 1) & (labels == 0))
    distances = np.min(np.abs(false_positives[:, None] - positives[None, :]), axis=1)

    groups = {}
    for name, mask in {
        "TP": (labels[:2496] == 1) & (pred[:2496] == 1),
        "FN": (labels[:2496] == 1) & (pred[:2496] == 0),
        "FP": (labels[:2496] == 0) & (pred[:2496] == 1),
        "TN": (labels[:2496] == 0) & (pred[:2496] == 0),
    }.items():
        groups[name] = {
            "points": int(mask.sum()),
            "median_context_std": float(np.median(std[:2496][mask])),
            "median_context_relative_std": float(np.median(std[:2496][mask] / np.maximum(mean[:2496][mask], 1e-12))),
            "median_native_relative_to_context_mean": float(np.median(
                (native_scores[mask] - mean[:2496][mask]) / np.maximum(std[:2496][mask], 1e-12)
            )),
        }
    result = {
        "status": "CACHED_DIAGNOSTICS_COMPLETE", "new_neural_runs": 0,
        "event_lengths": lengths, "event_max_length": max(lengths), "window_length": 192,
        "context_coverage_min_max": [int(coverage.min()), int(coverage.max())],
        "groups": groups,
        "same_window_different_native_draw": {
            "score_mae": float(np.mean(np.abs(matched_context - native_scores))),
            "max_score_difference": float(np.max(np.abs(matched_context - native_scores))),
            "decision_mismatches": int(np.count_nonzero(matched_pred != pred)),
            "auroc": float(roc_auc_score(labels, matched_full)),
            "auprc": float(average_precision_score(labels, matched_full)),
            "raw_f1": float(f1_score(labels, matched_pred)),
            "attribution_limit": "Different random masks and batch execution; not an isolated context-effect test.",
        },
        "frequency_addition_decision_effect": {
            "mismatches_combined_vs_temporal": int(np.count_nonzero(pred != temporal_pred)),
            "fp_added": int(np.count_nonzero((pred == 1) & (temporal_pred == 0) & (labels == 0))),
            "fp_removed": int(np.count_nonzero((pred == 0) & (temporal_pred == 1) & (labels == 0))),
        },
        "fp_distance_to_true_anomaly": {
            "median": float(np.median(distances)),
            "within_31_points": int(np.count_nonzero(distances <= 31)),
            "total": len(false_positives),
        },
        "interpretation": "Descriptive evidence only. No consensus predictor is evaluated or selected here.",
    }
    np.savez_compressed(ROOT / "CONTEXT_MOMENTS.npz", mean=mean, std=std, coverage=coverage)
    with (ROOT / "CACHED_DIAGNOSTICS.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("CACHED_DIAGNOSTICS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
