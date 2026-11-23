"""Explain V0 cost and event losses from frozen outputs; no new inference."""

import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent


def events(labels):
    edges = np.diff(np.pad(np.asarray(labels, dtype=int), (1, 1)))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def metrics(labels, prediction):
    tp = int(np.sum((labels == 1) & prediction))
    fp = int(np.sum((labels == 0) & prediction))
    fn = int(np.sum((labels == 1) & ~prediction))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "event_ids": [i + 1 for i, (a, b) in enumerate(events(labels)) if prediction[a:b].any()],
    }


def fold(matrix):
    count, width = matrix.shape
    values, coverage = np.zeros(count + width - 1), np.zeros(count + width - 1)
    for j in range(width):
        values[j:j + count] += matrix[:, j]
        coverage[j:j + count] += 1
    return values / coverage


def self_check():
    labels = np.array([0, 1, 1, 0, 1, 0])
    assert events(labels) == [(1, 3), (4, 5)]
    result = metrics(labels, np.array([0, 1, 0, 1, 0, 0], dtype=bool))
    assert result == {"tp": 1, "fp": 1, "fn": 2, "precision": .5, "recall": 1 / 3, "event_ids": [1]}
    np.testing.assert_array_equal(fold(np.array([[0., 1., 2.], [1., 2., 3.]])), np.arange(4))


def main():
    target = ROOT / "V0_DIAGNOSIS_20261023.json"
    if target.exists():
        raise FileExistsError(target)
    self_check()
    sources = []

    def load_json(path):
        sources.append(path)
        with path.open() as handle:
            return json.load(handle)

    costs = {}
    for name, path, candidate in (
        ("CalIt2_score", ROOT / "trials/score/SUMMARY.json", "original_consensus"),
        ("CalIt2_label", ROOT / "trials/label/SUMMARY.json", "original_consensus"),
        ("SMD_score", ROOT / "transfer/SUMMARY.json", "consensus"),
    ):
        saved = load_json(path)
        for code_name, expected_hash in saved["code_sha256"].items():
            code = ROOT / code_name
            assert hashlib.sha256(code.read_bytes()).hexdigest() == expected_hash
        rows = saved["results"]
        original_time = median(r["variants"]["original"]["cost"]["seconds"] for r in rows)
        candidate_time = median(r["variants"][candidate]["cost"]["seconds"] for r in rows)
        aggregation_time = median(r["variants"][candidate]["cost"]["aggregation_seconds"] for r in rows)
        base_windows = rows[0]["variants"]["original"]["cost"]["forward_windows"]
        new_windows = rows[0]["variants"][candidate]["cost"]["forward_windows"]
        costs[name] = {
            "original_windows": base_windows, "v0_windows": new_windows,
            "window_ratio": new_windows / base_windows,
            "original_median_seconds": original_time, "v0_median_seconds": candidate_time,
            "time_ratio": candidate_time / original_time,
            "aggregation_median_seconds": aggregation_time,
            "aggregation_fraction_of_v0_time": aggregation_time / candidate_time,
        }
    component_path = ROOT.parent / "catch_calit2_transfer_20261022/component_results/label/COMPONENTS.npz"
    sources.append(component_path)
    with np.load(component_path, allow_pickle=False) as old:
        temporal, frequency = old["temporal"], old["frequency"]
        dense_temporal = old["calibration_temporal"][1825 * 192:].reshape(2329, 192)
        dense_frequency = old["calibration_frequency"][1825 * 192:].reshape(2329, 192)
    mean_temporal, mean_frequency = fold(dense_temporal)[:2496], fold(dense_frequency)[:2496]
    draws = []
    for draw in range(3):
        saved = load_json(ROOT / "trials/label" / f"draw{draw}.json")["variants"]
        raw_path = ROOT / "trials/label" / f"draw{draw}.npz"
        sources.append(raw_path)
        with np.load(raw_path, allow_pickle=False) as raw:
            labels = raw["labels"][:2496]
            native = raw["original_scores"]
            dense = raw["original_dense"]
            reused = raw["original_reuse_only_scores"]
            v0 = raw["original_consensus_scores"]
            threshold = saved["original"]["threshold"]
            new_threshold = saved["original_consensus"]["threshold"]
            np.testing.assert_array_equal(reused, dense[::192].ravel())
            np.testing.assert_allclose(v0, fold(dense)[:2496], rtol=0, atol=1e-12)
            stages = {
                "native": metrics(labels, native > threshold),
                "same_context_dense_draw": metrics(labels, reused > threshold),
                "mean_original_threshold": metrics(labels, v0 > threshold),
                "v0": metrics(labels, v0 > new_threshold),
            }
            for key, record_name in (("native", "original"), ("same_context_dense_draw", "original_reuse_only"),
                                     ("mean_original_threshold", "original_consensus_original_threshold"), ("v0", "original_consensus")):
                for metric in ("tp", "fp", "fn"):
                    assert stages[key][metric] == saved[record_name]["confusion"][metric]
            native_pred, mean_old_pred, final_pred = native > threshold, v0 > threshold, v0 > new_threshold
            point_changes = {
                "true_positive_lost": np.flatnonzero((labels == 1) & native_pred & ~final_pred).tolist(),
                "true_positive_gained": np.flatnonzero((labels == 1) & ~native_pred & final_pred).tolist(),
                "false_positive_removed": int(np.sum((labels == 0) & native_pred & ~final_pred)),
                "false_positive_added": int(np.sum((labels == 0) & ~native_pred & final_pred)),
                "recalibration_tp_added": int(np.sum((labels == 1) & ~mean_old_pred & final_pred)),
                "recalibration_fp_added": int(np.sum((labels == 0) & ~mean_old_pred & final_pred)),
            }
            event_rows = []
            for event_id, (a, b) in enumerate(events(labels), start=1):
                peak = int(a + np.argmax(native[a:b]))
                lo, hi = max(0, peak - 191), min(peak + 1, len(dense))
                starts = np.arange(lo, hi)
                contexts = dense[starts, peak - starts]
                row = {
                    "event_id": event_id, "start": int(a), "end_exclusive": int(b),
                    "native_hit": event_id in stages["native"]["event_ids"],
                    "reuse_hit": event_id in stages["same_context_dense_draw"]["event_ids"],
                    "mean_old_hit": event_id in stages["mean_original_threshold"]["event_ids"],
                    "v0_hit": event_id in stages["v0"]["event_ids"],
                    "native_peak_point": peak, "native_peak_score": float(native[peak]),
                    "reused_score_at_native_peak": float(reused[peak]),
                    "v0_score_at_native_peak": float(v0[peak]),
                    "v0_event_peak_score": float(v0[a:b].max()),
                    "fraction_contexts_above_native_threshold": float(np.mean(contexts > threshold)),
                    "fraction_contexts_above_v0_threshold": float(np.mean(contexts > new_threshold)),
                }
                if draw == 0:
                    np.testing.assert_allclose(native[peak], temporal[peak] + .05 * frequency[peak], rtol=0, atol=1e-6)
                    np.testing.assert_allclose(v0[peak], mean_temporal[peak] + .05 * mean_frequency[peak], rtol=0, atol=1e-6)
                    row["temporal_score_change"] = float(mean_temporal[peak] - temporal[peak])
                    row["weighted_frequency_score_change"] = float(.05 * (mean_frequency[peak] - frequency[peak]))
                event_rows.append(row)
            draws.append({
                "draw": draw, "original_threshold": threshold, "v0_threshold": new_threshold,
                "stages": stages, "point_changes": point_changes, "events": event_rows,
            })
    result = {
        "status": "PASS", "model_name": "V0", "new_neural_runs": 0, "new_training_runs": 0,
        "costs": costs, "draws": draws,
        "caution": "Sequential counterfactual decomposition is path-dependent; native-to-dense-draw changes also include random masks and batch execution.",
        "source_sha256": {str(path.relative_to(ROOT.parent)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    with target.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print("V0_DIAGNOSIS_PASS", json.dumps(costs, sort_keys=True))
    for row in draws:
        print("DRAW", row["draw"], json.dumps({k: v for k, v in row.items() if k != "events"}, sort_keys=True))
        for event in row["events"]:
            if event["native_hit"] and not event["v0_hit"]:
                print("LOST_EVENT", row["draw"], json.dumps(event, sort_keys=True))


if __name__ == "__main__":
    main()
