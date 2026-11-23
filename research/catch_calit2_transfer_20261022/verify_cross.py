"""Evaluate persisted cross-checks without importing the inference/transform code."""

import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "catch_baseline_reproduction_20261021"
VENDOR = ROOT.parent / "catch_efficiency_20261020/vendor/CATCH"
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
events = importlib.import_module("affiliation.generics").convert_vector_to_events
event_pr = importlib.import_module("affiliation.metrics").pr_from_events


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(labels, output, scores, mode):
    score = np.pad(scores, (0, len(labels) - len(scores)))
    result = {"auroc": float(roc_auc_score(labels, score)),
              "auprc": float(average_precision_score(labels, score))}
    if mode == "label":
        pred = np.pad(output, (0, len(labels) - len(output)))
        pr = event_pr(events(pred), events(labels), (0, len(labels)))
        p, r = float(pr["precision"]), float(pr["recall"])
        result.update({"f1": float(f1_score(labels, pred)), "affiliation_f1": 2 * p * r / (p + r)})
    return result


def main():
    result = {"status": "CROSS_EXECUTION_VERIFIED", "modes": {}, "new_training_runs": 0}
    for mode in ("score", "label"):
        folder = ROOT / "results" / mode
        provenance = read_json(folder / "PROVENANCE.json")
        manifest = provenance["base_manifest"]
        for name, expected in manifest["source_files"].items():
            assert sha(VENDOR / name) == expected
        for name, expected in manifest["data_files"].items():
            assert sha(BASE / "data" / name) == expected
        for name, expected in provenance["code_sha256"].items():
            assert sha(ROOT / name) == expected
        assert sha(ROOT / "PROTOCOL.md") == provenance["protocol_sha256"]
        assert sha(BASE / "results" / mode / "checkpoint.pt") == provenance["checkpoint_sha256"]
        assert sha(BASE / "results" / mode / "OUTPUTS.npz") == provenance["source_outputs_sha256"]
        assert sha(ROOT.parent / "catch_affine_fusion_20261020/fusion.py") == provenance["fusion_sha256"]
        assert sha(ROOT.parent / "catch_efficiency_20261020/optimized.py") == provenance["aggregation_sha256"]
        with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
            labels, base_output, base_scores = archive["labels"], archive["native_output"], archive["native_scores"]
        expected_metrics = metrics(labels, base_output, base_scores, mode)
        rows = read_json(folder / "EXECUTION.json")["records"]
        keys = {(row["arm"], row["repetition"]) for row in rows}
        assert len(rows) == 7 and keys == {
            *(("reference", i) for i in range(3)), *(("fused", i) for i in range(3)), ("reference_after", 0)
        }
        for row in rows:
            path = folder / row["file"]
            assert sha(path) == row["sha256"]
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["labels"], labels)
                output, scores = archive["native_output"], archive["native_scores"]
            assert len(scores) == len(output) == 2496 and np.isfinite(scores).all()
            if mode == "score":
                np.testing.assert_array_equal(output, scores)
            observed = metrics(labels, output, scores, mode)
            quality = all(abs(observed[k] - expected_metrics[k]) <= 1e-6 for k in ("auroc", "auprc"))
            if mode == "label":
                quality = quality and np.array_equal(output, base_output) and all(
                    observed[k] == expected_metrics[k] for k in ("f1", "affiliation_f1")
                )
            assert bool(quality) == row["quality_pass"]
            numeric = bool(np.allclose(scores, base_scores, rtol=1e-5, atol=1e-6))
            assert numeric == row["numerical_pass"]
            for key, value in observed.items():
                assert value == row["metrics"][key]
            if row["arm"] != "fused":
                assert quality and numeric
        arms = {}
        for arm in ("reference", "fused", "reference_after"):
            selected = [row for row in rows if row["arm"] == arm]
            arms[arm] = {
                "median_seconds": statistics.median(row["wall_seconds"] for row in selected),
                "wall_seconds": [row["wall_seconds"] for row in selected],
                "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in selected),
                "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in selected),
                "parameters": selected[0]["parameters"],
            }
        composition = read_json(folder / "COMPOSITION.json")
        extra = sum(value["composition_seconds"] for value in composition.values())
        saving = min(arms["reference"]["median_seconds"], arms["reference_after"]["median_seconds"]) - arms["fused"]["median_seconds"]
        fused_rows = [row for row in rows if row["arm"] == "fused"]
        result["modes"][mode] = {
            "quality_pass": all(row["quality_pass"] for row in fused_rows),
            "numerical_pass": all(row["numerical_pass"] for row in fused_rows),
            "reference_metrics": expected_metrics, "candidate_metrics": fused_rows[0]["metrics"],
            "performance": arms, "composition_seconds": extra,
            "break_even_calls": extra / saving if saving > 0 else None,
            "reference_drift_percent": 100 * (arms["reference_after"]["median_seconds"] / arms["reference"]["median_seconds"] - 1),
        }
    result["all_quality_pass"] = all(row["quality_pass"] for row in result["modes"].values())
    with (ROOT / "results/VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("CROSS_VERIFIED", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
