"""Independently assess saved quality-track outputs; retain numerical FAILs."""

import json
from pathlib import Path
import statistics

import numpy as np

from verify_results import BASE, digest, event_conversion, event_metrics, raw_metrics, read_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "quality_results"


def main():
    provenance = read_json(OUT / "PROVENANCE.json")
    old = provenance["prior_provenance"]
    execution = read_json(OUT / "EXECUTION.json")
    composition = read_json(OUT / "COMPOSITION.json")
    for name, before in provenance["preserved_failure_files"].items():
        assert digest(ROOT / name) == before
    for name, before in {**old["code_sha256"], **provenance["code_sha256"]}.items():
        assert digest(ROOT / name) == before
    for name, before in old["source_files"].items():
        assert digest(BASE / "vendor/CATCH" / name) == before
    for name, before in old["data_files"].items():
        assert digest(BASE / "data" / name) == before
    assert digest(BASE / "results/checkpoint.pt") == old["checkpoint_sha256"] == execution["checkpoint_sha256"]
    with np.load(BASE / "results/device-0.npz", allow_pickle=False) as archive:
        reference = archive["scores"]
    labels_all = np.loadtxt(BASE / "data/test_label.csv", delimiter=",").astype(np.int64)
    labels = labels_all[:len(reference)]
    threshold = old["threshold"]
    assert threshold == read_json(BASE / "results/CALIBRATION.json")["threshold"]
    baseline = raw_metrics(labels, reference, threshold)
    expected_prediction = reference > threshold
    affiliation = event_metrics(
        event_conversion(expected_prediction), event_conversion(labels), (0, len(labels))
    )
    p, r = float(affiliation["precision"]), float(affiliation["recall"])
    affiliation_f1 = 2 * p * r / (p + r)
    expected_keys = {
        *(("reference", i) for i in range(3)),
        *(("fused", i) for i in range(3)), ("reference_after", 0)
    }
    records = execution["records"]
    assert len(records) == len(expected_keys)
    assert {(x["arm"], x["repetition"]) for x in records} == expected_keys
    assessments = []
    for row in records:
        path = ROOT / row["evidence_dir"] / row["score_file"]
        assert digest(path) == row["score_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["scores"]
        assert scores.shape == reference.shape and np.isfinite(scores).all()
        violations = int(np.count_nonzero(~np.isclose(scores, reference, rtol=1e-5, atol=1e-6)))
        assert row["numerical_violations"] == violations
        assert row["numerical_contract"] == ("FAIL" if violations else "PASS")
        mismatches = int(np.count_nonzero((scores > threshold) != expected_prediction))
        assert mismatches == 0
        metrics = raw_metrics(labels, scores, threshold)
        for name in ("precision", "recall", "f1", "auroc", "auprc"):
            tolerance = 1e-6 if name in ("auroc", "auprc") else 0
            assert abs(metrics[name] - baseline[name]) <= tolerance, (row["arm"], name)
        assessments.append({
            "arm": row["arm"], "repetition": row["repetition"],
            "quality_contract": "PASS",
            "numerical_contract": "FAIL" if violations else "PASS",
            "numerical_violations": violations,
            "prediction_mismatches": mismatches,
            "raw_metrics": metrics,
            "affiliation_f1": affiliation_f1,
            "affiliation_basis": "identical full prediction vectors"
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
    prep = sum(composition[name]["composition_seconds"] for name in ("head_f1", "head_f2"))
    before = performance["reference"]["median_wall_seconds"]
    after = performance["reference_after"]["median_wall_seconds"]
    candidate = performance["fused"]["median_wall_seconds"]
    saving = min(before, after) - candidate
    result = {
        "status": "QUALITY_PASS_WITH_NUMERICAL_NON_EQUIVALENCE",
        "user_selected_criterion": "경보·지표 보존",
        "original_score_contract": "FAIL, preserved unchanged",
        "assessments": assessments,
        "performance": performance,
        "composition_seconds": prep,
        "composition_peak_allocated_bytes": max(
            composition[name]["composition_peak_allocated_bytes"] for name in ("head_f1", "head_f2")
        ),
        "break_even_calls_conservative": prep / saving if saving > 0 else None,
        "reference_drift_percent": 100 * (after / before - 1),
        "scored_points": len(reference),
        "native_unscored_tail": len(labels_all) - len(reference),
        "threshold": threshold,
        "new_training_runs": 0,
        "source_data_checkpoint_unchanged": True,
        "prior_failure_unchanged": True,
        "point_adjustment": False,
        "independence": "This verifier imports neither fusion.py nor quality_run.py.",
    }
    with (OUT / "VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("QUALITY_VERIFY_PASS_NUMERIC_FAIL", len(assessments), "passes", len(reference), "points")
    print("PERFORMANCE", performance)
    print("COMPOSITION_SECONDS", prep, "BREAK_EVEN", result["break_even_calls_conservative"])
    print("REFERENCE_DRIFT", result["reference_drift_percent"])
    print("AFFILIATION_F1", affiliation_f1)


if __name__ == "__main__":
    main()
