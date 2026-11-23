"""User-approved quality track; preserve the original failed numerical check."""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import traceback

import numpy as np
import torch

import run_check as runner
from fusion import apply_fusion
from verify_results import digest, raw_metrics, read_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "quality_results"
ORIGINAL_NUMERIC_GATE = runner.score_gate


def save(name, value):
    runner.existing.save_json(OUT / name, value)


def quality_assessment(scores, reference, labels, threshold, baseline=None):
    if scores.shape != reference.shape or not np.isfinite(scores).all():
        raise AssertionError("Invalid scores.")
    numerical_failure = None
    try:
        ORIGINAL_NUMERIC_GATE(scores, reference, threshold)
    except AssertionError as error:
        numerical_failure = str(error)
    mismatches = int(np.count_nonzero((scores > threshold) != (reference > threshold)))
    if mismatches:
        raise AssertionError(f"QUALITY_FAIL: {mismatches} prediction mismatches")
    baseline = raw_metrics(labels, reference, threshold) if baseline is None else baseline
    observed = raw_metrics(labels, scores, threshold)
    for name in ("precision", "recall", "f1", "auroc", "auprc"):
        tolerance = 1e-6 if name in ("auroc", "auprc") else 0
        if abs(observed[name] - baseline[name]) > tolerance:
            raise AssertionError(f"QUALITY_FAIL: {name}")
    return {
        "quality_contract": "PASS",
        "numerical_contract": "FAIL" if numerical_failure else "PASS",
        "numerical_failure_message": numerical_failure,
        "numerical_violations": int(np.count_nonzero(
            ~np.isclose(scores, reference, rtol=1e-5, atol=1e-6)
        )),
        "prediction_mismatches": mismatches,
        "max_score_difference": float(np.max(np.abs(scores.astype(np.float64) - reference))),
        "mean_score_difference": float(np.mean(np.abs(scores.astype(np.float64) - reference))),
        "metrics": observed,
    }


@contextmanager
def quality_track(labels, baseline):
    old_out, old_gate = runner.OUT, runner.score_gate
    runner.OUT = OUT
    runner.score_gate = lambda scores, expected, threshold: quality_assessment(
        scores, expected, labels, threshold, baseline
    )
    try:
        yield
    finally:
        runner.OUT, runner.score_gate = old_out, old_gate


def main():
    if OUT.exists():
        raise FileExistsError("Do not overwrite an existing quality-track attempt.")
    OUT.mkdir()
    old = read_json(ROOT / "results/PROVENANCE.json")
    for name, expected_hash in old["code_sha256"].items():
        if digest(ROOT / name) != expected_hash:
            raise AssertionError(f"Transformation/reference code changed: {name}")
    runner.existing.setup_runtime()
    runner.existing.validate_manifest()
    with np.load(runner.BASE / "results/device-0.npz", allow_pickle=False) as archive:
        expected = archive["scores"]
    labels = np.loadtxt(runner.BASE / "data/test_label.csv", delimiter=",").astype(np.int64)[:len(expected)]
    threshold = old["threshold"]
    baseline_metrics = raw_metrics(labels, expected, threshold)
    preserved = {
        name: digest(ROOT / name)
        for name in (
            "PROTOCOL.md", "results/FAILURE.json", "results/FAILURE_ANALYSIS.json",
            "results/fused-0-warm-failure.npz"
        )
    }
    save("PROVENANCE.json", {
        "prior_provenance": old,
        "preserved_failure_files": preserved,
        "user_selected_criterion": "경보·지표 보존",
        "code_sha256": {
            name: digest(ROOT / name)
            for name in ("quality_run.py", "quality_verify.py", "test_quality.py", "QUALITY_AMENDMENT.md")
        },
    })
    reference_records = []
    for repetition in range(3):
        receipt = read_json(ROOT / "results" / f"reference-{repetition}.json")
        path = ROOT / "results" / receipt["score_file"]
        assert digest(path) == receipt["score_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            values = archive["scores"]
        receipt.update(quality_assessment(values, expected, labels, threshold, baseline_metrics))
        receipt["evidence_dir"] = "results"
        reference_records.append(receipt)

    frame = runner.existing.dataframe("test")
    learner, load = runner.load_control()
    save("LOAD.json", load)
    learner.early_stopping.check_point = {}
    torch.cuda.empty_cache()
    composition = apply_fusion(learner.model)
    learner.early_stopping.check_point = learner.model.state_dict()
    learner.model.eval()
    composition["parameters_after"] = sum(p.numel() for p in learner.model.parameters())
    assert composition["parameters_after"] == read_json(ROOT / "results/FUSION.json")["parameters_after"]
    save("COMPOSITION.json", composition)
    print("QUALITY_COMPOSITION_READY", composition["parameters_after"], flush=True)
    with quality_track(labels, baseline_metrics):
        fused = runner.measure(learner, frame, "fused", 3, expected, threshold)
    runner.release(learner)
    del learner
    gc.collect()
    torch.cuda.empty_cache()
    control, control_load = runner.load_control()
    with quality_track(labels, baseline_metrics):
        after = runner.measure(control, frame, "reference_after", 1, expected, threshold)
    runner.release(control)
    del control
    gc.collect()
    torch.cuda.empty_cache()
    for row in fused + after:
        row["evidence_dir"] = "quality_results"
    runner.existing.validate_manifest()
    for name, before in preserved.items():
        assert digest(ROOT / name) == before
    save("EXECUTION.json", {
        "status": "QUALITY_TRACK_EXECUTED",
        "records": reference_records + fused + after,
        "control_reload": control_load,
        "new_training_runs": 0,
        "original_numerical_failure_preserved": True,
        "checkpoint_sha256": digest(runner.BASE / "results/checkpoint.pt"),
    })
    print("QUALITY_TRACK_EXECUTED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if OUT.exists() and not (OUT / "FAILURE.json").exists():
            save("FAILURE.json", {
                "status": "FAIL",
                "exception": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            })
        raise
