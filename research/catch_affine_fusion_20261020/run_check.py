"""Actual-weight check; existing source, weights and data stay read-only."""

from contextlib import redirect_stdout
import gc
import io
import json
from pathlib import Path
import sys
import time
import traceback

BASE = Path(__file__).resolve().parent.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(BASE))

import numpy as np
import torch

import experiment as existing
from fusion import FrozenRuntime, apply_fusion

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def save(name, value):
    existing.save_json(OUT / name, value)


def load_control():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    learner = existing.trained_model()
    learner.model.load_state_dict(learner.early_stopping.check_point)
    runtime = FrozenRuntime(learner.model).eval()
    learner.model = runtime
    # Both arms retain one active GPU parameter copy, not a duplicate checkpoint.
    learner.early_stopping.check_point = runtime.state_dict()
    torch.cuda.synchronize()
    return learner, {
        "load_seconds": time.perf_counter() - started,
        "load_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "parameters": sum(p.numel() for p in runtime.parameters()),
    }


def capture_blocks(learner, frame):
    core = learner.model.core
    probes = {"head_f1": {}, "head_f2": {}}
    handles = []

    def capture_latent(_module, args):
        hidden = args[0].detach().cpu()
        for value in probes.values():
            value["latent"] = hidden

    handles.append(core.frequency_transformer.mlp_head.register_forward_pre_hook(capture_latent))
    for name in probes:
        head = getattr(core, name)

        def before(_module, args, label=name):
            probes[label]["expanded"] = args[0].detach().cpu()

        def after(_module, _args, output, label=name):
            probes[label]["linear_output"] = output.detach().cpu()

        handles.append(head.register_forward_pre_hook(before))
        handles.append(head.linear1.register_forward_hook(after))
    try:
        values = learner.scaler.transform(frame.values[: 2 * learner.config.seq_len])
        batch = torch.as_tensor(
            values.reshape(2, learner.config.seq_len, learner.config.c_in),
            dtype=torch.float32,
            device=learner.device,
        )
        existing.seed(existing.config()["seed"])
        with torch.no_grad():
            learner.model(batch)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return probes


def score_gate(scores, expected, threshold):
    if scores.shape != expected.shape or not np.isfinite(scores).all():
        raise AssertionError("Invalid score shape or nonfinite output.")
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)
    mismatches = int(np.count_nonzero((scores > threshold) != (expected > threshold)))
    if mismatches:
        raise AssertionError(f"Fixed-threshold prediction mismatches: {mismatches}")
    return {
        "max_score_difference": float(np.max(np.abs(scores - expected))),
        "mean_score_difference": float(np.mean(np.abs(scores - expected))),
        "prediction_mismatches": mismatches,
    }


def measure(learner, frame, arm, count, expected, threshold):
    receipts = []
    for repetition in range(count):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        warm, _ = existing.score(learner, frame, "device")
        try:
            score_gate(warm, expected, threshold)
        except Exception:
            np.savez_compressed(OUT / f"{arm}-{repetition}-warm-failure.npz", scores=warm)
            raise
        del warm
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        scores, output_log = existing.score(learner, frame, "device")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        score_path = OUT / f"{arm}-{repetition}.npz"
        if score_path.exists():
            raise FileExistsError(score_path)
        np.savez_compressed(score_path, scores=scores)
        (OUT / f"{arm}-{repetition}.log").write_text(output_log)
        receipt = {
            "arm": arm,
            "repetition": repetition,
            "wall_seconds": elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline_allocated,
            "score_file": score_path.name,
            "score_sha256": existing.digest(score_path),
            "parameters": sum(p.numel() for p in learner.model.parameters()),
        }
        save(f"{arm}-{repetition}.json", receipt)
        receipt.update(score_gate(scores, expected, threshold))
        receipts.append(receipt)
        print(
            "PASS", arm, repetition, f"{elapsed:.6f}s",
            receipt["peak_allocated_bytes"], receipt["max_score_difference"], flush=True,
        )
    return receipts


def release(learner):
    learner.model.close()
    learner.early_stopping.check_point = {}


def main():
    if OUT.exists():
        raise FileExistsError("Preserve existing attempt; do not overwrite results.")
    OUT.mkdir()
    existing.setup_runtime()
    manifest = existing.validate_manifest()
    threshold = existing.read_json(BASE / "results/CALIBRATION.json")["threshold"]
    with np.load(BASE / "results/device-0.npz", allow_pickle=False) as archive:
        expected = archive["scores"]
    frame = existing.dataframe("test")
    save("PROVENANCE.json", {
        "source_commit": existing.SOURCE_SHA,
        "source_files": manifest["source_files"],
        "data_files": manifest["data_files"],
        "checkpoint_sha256": existing.digest(BASE / "results/checkpoint.pt"),
        "threshold": threshold,
        "seed": existing.config()["seed"],
        "one_gpu_weight_copy_for_both_arms": True,
        "aggregation": "device",
        "model_retraining": False,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "code_sha256": {
            name: existing.digest(ROOT / name)
            for name in ("fusion.py", "run_check.py", "test_fusion.py", "verify_results.py")
        },
    })
    learner, load_receipt = load_control()
    save("LOAD.json", load_receipt)
    print("CONTROL_LOADED", load_receipt, flush=True)
    reference = measure(learner, frame, "reference", 3, expected, threshold)

    probes = capture_blocks(learner, frame)
    old_first_weights = (
        learner.model.core.head_f1.linear1.weight.numel()
        + learner.model.core.head_f2.linear1.weight.numel()
    )
    learner.early_stopping.check_point = {}
    torch.cuda.empty_cache()
    fusion_receipt = apply_fusion(learner.model, probes)
    del probes
    learner.early_stopping.check_point = learner.model.state_dict()
    learner.model.eval()
    fusion_receipt["parameters_after"] = sum(p.numel() for p in learner.model.parameters())
    fusion_receipt["parameters_before"] = load_receipt["parameters"]
    new_first_weights = (
        learner.model.core.head_f1.weight.numel()
        + learner.model.core.head_f2.weight.numel()
    )
    assert fusion_receipt["parameters_before"] - fusion_receipt["parameters_after"] == old_first_weights - new_first_weights
    save("FUSION.json", fusion_receipt)
    print("BLOCK_MATH_PASS", fusion_receipt, flush=True)
    fused = measure(learner, frame, "fused", 3, expected, threshold)

    release(learner)
    del learner
    gc.collect()
    torch.cuda.empty_cache()
    control, control_load = load_control()
    after = measure(control, frame, "reference_after", 1, expected, threshold)
    release(control)
    del control
    gc.collect()
    torch.cuda.empty_cache()
    existing.validate_manifest()
    save("EXECUTION.json", {
        "status": "EXECUTED",
        "records": reference + fused + after,
        "control_reload": control_load,
        "source_files_after": existing.source_state(),
        "data_files_after": existing.input_state(),
        "checkpoint_sha256_after": existing.digest(BASE / "results/checkpoint.pt"),
        "new_training_runs": 0,
        "diagnostic_probes_excluded_from_composition_timing": True,
    })
    print("EXECUTION_COMPLETE", flush=True)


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
