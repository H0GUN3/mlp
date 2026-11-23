"""Observe the existing model; never mutate its learned computation."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import statistics
import sys
import time

BASE = Path(__file__).resolve().parent.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(BASE))

import numpy as np
import torch

import experiment as existing


def main():
    existing.setup_runtime()
    existing.validate_manifest()
    learner = existing.trained_model()
    frame = existing.dataframe("test")
    with np.load(BASE / "results/device-0.npz", allow_pickle=False) as archive:
        expected = archive["scores"]
    threshold = existing.read_json(BASE / "results/CALIBRATION.json")["threshold"]
    model = learner.model
    parameter_groups = {
        "total": sum(p.numel() for p in model.parameters()),
        "head_real": sum(p.numel() for p in model.head_f1.parameters()),
        "head_imag": sum(p.numel() for p in model.head_f2.parameters()),
        "channel_fusion": sum(p.numel() for p in model.frequency_transformer.parameters()),
        "mask_generator": sum(p.numel() for p in model.mask_generator.parameters()),
    }
    shapes = {
        name: list(parameter.shape)
        for name, parameter in model.named_parameters()
        if name.startswith(("head_f1.", "head_f2.", "frequency_transformer.mlp_head.", "get_r.", "get_i."))
    }

    existing.score(learner, frame, "device")
    reference_wall = []
    for _ in range(2):
        torch.cuda.synchronize()
        start = time.perf_counter()
        values, _ = existing.score(learner, frame, "device")
        torch.cuda.synchronize()
        reference_wall.append(time.perf_counter() - start)
        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-6)
        assert np.array_equal(values > threshold, expected > threshold)

    records = []
    for repetition in range(2):
        pairs = {}
        pending = {}
        handles = []

        def attach(module, name):
            def begin(_module, _args):
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream())
                pending.setdefault(name, []).append(event)

            def finish(_module, _args, _output):
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream())
                pairs.setdefault(name, []).append((pending[name].pop(), event))

            handles.append(module.register_forward_pre_hook(begin))
            handles.append(module.register_forward_hook(finish))

        attach(model, "model")
        attach(model.mask_generator, "mask_generator")
        attach(model.frequency_transformer, "channel_fusion")
        attach(model.head_f1, "head_real")
        attach(model.head_f2, "head_imag")
        for module in model.modules():
            if module.__class__.__name__ == "DynamicalContrastiveLoss":
                attach(module, "aux_loss_nested_in_channel_fusion")

        try:
            existing.seed(existing.config()["seed"])
            with existing.aggregation("device"):
                factory = existing.CATCH_MODULE.frequency_criterion

                def observed_factory(cfg):
                    criterion = factory(cfg)
                    attach(criterion, "frequency_score")
                    attach(criterion.metric, "fft_metric_nested_in_frequency_score")
                    return criterion

                setattr(existing.CATCH_MODULE, "frequency_criterion", observed_factory)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with redirect_stdout(io.StringIO()):
                    values, duplicate = learner.detect_score(frame)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
            assert np.array_equal(values, duplicate, equal_nan=True)
        finally:
            for handle in handles:
                handle.remove()

        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-6)
        assert np.array_equal(values > threshold, expected > threshold)
        assert all(not stack for stack in pending.values())
        durations = {
            name: {
                "calls": len(events),
                "gpu_milliseconds": sum(a.elapsed_time(b) for a, b in events),
            }
            for name, events in pairs.items()
        }
        for name in ("model", "channel_fusion", "head_real", "head_imag", "mask_generator", "frequency_score"):
            assert durations[name]["calls"] == 3, (name, durations[name]["calls"])
        assert durations["aux_loss_nested_in_channel_fusion"]["calls"] == 9
        records.append({
            "repetition": repetition,
            "wall_seconds_with_instrumentation": wall,
            "stages": durations,
            "max_score_difference": float(np.max(np.abs(values - expected))),
            "prediction_mismatches": int(np.count_nonzero((values > threshold) != (expected > threshold))),
        })

    existing.validate_manifest()
    report = {
        "status": "PASS",
        "source_commit": existing.SOURCE_SHA,
        "checkpoint_sha256": existing.digest(BASE / "results/checkpoint.pt"),
        "profiled_arm": "device",
        "series": "SMD/machine-1-1",
        "scored_points": len(expected),
        "parameter_groups": parameter_groups,
        "parameter_shapes": shapes,
        "uninstrumented_wall_seconds": reference_wall,
        "instrumentation_wall_overhead_ratio": statistics.median(
            x["wall_seconds_with_instrumentation"] for x in records
        ) / statistics.median(reference_wall),
        "records": records,
        "notes": [
            "Two CUDA-event profiles; no new training or model optimization.",
            "Nested auxiliary/FFT-metric times must not be added to their parents.",
            "CUDA event times differ from host-inclusive wall time.",
            "This development-series profile is not a published-dataset accuracy comparison."
        ],
    }
    destination = Path(__file__).resolve().parent / "PROFILE.json"
    with destination.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("PROFILE_PASS", len(expected), "points; prediction mismatches 0")
    print("PARAMETERS", parameter_groups)
    for name in records[0]["stages"]:
        print(name, statistics.median(r["stages"][name]["gpu_milliseconds"] for r in records))
    print("WALL_OVERHEAD_RATIO", report["instrumentation_wall_overhead_ratio"])


if __name__ == "__main__":
    main()
