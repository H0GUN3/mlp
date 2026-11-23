import argparse
from pathlib import Path
import traceback

from common import (
    BASE, FUSION, ROOT, apply_fusion, assert_replay, collect, comparison, detect,
    load_learner, np, original, release, released, torch,
)

OUT = ROOT / "results"


def save(path, value):
    original.save_json(path, value)


def measure(learner, frame, labels, rng, mode, arm, expected_output, expected_scores, count):
    rows = []
    for repetition in range(count):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        warm_output, warm_scores, _ = detect(learner, frame, mode, rng)
        if not np.isfinite(warm_scores).all() or not np.isfinite(warm_output).all():
            np.savez_compressed(OUT / mode / f"{arm}-{repetition}-warm-failure.npz",
                                native_output=warm_output, native_scores=warm_scores)
            raise ValueError("Nonfinite warm-up outputs were preserved.")
        if arm != "fused":
            assert_replay(labels, warm_output, warm_scores, expected_output, expected_scores, mode)
        del warm_output, warm_scores
        torch.cuda.reset_peak_memory_stats()
        output, scores, elapsed = detect(learner, frame, mode, rng)
        peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        destination = OUT / mode / f"{arm}-{repetition}.npz"
        np.savez_compressed(destination, labels=labels, native_output=output, native_scores=scores)
        result = comparison(labels, output, scores, expected_output, expected_scores, mode)
        if arm != "fused" and (not result["quality_pass"] or not result["numerical_pass"]):
            raise AssertionError(f"Reference changed: {result}")
        row = {
            "mode": mode, "arm": arm, "repetition": repetition, "wall_seconds": elapsed,
            "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
            "parameters": sum(p.numel() for p in learner.model.parameters()),
            "file": destination.name, "sha256": original.digest(destination), **result,
        }
        save(destination.with_suffix(".json"), row)
        rows.append(row)
        print("MEASURED", mode, arm, repetition, elapsed,
              "quality", result["quality_pass"], "numeric", result["numerical_pass"], flush=True)
    return rows


def main(mode):
    destination = OUT / mode
    if destination.exists():
        raise FileExistsError("Preserve prior attempt.")
    destination.mkdir(parents=True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable.")
    manifest = released.validate()
    if str(torch.__version__) != manifest["torch"] or np.__version__ != manifest["numpy"]:
        raise RuntimeError("The saved baseline environment changed.")
    source_result = original.read_json(BASE / "results" / mode / "RESULT.json")
    checkpoint = BASE / "results" / mode / "checkpoint.pt"
    assert original.digest(checkpoint) == source_result["checkpoint_sha256"]
    with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
        labels = archive["labels"]
        expected_output, expected_scores = archive["native_output"], archive["native_scores"]
    frame, split, _ = released.official_data()
    test = frame.iloc[split:].drop(columns="label")
    save(destination / "PROVENANCE.json", {
        "base_manifest": manifest, "checkpoint_sha256": source_result["checkpoint_sha256"],
        "source_outputs_sha256": source_result["outputs_sha256"],
        "fusion_sha256": original.digest(FUSION / "fusion.py"),
        "aggregation_sha256": original.digest(original.ROOT / "optimized.py"),
        "protocol_sha256": original.digest(ROOT / "PROTOCOL.md"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("common.py", "run_cross.py", "verify_cross.py")},
        "one_gpu_weight_copy": True, "optimizer_loaded": False, "new_training_runs": 0,
    })
    learner, rng, loading = load_learner(mode, frame)
    output, scores, _ = detect(learner, test, mode, rng, "original")
    np.savez_compressed(destination / "REPLAY.npz", native_output=output, native_scores=scores)
    replay = assert_replay(labels, output, scores, expected_output, expected_scores, mode)
    save(destination / "REPLAY.json", {"status": "REPLAY_PASS", "loading_seconds": loading, **replay})
    print("REPLAY_PASS", mode, flush=True)
    reference = measure(learner, test, labels, rng, mode, "reference", expected_output, expected_scores, 3)
    learner.early_stopping.check_point = {}
    collect()
    composition = apply_fusion(learner.model)
    learner.model.eval()
    learner.early_stopping.check_point = learner.model.state_dict()
    save(destination / "COMPOSITION.json", composition)
    fused = measure(learner, test, labels, rng, mode, "fused", expected_output, expected_scores, 3)
    release(learner)
    del learner
    collect()
    control, control_rng, reload_seconds = load_learner(mode, frame)
    after = measure(control, test, labels, control_rng, mode, "reference_after", expected_output, expected_scores, 1)
    release(control)
    del control
    collect()
    released.validate()
    save(destination / "EXECUTION.json", {
        "status": "EXECUTED", "records": reference + fused + after,
        "reload_seconds": reload_seconds, "new_training_runs": 0,
    })
    print("CROSS_EXECUTED", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("score", "label"))
    mode = parser.parse_args().mode
    try:
        main(mode)
    except Exception as error:
        failure = OUT / f"FAILURE-{mode}.json"
        if not failure.exists():
            save(failure, {"exception": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()})
        raise
