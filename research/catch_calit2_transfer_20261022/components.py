from contextlib import contextmanager, redirect_stdout
import io
import json

from common import (
    BASE, ROOT, assess, assert_replay, collect, load_learner, np, original,
    release, released, restore_rng, torch,
)
from optimized import AggregationCriterion


class CaptureCriterion(torch.nn.Module):
    def __init__(self, config, records):
        super().__init__()
        self.inner = AggregationCriterion(config, "device")
        self.records = records

    def forward(self, values, reconstructed):
        frequency = self.inner(values, reconstructed)
        temporal = torch.nn.functional.mse_loss(values, reconstructed, reduction="none")
        self.records.append((temporal.mean(-1).detach().cpu().numpy(),
                             frequency.mean(-1).detach().cpu().numpy()))
        return frequency


@contextmanager
def capture_components(records):
    previous = original.CATCH_MODULE.frequency_criterion
    if previous is not original.OriginalCriterion:
        raise RuntimeError("Unexpected pre-existing scoring replacement.")
    setattr(original.CATCH_MODULE, "frequency_criterion", lambda cfg: CaptureCriterion(cfg, records))
    try:
        yield
    finally:
        setattr(original.CATCH_MODULE, "frequency_criterion", previous)


def join(records, index):
    return np.concatenate([row[index] for row in records], axis=0).reshape(-1)


def combine(temporal, frequency, weight, variant):
    if variant == "combined":
        return temporal + weight * frequency
    if variant == "temporal":
        return temporal
    if variant == "frequency":
        return weight * frequency
    raise ValueError(variant)


def joint_gain(candidate, baseline, mode):
    names = ["auroc", "auprc"] + (["f1", "affiliation_f1"] if mode == "label" else [])
    gains = ["f1", "affiliation_f1"] if mode == "label" else names
    return (
        all(candidate[key] >= baseline[key] - 1e-6 for key in names)
        and any(candidate[key] > baseline[key] + 1e-6 for key in gains)
    )


def run_mode(mode):
    folder = ROOT / "component_results" / mode
    if folder.exists():
        raise FileExistsError("Preserve the existing component audit.")
    folder.mkdir(parents=True)
    released.validate()
    frame, split, _ = released.official_data()
    with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
        labels, expected_output, expected_scores = archive["labels"], archive["native_output"], archive["native_scores"]
    learner, rng, _ = load_learner(mode, frame)
    records = []
    restore_rng(rng)
    with capture_components(records), redirect_stdout(io.StringIO()):
        if mode == "score":
            actual_output, actual_scores = learner.detect_score(frame.iloc[split:].drop(columns="label"))
            calibration_batches = 0
        else:
            predictions, actual_scores = learner.detect_label(frame.iloc[split:].drop(columns="label"))
            actual_output = predictions[3]
            calibration_batches = len(learner.train_data_loader) + len(learner.test_data_loader)
    assert_replay(labels, actual_output, actual_scores, expected_output, expected_scores, mode)
    assert len(records) == calibration_batches + len(learner.thre_loader)
    test_records = records[calibration_batches:]
    temporal, frequency = join(test_records, 0), join(test_records, 1)
    calibration_temporal = join(records[:calibration_batches], 0) if calibration_batches else np.array([])
    calibration_frequency = join(records[:calibration_batches], 1) if calibration_batches else np.array([])
    weight = learner.config.score_lambda
    np.savez_compressed(folder / "COMPONENTS.npz", labels=labels,
                        temporal=temporal, frequency=frequency,
                        calibration_temporal=calibration_temporal,
                        calibration_frequency=calibration_frequency)
    baseline = assess(labels, expected_output, expected_scores, mode)
    results = {}
    for variant in ("combined", "temporal", "frequency"):
        scores = combine(temporal, frequency, weight, variant)
        threshold = None
        output = scores
        if mode == "label":
            calibration = combine(calibration_temporal, calibration_frequency, weight, variant)
            threshold = float(np.percentile(calibration, 97))
            output = (scores > threshold).astype(np.int64)
        if variant == "combined":
            assert_replay(labels, output, scores, expected_output, expected_scores, mode)
        np.savez_compressed(folder / f"{variant}.npz", native_output=output, native_scores=scores)
        if mode == "label" and not output.any():
            results[variant] = {
                "metrics": {**assess(labels, scores, scores, "score"), "f1": 0.0, "affiliation_f1": None},
                "threshold_from_scores_only": threshold,
                "joint_gain_observed": False,
                "reason": "No alarms: affiliation precision is undefined, not a successful candidate.",
            }
            continue
        observed = assess(labels, output, scores, mode)
        results[variant] = {
            "metrics": observed, "threshold_from_scores_only": threshold,
            "joint_gain_observed": joint_gain(observed, baseline, mode) if variant != "combined" else False,
            "metric_delta": {key: observed[key] - baseline[key] for key in observed},
        }
    original.save_json(folder / "RESULT.json", {
        "status": "EXPLORATORY_COMPONENT_AUDIT", "mode": mode,
        "score_lambda": weight, "original_replay_pass": True, "results": results,
        "test_labels_used_for_threshold": False, "new_training_runs": 0,
        "new_neural_inference_passes": 1, "protocol_sha256": original.digest(ROOT / "COMPONENT_PROTOCOL.md"),
        "component_sha256": original.digest(folder / "COMPONENTS.npz"),
        "code_sha256": {name: original.digest(ROOT / name) for name in
                       ("components.py", "verify_components.py", "test_components.py")},
    })
    release(learner)
    del learner
    collect()
    print("COMPONENT_AUDIT", mode, json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ("score", "label"):
        run_mode(name)
