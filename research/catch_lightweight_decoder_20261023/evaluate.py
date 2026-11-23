"""One-at-a-time warmed detector comparisons, including each arm's V0 output."""

import argparse
from contextlib import nullcontext
import json
import time
from types import SimpleNamespace

from shared import (
    BASE, PRIOR, ROOT, AggregationCriterion, FrozenRuntime, apply_fusion, assess,
    assert_replay, collect, load_learner, np, original, release, released, torch,
)
from common import pd
from trial import capture, cost_sum, set_draw
from architecture import point_mean
from v0_diagnose import events
from decoder import DirectCATCH, DirectDecoder
from runtime import without_aux
from ts_benchmark.baselines.utils import anomaly_detection_data_provider

ARMS = ("original", "no_aux", "affine", "linear", "residual")
QUALITY_KEYS = ("auroc", "auprc", "f1", "affiliation_f1")


def load_arm(arm, frame):
    if arm in ("original", "no_aux", "affine"):
        learner, rng, _ = load_learner("label", frame)
        conversion = {}
        if arm == "affine":
            conversion = apply_fusion(learner.model)
            learner.early_stopping.check_point = learner.model.state_dict()
        return learner, rng, conversion
    payload = torch.load(ROOT / "training" / f"{arm}.pt", map_location="cpu", weights_only=False)
    assert payload["protocol_sha256"] == original.digest(ROOT / "CANDIDATE_PROTOCOL.md")
    learner = original.CATCH_MODULE.CATCH(**payload["config"])
    vars(learner.scaler).update(payload["scaler"])
    config = SimpleNamespace(**payload["config"])
    width = ((config.seq_len - config.patch_size) // config.patch_stride + 1) * config.cf_dim
    core = DirectCATCH(config, DirectDecoder(width, config.seq_len, arm))
    core.load_state_dict(payload["state_dict"])
    learner.model = FrozenRuntime(core.to(learner.device)).eval()
    learner.early_stopping = SimpleNamespace(check_point=learner.model.state_dict())
    train = frame.iloc[:2016].drop(columns="label")
    normalized = pd.DataFrame(learner.scaler.transform(train.values), columns=train.columns, index=train.index)
    learner.train_data_loader = anomaly_detection_data_provider(normalized, config.batch_size, 192, 1, "train")
    return learner, payload["rng_before_detection"], {}


def metrics(labels, scores, threshold):
    prediction = (scores > threshold).astype(int)
    if prediction.any():
        result = assess(labels, prediction, scores, "label")
    else:
        result = {
            **assess(labels, scores, scores, "score"), "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "affiliation_f1": None,
        }
    full = released.official_pad(prediction, len(labels))
    return {
        "metrics": result, "threshold": float(threshold),
        "event_hits": sum(bool(full[a:b].any()) for a, b in events(labels)),
        "confusion": {
            "tp": int(np.sum((labels == 1) & (full == 1))),
            "fp": int(np.sum((labels == 0) & (full == 1))),
            "fn": int(np.sum((labels == 1) & (full == 0))),
            "tn": int(np.sum((labels == 0) & (full == 0))),
        },
    }, prediction


def compare(record, reference, prediction, reference_prediction, scores, reference_scores):
    record["quality_non_degradation"] = all(
        record["metrics"][key] is not None and record["metrics"][key] >= reference["metrics"][key] - 1e-6
        for key in QUALITY_KEYS
    )
    record["metric_delta"] = {
        key: record["metrics"][key] - reference["metrics"][key] if record["metrics"][key] is not None else None
        for key in record["metrics"]
    }
    record["alarm_disagreements"] = int(np.count_nonzero(prediction != reference_prediction))
    record["score_mae"] = float(np.mean(np.abs(scores.astype(np.float64) - reference_scores)))
    record["score_max_error"] = float(np.max(np.abs(scores.astype(np.float64) - reference_scores)))


def score_pass(learner, criterion, dense_loader, native_loader):
    train, train_indices, train_cost = capture(learner, learner.train_data_loader, criterion)
    dense, dense_indices, dense_cost = capture(learner, dense_loader, criterion)
    native, _, native_cost = capture(learner, native_loader, criterion)
    began = time.perf_counter()
    threshold = float(np.percentile(np.concatenate([train.ravel(), dense.ravel()]), 97))
    native_cpu = time.perf_counter() - began
    began = time.perf_counter()
    consensus = point_mean(dense, dense_indices)
    consensus_threshold = float(np.percentile(np.concatenate([point_mean(train, train_indices), consensus]), 97))
    consensus_cpu = time.perf_counter() - began
    return {
        "train": train, "train_indices": train_indices, "dense": dense, "dense_indices": dense_indices,
        "native": native.ravel(), "consensus": consensus[:2496],
        "threshold": threshold, "consensus_threshold": consensus_threshold,
        "native_cost": cost_sum([train_cost, dense_cost, native_cost], native_cpu),
        "v0_cost": cost_sum([train_cost, dense_cost], consensus_cpu),
    }


def run_arm(arm, frame, labels):
    folder = ROOT / "benchmark" / arm
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    learner, rng, conversion = load_arm(arm, frame)
    criterion = AggregationCriterion(learner.config, "device")
    test = frame.iloc[2520:].drop(columns="label")
    normalized = pd.DataFrame(learner.scaler.transform(test.values), columns=test.columns, index=test.index)
    dense_loader = anomaly_detection_data_provider(normalized, learner.config.batch_size, 192, 1, "test")
    native_loader = anomaly_detection_data_provider(normalized, learner.config.batch_size, 192, 1, "thre")
    records = []
    manager = without_aux(learner.model) if arm == "no_aux" else nullcontext()
    with manager:
        set_draw(rng, 0)
        score_pass(learner, criterion, dense_loader, native_loader)
        for draw in range(3):
            set_draw(rng, draw)
            values = score_pass(learner, criterion, dense_loader, native_loader)
            native, native_pred = metrics(labels, values["native"], values["threshold"])
            v0, v0_pred = metrics(labels, values["consensus"], values["consensus_threshold"])
            native["cost"], v0["cost"] = values["native_cost"], values["v0_cost"]
            if arm == "original":
                if draw == 0:
                    with np.load(BASE / "results/label/OUTPUTS.npz") as saved:
                        assert_replay(labels, native_pred, values["native"], saved["native_output"], saved["native_scores"], "label")
                with np.load(PRIOR / "trials/label" / f"draw{draw}.npz") as prior:
                    np.testing.assert_array_equal(values["native"], prior["original_scores"])
                    np.testing.assert_array_equal(values["consensus"], prior["original_consensus_scores"])
                compare(native, native, native_pred, native_pred, values["native"], values["native"])
                compare(v0, v0, v0_pred, v0_pred, values["consensus"], values["consensus"])
            else:
                with (ROOT / "benchmark/original" / f"draw{draw}.json").open() as handle:
                    reference = json.load(handle)
                with np.load(ROOT / "benchmark/original" / f"draw{draw}.npz") as source:
                    compare(native, reference["native"], native_pred, source["native_prediction"], values["native"], source["native"])
                    compare(v0, reference["v0"], v0_pred, source["v0_prediction"], values["consensus"], source["consensus"])
                    if arm == "no_aux":
                        np.testing.assert_array_equal(values["native"], source["native"])
                        np.testing.assert_array_equal(values["consensus"], source["consensus"])
            np.savez_compressed(
                folder / f"draw{draw}.npz", labels=labels, train=values["train"],
                train_indices=values["train_indices"], dense=values["dense"], dense_indices=values["dense_indices"],
                native=values["native"], consensus=values["consensus"],
                native_prediction=native_pred, v0_prediction=v0_pred,
            )
            result = {"arm": arm, "draw": draw, "native": native, "v0": v0}
            original.save_json(folder / f"draw{draw}.json", result)
            records.append(result)
            print("DETECTOR_TRIAL_PASS", arm, draw, json.dumps(result, sort_keys=True), flush=True)
    original.save_json(folder / "ARM.json", {
        "arm": arm, "parameters": sum(p.numel() for p in learner.model.parameters()),
        "conversion": conversion, "records": records,
        "native_quality_pass_all_draws": all(r["native"]["quality_non_degradation"] for r in records),
        "v0_quality_pass_all_draws": all(r["v0"]["quality_non_degradation"] for r in records),
        "warmup": "one excluded full train/test/nonoverlap pass per arm",
        "timing_scope": "indexed scoring loops + aggregation/threshold; excludes loading, fitting and conversion",
        "protocol_sha256": original.digest(ROOT / "CANDIDATE_PROTOCOL.md"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("evaluate.py", "decoder.py", "runtime.py")},
    })
    release(learner)
    del learner
    collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    released.validate()
    frame, _, _ = released.official_data()
    labels = frame.iloc[2520:]["label"].to_numpy().astype(int)
    for arm in args.arms:
        run_arm(arm, frame, labels)
    released.validate()
