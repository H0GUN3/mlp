"""Unchanged consensus on the existing SMD unit; no retraining or tuning."""

import json
from pathlib import Path
from types import SimpleNamespace
import time

from trial import capture, cost_sum, evaluate, joint_gain
from architecture import point_mean
from common import EFF, FrozenRuntime, collect, np, original, torch
from optimized import AggregationCriterion
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from verify_trials import scatter_mean

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / "transfer"
    folder.mkdir(exist_ok=False)
    original.validate_manifest()
    receipt = original.read_json(EFF / "results/TRAIN.json")
    checkpoint = EFF / "results/checkpoint.pt"
    assert original.digest(checkpoint) == receipt["checkpoint_sha256"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    learner = original.CATCH_MODULE.CATCH(**payload["model_config"])
    vars(learner.scaler).update(payload["scaler"])
    core = original.CATCH_MODULE.CATCHModel(learner.config)
    core.load_state_dict(payload["state_dict"])
    learner.model = FrozenRuntime(core.to(learner.device)).eval()
    learner.early_stopping = SimpleNamespace(check_point=learner.model.state_dict())
    del payload, core
    test = original.dataframe("test")
    test.iloc[:, :] = learner.scaler.transform(test.values)
    labels = np.loadtxt(EFF / "data/test_label.csv", delimiter=",").astype(int)[:28416]
    criterion = AggregationCriterion(learner.config, "device")
    native_loader = anomaly_detection_data_provider(test, learner.config.batch_size, 192, 1, "thre")
    dense_loader = anomaly_detection_data_provider(test, learner.config.batch_size, 192, 1, "test")
    with np.load(EFF / "results/device-0.npz") as old:
        expected = old["scores"]
    results = []
    for seed in (0, 2022, 2023):
        original.seed(seed)
        native, _, native_cost = capture(learner, native_loader, criterion)
        native = native.ravel()
        assert len(native) == len(labels) == len(expected)
        if seed == 0:
            np.testing.assert_array_equal(native, expected)
        original.seed(seed)
        dense, indices, dense_cost = capture(learner, dense_loader, criterion)
        start = time.perf_counter()
        consensus = point_mean(dense, indices)[:len(native)]
        aggregation_seconds = time.perf_counter() - start
        independent = scatter_mean(dense, indices)[:len(native)]
        np.testing.assert_allclose(consensus, independent, rtol=0, atol=1e-12)
        records = {}
        variants = {"original": native, "consensus": consensus, "reuse_only": dense[::192].ravel()}
        for name, scores in variants.items():
            records[name], _ = evaluate(labels, scores, None, "score")
        records["original"]["cost"] = cost_sum([native_cost], 0)
        records["consensus"]["cost"] = cost_sum([dense_cost], aggregation_seconds)
        baseline = records["original"]["metrics"]
        for record in records.values():
            record["metric_delta"] = {k: value - baseline[k] for k, value in record["metrics"].items()}
            record["joint_gain"] = joint_gain(record["metrics"], baseline, "score")
        np.savez_compressed(folder / f"seed{seed}.npz", labels=labels, dense=dense,
                            starts=indices, **variants)
        result = {"seed": seed, "variants": records, "independent_scatter_pass": True}
        original.save_json(folder / f"seed{seed}.json", result)
        results.append(result)
        print("TRANSFER_PASS", seed, json.dumps(records, sort_keys=True), flush=True)
    original.validate_manifest()
    original.save_json(folder / "SUMMARY.json", {
        "series": "SMD/machine-1-1", "results": results, "native_seed0_replay_exact": True,
        "independent_scatter_pass": True, "scored_points": len(labels),
        "native_unscored_tail": len(test) - len(labels), "new_training_runs": 0,
        "checkpoint_sha256": original.digest(checkpoint),
        "protocol_sha256": original.digest(ROOT / "TRANSFER_PROTOCOL.md"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("architecture.py", "trial.py", "transfer.py")},
    })
    learner.model.close()
    del learner
    collect()
    print("TRANSFER_COMPLETE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
