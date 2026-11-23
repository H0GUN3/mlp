"""Prospective factorial test with source-equivalent indexed data loaders."""

import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "catch_calit2_transfer_20261022"))
from common import (
    BASE, assess, assert_replay, collect, load_learner, np, original, release,
    released, restore_rng, torch,
)
from components import joint_gain
from optimized import AggregationCriterion
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from architecture import exact_isolation, point_mean


class Indexed(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index][0], index


def capture(learner, loader, criterion):
    indexed = torch.utils.data.DataLoader(
        Indexed(loader.dataset), batch_sampler=loader.batch_sampler,
        num_workers=0, generator=loader.generator,
    )
    rows, starts = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    with torch.inference_mode():
        for values, index in indexed:
            values = values.float().to(learner.device)
            reconstructed = learner.model(values)[0]
            score = (values - reconstructed).square().mean(-1)
            score = score + learner.config.score_lambda * criterion(values, reconstructed).mean(-1)
            rows.append(score.cpu().numpy())
            starts.append(index.numpy())
    matrix, indices = np.concatenate(rows), np.concatenate(starts)
    torch.cuda.synchronize()
    cost = {
        "seconds": time.perf_counter() - began, "forward_windows": len(matrix),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    if not np.isfinite(matrix).all():
        raise AssertionError("Nonfinite model scores.")
    return matrix, indices, cost


def set_draw(rng, draw):
    if draw == 0:
        restore_rng(rng)
    else:
        random.seed(2021 + draw)
        np.random.seed(2021 + draw)
        torch.manual_seed(2021 + draw)


def cost_sum(costs, cpu_seconds):
    return {
        "seconds": sum(item["seconds"] for item in costs) + cpu_seconds,
        "aggregation_seconds": cpu_seconds,
        "forward_windows": sum(item["forward_windows"] for item in costs),
        "peak_allocated_bytes": max(item["peak_allocated_bytes"] for item in costs),
    }


def evaluate(labels, scores, threshold, mode):
    pred = (scores > threshold).astype(int) if threshold is not None else scores
    metrics = assess(labels, pred, scores, mode)
    result = {"metrics": metrics, "threshold": threshold}
    if mode == "label":
        full = released.official_pad(pred, len(labels))
        result["confusion"] = {
            "tp": int(np.sum((full == 1) & (labels == 1))),
            "fp": int(np.sum((full == 1) & (labels == 0))),
            "fn": int(np.sum((full == 0) & (labels == 1))),
            "tn": int(np.sum((full == 0) & (labels == 0))),
        }
    return result, pred


def run_mode(mode):
    target = ROOT / "trials" / mode
    target.mkdir(parents=True, exist_ok=False)
    frame, split, _ = released.official_data()
    learner, rng, _ = load_learner(mode, frame)
    test = frame.iloc[split:].drop(columns="label").copy()
    test.iloc[:, :] = learner.scaler.transform(test.values)
    dense_loader = anomaly_detection_data_provider(test, learner.config.batch_size, 192, 1, "test")
    native_loader = anomaly_detection_data_provider(test, learner.config.batch_size, 192, 1, "thre")
    criterion = AggregationCriterion(learner.config, "device")
    with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as old:
        labels, expected_output, expected_scores = old["labels"], old["native_output"], old["native_scores"]
    # One warm-up excluded from timing; state is restored before each trial.
    with torch.inference_mode():
        learner.model(torch.as_tensor(np.stack([native_loader.dataset[0][0]] * 2), device=learner.device))
    results = []
    for draw in range(3):
        records = {}
        outputs = {}
        raw = {"labels": labels}
        # Alternate intervention ordering; paired RNG and frozen weights are unchanged.
        for isolated in ((False, True) if draw % 2 == 0 else (True, False)):
            prefix = "isolated" if isolated else "original"
            set_draw(rng, draw)
            with exact_isolation(learner.model, isolated):
                if mode == "label":
                    train, train_indices, train_cost = capture(learner, learner.train_data_loader, criterion)
                    dense, indices, dense_cost = capture(learner, dense_loader, criterion)
                    native, _, native_cost = capture(learner, native_loader, criterion)
                    start = time.perf_counter()
                    native_threshold = float(np.percentile(np.concatenate([train.ravel(), dense.ravel()]), 97))
                    native_cpu = time.perf_counter() - start
                    start = time.perf_counter()
                    dense_mean = point_mean(dense, indices)
                    mean_threshold = float(np.percentile(np.concatenate([point_mean(train, train_indices), dense_mean]), 97))
                    mean_cpu = time.perf_counter() - start
                    native_costs = [train_cost, dense_cost, native_cost]
                    mean_costs = [train_cost, dense_cost]
                    raw[f"{prefix}_train"] = train
                    raw[f"{prefix}_train_indices"] = train_indices
                else:
                    native, _, native_cost = capture(learner, native_loader, criterion)
                    set_draw(rng, draw)
                    dense, indices, dense_cost = capture(learner, dense_loader, criterion)
                    native_threshold = mean_threshold = None
                    native_cpu = 0.0
                    start = time.perf_counter()
                    dense_mean = point_mean(dense, indices)
                    mean_cpu = time.perf_counter() - start
                    native_costs, mean_costs = [native_cost], [dense_cost]
                scores = native.reshape(-1)
                raw[f"{prefix}_native"] = scores
                raw[f"{prefix}_dense"] = dense
                raw[f"{prefix}_dense_indices"] = indices
                variants = {
                    prefix: (scores, native_threshold),
                    f"{prefix}_consensus": (dense_mean[:len(scores)], mean_threshold),
                    f"{prefix}_reuse_only": (dense[::192].reshape(-1), native_threshold),
                }
                if mode == "label":
                    variants[f"{prefix}_consensus_original_threshold"] = (dense_mean[:len(scores)], native_threshold)
                    variants[f"{prefix}_threshold_only"] = (scores, mean_threshold)
                for name, (values, threshold) in variants.items():
                    records[name], outputs[name] = evaluate(labels, values, threshold, mode)
                    raw[f"{name}_scores"] = values
                    raw[f"{name}_output"] = outputs[name]
                records[prefix]["cost"] = cost_sum(native_costs, native_cpu)
                records[f"{prefix}_consensus"]["cost"] = cost_sum(mean_costs, mean_cpu)
                if not isolated and draw == 0:
                    assert_replay(labels, outputs[prefix], scores, expected_output, expected_scores, mode)
                    if mode == "label":
                        with np.load(ROOT.parent / "catch_calit2_transfer_20261022/component_results/label/COMPONENTS.npz") as saved:
                            calibration = saved["calibration_temporal"] + .05 * saved["calibration_frequency"]
                        np.testing.assert_array_equal(np.concatenate([train.ravel(), dense.ravel()]), calibration)
        baseline = records["original"]["metrics"]
        for name, record in records.items():
            record["metric_delta"] = {key: value - baseline[key] for key, value in record["metrics"].items()}
            record["joint_gain"] = joint_gain(record["metrics"], baseline, mode)
            if mode == "label":
                truth = labels[:len(outputs[name])]
                before, after = outputs["original"] == truth, outputs[name] == truth
                record["point_changes"] = {
                    "repaired": int(np.sum(~before & after)), "damaged": int(np.sum(before & ~after)),
                }
        np.savez_compressed(target / f"draw{draw}.npz", **raw)
        result = {"draw": draw, "rng": "saved_post_training" if draw == 0 else 2021 + draw, "variants": records}
        original.save_json(target / f"draw{draw}.json", result)
        results.append(result)
        print("TRIAL_PASS", mode, draw, json.dumps(records, sort_keys=True), flush=True)
    original.save_json(target / "SUMMARY.json", {
        "mode": mode, "results": results, "original_replay_pass": True,
        "protocol_sha256": original.digest(ROOT / "TRIAL_PROTOCOL.md"),
        "checkpoint_sha256": original.digest(BASE / "results" / mode / "checkpoint.pt"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("architecture.py", "trial.py")},
        "parameters": sum(p.numel() for p in learner.model.parameters()),
        "new_training_runs": 0, "data_units": 1,
    })
    release(learner)
    del learner
    collect()


if __name__ == "__main__":
    torch.set_num_threads(1)
    released.validate()
    for mode_name in ("score", "label"):
        run_mode(mode_name)
