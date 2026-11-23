"""Fit the input-target control and time CATCH predictions after model setup."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "catch_lightweight_decoder_20261023"
sys.path.insert(0, str(LEGACY))
from shared import AggregationCriterion, collect, original, release, released, torch, np
sys.path.insert(0, str(LEGACY))
import evaluate as prior
from trial import set_draw

ARMS = ("original", "affine", "linear", "residual", "raw")


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


def save_json(path, data):
    if path.exists():
        raise FileExistsError(path)
    original.save_json(path, data)


def save_arrays(path, **arrays):
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **arrays)


def immutable_files():
    files = [
        p for p in LEGACY.rglob("*") if p.is_file()
        and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    files.append(prior.BASE / "results/label/checkpoint.pt")
    return {str(p): original.digest(p) for p in sorted(files)}


def ridge_fit(features, target):
    x, y = features.astype(np.float64), target.astype(np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Mismatched regression examples.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite regression examples.")
    center, ymean = x.mean(0), y.mean(0)
    centered = x - center
    gram = centered.T @ centered
    alpha = max(float(np.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = np.linalg.solve(gram + alpha * np.eye(len(gram)), centered.T @ (y - ymean))
    bias = ymean - center @ weights
    return weights.T.astype(np.float32), bias.astype(np.float32), alpha


def raw_targets(learner, values, seeds, expected):
    if learner.config.affine or learner.config.subtract_last:
        raise ValueError("This control is scoped to the pinned mean/std RevIN recipe.")
    result, captured = [], []
    handle = learner.model.core.decoder.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach())
    )
    offset = 0
    try:
        with torch.inference_mode():
            for seed in seeds:
                torch.manual_seed(seed)
                for start in range(0, len(values) - 192 + 1, 128):
                    stop = min(start + 128, len(values) - 192 + 1)
                    batch = torch.stack([values[i:i + 192] for i in range(start, stop)])
                    captured.clear()
                    learner.model(batch)
                    if len(captured) != 1:
                        raise AssertionError("Ambiguous feature capture.")
                    latent = captured[0].cpu().numpy().reshape(-1, 92)
                    np.testing.assert_array_equal(latent, expected[offset:offset + len(latent)])
                    norm = learner.model.core.revin_layer
                    target = ((batch - norm.mean) / norm.stdev).transpose(1, 2)
                    result.append(target.cpu().numpy().reshape(-1, 192))
                    offset += len(latent)
    finally:
        handle.remove()
    assert offset == len(expected)
    return np.concatenate(result)


def prepare():
    if (ROOT / "PREPARE.json").exists() or (ROOT / "raw.pt").exists():
        raise FileExistsError("Preserve the existing target-control fit.")
    released.validate()
    before = immutable_files()
    save_json(ROOT / "IMMUTABLE.json", before)
    frame, _, _ = released.official_data()
    learner, _, _ = prior.load_arm("linear", frame)
    with np.load(LEGACY / "training/CACHE.npz", allow_pickle=False) as cache:
        h, target, vh, vtarget = [
            cache[k].copy() for k in
            ("train_latent", "train_target", "validation_latent", "validation_target")
        ]
    train = torch.as_tensor(
        learner.scaler.transform(frame.iloc[:2016].drop(columns="label").values),
        dtype=torch.float32, device=learner.device,
    )
    valid = torch.as_tensor(
        learner.scaler.transform(frame.iloc[2016:2520].drop(columns="label").values),
        dtype=torch.float32, device=learner.device,
    )
    raw = raw_targets(learner, train, (17100, 17101, 17102), h)
    vraw = raw_targets(learner, valid, (17110,), vh)
    assert raw.shape == (10950, 192) and vraw.shape == (626, 192)
    np.testing.assert_array_equal(raw[:3650], raw[3650:7300])
    np.testing.assert_array_equal(raw[:3650], raw[7300:])
    payload = torch.load(LEGACY / "training/linear.pt", map_location="cpu", weights_only=False)
    w, b, alpha = ridge_fit(h, target)
    np.testing.assert_array_equal(w, payload["state_dict"]["decoder.linear.weight"].numpy())
    np.testing.assert_array_equal(b, payload["state_dict"]["decoder.linear.bias"].numpy())
    began = time.perf_counter()
    raw_w, raw_b, raw_alpha = ridge_fit(h, raw)
    seconds = time.perf_counter() - began
    assert raw_alpha == alpha == load_json(LEGACY / "training/FIT.json")["ridge"]
    state = {k: v.clone() for k, v in payload["state_dict"].items()}
    state["decoder.linear.weight"] = torch.from_numpy(raw_w)
    state["decoder.linear.bias"] = torch.from_numpy(raw_b)
    for key in state:
        if key not in ("decoder.linear.weight", "decoder.linear.bias"):
            assert torch.equal(state[key], payload["state_dict"][key])
    learner.model.core.load_state_dict(state)
    with torch.inference_mode():
        prediction = learner.model.core.decoder(torch.as_tensor(vh, device=learner.device)).cpu().numpy()
    checkpoint = {
        "state_dict": state, "form": "linear", "target": "normalized_input",
        "config": payload["config"], "scaler": payload["scaler"],
        "rng_before_detection": payload["rng_before_detection"],
        "protocol_sha256": original.digest(ROOT / "PROTOCOL.md"),
        "legacy_linear_sha256": original.digest(LEGACY / "training/linear.pt"),
    }
    torch.save(checkpoint, ROOT / "raw.pt")
    save_arrays(ROOT / "TARGETS.npz", train_input=raw, validation_input=vraw,
                raw_validation_prediction=prediction)
    validation = {}
    for arm in ("linear", "residual", "raw"):
        p = prediction if arm == "raw" else np.load(LEGACY / "training" / f"{arm}_validation_prediction.npy")
        validation[arm] = {
            "teacher_mse": float(np.mean((p.astype(np.float64) - vtarget) ** 2)),
            "input_mse": float(np.mean((p.astype(np.float64) - vraw) ** 2)),
        }
    save_json(ROOT / "PREPARE.json", {
        "status": "PASS", "same_cached_h_exact": True, "teacher_ridge_reconstructed_exact": True,
        "train_examples": len(h), "validation_examples": len(vh), "alpha": alpha,
        "new_input_target_fits": 1, "new_neural_training_runs": 0, "test_rows_used_for_fit": 0,
        "anomaly_labels_used_for_fit": False, "fit_seconds": seconds,
        "validation": validation, "parameters": sum(p.numel() for p in learner.model.parameters()),
        "checkpoint_sha256": original.digest(ROOT / "raw.pt"),
        "protocol_sha256": checkpoint["protocol_sha256"],
    })
    release(learner)
    print("PREPARE_PASS", json.dumps(validation), flush=True)


def parameter_counts(core):
    count = lambda module: sum(p.numel() for p in module.parameters())
    heads = count(core.head_f1) + count(core.head_f2)
    removed = {
        "expansion": count(core.frequency_transformer.mlp_head),
        "get_r": count(core.get_r), "get_i": count(core.get_i),
        "ircom": count(core.ircom), "unused_norm": count(core.norm),
        "unused_rfftlayer": count(core.rfftlayer), "unused_final": count(core.final),
    }
    total = count(core)
    retained = total - heads - sum(removed.values())
    assert (total, heads, retained) == (837423724, 836638080, 36364)
    return {"total": total, "two_heads": heads, "after_heads_only": total - heads,
            "other_removed": removed, "other_removed_total": sum(removed.values()),
            "retained": retained, "new_linear": 17856, "new_total": retained + 17856}


def api_call(learner, test):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with original.aggregation("device"), redirect_stdout(io.StringIO()):
        began = time.perf_counter()
        outputs, scores = learner.detect_label(test)
        if list(outputs) != [3]:
            raise AssertionError("Source threshold policy changed.")
        prediction = outputs[3]
        released.official_pad(prediction, len(test))
        released.official_pad(scores, len(test))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
    return np.asarray(prediction), np.asarray(scores), {
        "seconds": seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def teacher_diagnostic(learner, test, draw, rng):
    core = learner.model.core
    result = {}

    def latent_hook(_module, args):
        hidden = args[0]
        if hidden.shape[0] == 13 * 23:
            result["latent"] = hidden.detach().reshape(13, 23, 2, 4).permute(0, 2, 1, 3).flatten(-2).cpu().numpy()

    def norm_hook(module, args):
        values, mode = args
        if values.shape[0] != 13:
            return
        if mode == "norm":
            result["input"] = values.detach().cpu().numpy()
        elif mode == "denorm":
            result["teacher_normalized"] = values.detach().transpose(1, 2).cpu().numpy()
            result["mean"] = module.mean.detach().cpu().numpy()
            result["std"] = module.stdev.detach().cpu().numpy()

    handles = [
        core.frequency_transformer.mlp_head.register_forward_pre_hook(latent_hook),
        core.revin_layer.register_forward_pre_hook(norm_hook),
    ]
    try:
        set_draw(rng, draw)
        pred, scores, _ = api_call(learner, test)
    finally:
        for handle in handles:
            handle.remove()
    assert set(result) == {"latent", "input", "teacher_normalized", "mean", "std"}
    assert result["latent"].shape == (13, 2, 92)
    with np.load(ROOT / "benchmark/original" / f"draw{draw}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(scores, saved["scores"])
        np.testing.assert_array_equal(pred, saved["prediction"])
    save_arrays(ROOT / "teacher_test" / f"draw{draw}.npz", **result)


def run_arm(arm, frame, labels):
    folder = ROOT / "benchmark" / arm
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    learner, rng, conversion = prior.load_arm("linear" if arm == "raw" else arm, frame)
    if arm == "raw":
        payload = torch.load(ROOT / "raw.pt", map_location="cpu", weights_only=False)
        assert payload["protocol_sha256"] == original.digest(ROOT / "PROTOCOL.md")
        learner.model.core.load_state_dict(payload["state_dict"])
        learner.early_stopping.check_point = learner.model.state_dict()
    if arm == "original":
        save_json(ROOT / "PARAMETERS.json", parameter_counts(learner.model.core))
    test = frame.iloc[2520:].drop(columns="label")
    collect()
    set_draw(rng, 0)
    api_call(learner, test)
    records = []
    for draw in range(3):
        set_draw(rng, draw)
        prediction, scores, cost = api_call(learner, test)
        if arm == "raw":
            criterion = AggregationCriterion(learner.config, "device")
            set_draw(rng, draw)
            indexed = prior.score_pass(learner, criterion, learner.test_data_loader, learner.thre_loader)
            cutoff = indexed["threshold"]
            np.testing.assert_array_equal(scores, indexed["native"])
            save_arrays(folder / f"calibration{draw}.npz",
                        train=indexed["train"], dense=indexed["dense"],
                        train_indices=indexed["train_indices"], dense_indices=indexed["dense_indices"])
        else:
            old = load_json(LEGACY / "benchmark" / arm / f"draw{draw}.json")
            cutoff = old["native"]["threshold"]
            with np.load(LEGACY / "benchmark" / arm / f"draw{draw}.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(prediction, saved["native_prediction"])
                np.testing.assert_array_equal(scores, saved["native"])
        record, reconstructed = prior.metrics(labels, scores, cutoff)
        np.testing.assert_array_equal(prediction, reconstructed)
        reference = load_json(LEGACY / "benchmark/original" / f"draw{draw}.json")["native"]
        record["quality_non_degradation"] = all(
            record["metrics"][key] is not None
            and record["metrics"][key] >= reference["metrics"][key] - 1e-6
            for key in prior.QUALITY_KEYS
        )
        record.update({"arm": arm, "draw": draw, "cost": cost})
        save_arrays(folder / f"draw{draw}.npz", labels=labels, prediction=prediction, scores=scores)
        save_json(folder / f"draw{draw}.json", record)
        records.append(record)
        print("API_BENCH_PASS", arm, draw, json.dumps(record), flush=True)
    save_json(folder / "ARM.json", {
        "arm": arm, "records": records, "parameters": sum(p.numel() for p in learner.model.parameters()),
        "conversion": conversion, "protocol_sha256": original.digest(ROOT / "PROTOCOL.md"),
        "timing_scope": "warm detect_label: test preprocessing, state restore, loaders, calibration and native scoring, threshold, alarms, official padding",
        "excludes": "file/model loading, fitting, one-time conversion, CUDA initialization, quality metric calculation",
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
    })
    if arm == "original":
        (ROOT / "teacher_test").mkdir()
        for draw in range(3):
            teacher_diagnostic(learner, test, draw, rng)
    release(learner)
    del learner
    collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "benchmark"))
    parser.add_argument("arms", nargs="*")
    args = parser.parse_args()
    if any(name not in ARMS for name in args.arms):
        parser.error(f"Allowed arms: {ARMS}")
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare()
    else:
        released.validate()
        dataset, _, _ = released.official_data()
        truth = dataset.iloc[2520:]["label"].to_numpy().astype(int)
        for name in args.arms or ARMS:
            run_arm(name, dataset, truth)
