"""Run one original training and paired CATCH inference without vendor edits."""

import argparse
from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.version import cuda as cuda_version

from optimized import AggregationCriterion, OriginalCriterion, VENDOR

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE_SHA = "3647c69be5eb56649b072596cf89098e689e20c3"
CATCH_MODULE = importlib.import_module("ts_benchmark.baselines.catch.CATCH")
ARMS = ("original", "device", "fold")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read_json(path: Path):
    with path.open() as stream:
        return json.load(stream)


def config():
    return read_json(ROOT / "config.json")


def source_state():
    sha = subprocess.check_output(
        ["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(VENDOR), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if sha != SOURCE_SHA or dirty:
        raise RuntimeError(f"Frozen source changed: {sha}, {dirty}")
    active = sorted((VENDOR / "ts_benchmark/baselines/catch").rglob("*.py"))
    active += [
        VENDOR / "ts_benchmark/baselines/utils.py",
        VENDOR / "ts_benchmark/utils/data_processing.py",
    ]
    return {str(path.relative_to(VENDOR)): digest(path) for path in active}


def input_state():
    return {
        name: digest(ROOT / "data" / name)
        for name in ("train.csv", "test.csv", "test_label.csv")
    }


def dataframe(name: str):
    values = np.loadtxt(ROOT / "data" / f"{name}.csv", delimiter=",")
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid source observations: {name}")
    # The source needs a regular index; this is not a physical sampling-rate claim.
    index = pd.date_range("2000-01-01", periods=len(values), freq="s")
    return pd.DataFrame(values, index=index)


def seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def setup_runtime() -> None:
    torch.set_num_threads(config()["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("This approved comparison requires an available GPU.")
    torch.backends.cudnn.benchmark = False


def validate_manifest():
    manifest = read_json(RESULTS / "MANIFEST.json")
    if manifest["source_files"] != source_state():
        raise RuntimeError("Source fingerprint mismatch.")
    if manifest["data_files"] != input_state():
        raise RuntimeError("Data fingerprint mismatch.")
    if manifest["config_sha256"] != digest(ROOT / "config.json"):
        raise RuntimeError("Frozen configuration changed.")
    return manifest


def prepare() -> None:
    setup_runtime()
    train, test = dataframe("train"), dataframe("test")
    if train.shape[1] != test.shape[1]:
        raise ValueError("Train/test channel mismatch.")
    packages = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "pandas", "scikit-learn", "einops")
    }
    save_json(
        RESULTS / "MANIFEST.json",
        {
            "source_commit": SOURCE_SHA,
            "source_files": source_state(),
            "data_files": input_state(),
            "config_sha256": digest(ROOT / "config.json"),
            "train_shape": list(train.shape),
            "test_shape": list(test.shape),
            "packages": packages,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0),
            "cuda": cuda_version,
            "series": config()["series"],
            "model_preset": "official detect_score/SMD_script/CATCH.sh overrides",
            "index": "synthetic regular index for source API, not physical timestamps",
        },
    )
    print("PREPARE_PASS", train.shape, test.shape, flush=True)


def train_model() -> None:
    setup_runtime()
    manifest = validate_manifest()
    checkpoint_path = RESULTS / "checkpoint.pt"
    if checkpoint_path.exists():
        raise FileExistsError("Preserve the checkpoint; inspect TRAIN.json before resuming.")
    seed(config()["seed"])
    learner = CATCH_MODULE.CATCH(**config()["model_overrides"])
    started = time.perf_counter()
    learner.detect_fit(dataframe("train"), dataframe("test"))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    best = learner.early_stopping.check_point
    if not all(torch.isfinite(value).all().item() for value in best.values()):
        raise RuntimeError("Nonfinite trained checkpoint.")
    payload = {
        "state_dict": {key: value.detach().cpu() for key, value in best.items()},
        "scaler": vars(learner.scaler),
        "model_config": vars(learner.config),
        "source_files": manifest["source_files"],
        "data_files": manifest["data_files"],
        "config_sha256": manifest["config_sha256"],
    }
    torch.save(payload, checkpoint_path)
    validate_manifest()
    save_json(
        RESULTS / "TRAIN.json",
        {
            "status": "PASS",
            "wall_seconds": elapsed,
            "best_validation_mse": float(learner.early_stopping.val_loss_min),
            "checkpoint_sha256": digest(checkpoint_path),
            "model_config": vars(learner.config),
            "seed": config()["seed"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
    )
    print("TRAIN_PASS", elapsed, flush=True)


def trained_model():
    manifest = validate_manifest()
    receipt = read_json(RESULTS / "TRAIN.json")
    checkpoint_path = RESULTS / "checkpoint.pt"
    if receipt["status"] != "PASS" or digest(checkpoint_path) != receipt["checkpoint_sha256"]:
        raise RuntimeError("Invalid trained checkpoint receipt.")
    payload = torch.load(checkpoint_path, map_location="cuda", weights_only=False)
    for key in ("source_files", "data_files", "config_sha256"):
        if payload[key] != manifest[key]:
            raise RuntimeError(f"Checkpoint provenance mismatch: {key}")
    learner = CATCH_MODULE.CATCH(**payload["model_config"])
    vars(learner.scaler).update(payload["scaler"])
    learner.model = CATCH_MODULE.CATCHModel(learner.config).to(learner.device)
    learner.early_stopping = SimpleNamespace(check_point=payload["state_dict"])
    return learner


@contextmanager
def aggregation(arm: str):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    saved = CATCH_MODULE.frequency_criterion
    if saved is not OriginalCriterion:
        raise RuntimeError("Nested or unexpected source patch.")
    if arm != "original":
        setattr(CATCH_MODULE, "frequency_criterion", lambda cfg: AggregationCriterion(cfg, arm))
    try:
        yield
    finally:
        setattr(CATCH_MODULE, "frequency_criterion", saved)


def score(learner, frame, arm: str):
    seed(config()["seed"])
    captured = io.StringIO()
    with aggregation(arm), redirect_stdout(captured):
        first, second = learner.detect_score(frame)
    if not np.array_equal(first, second, equal_nan=True):
        raise RuntimeError("Original API's duplicate score returns differ.")
    return np.asarray(first), captured.getvalue()


def benchmark() -> None:
    setup_runtime()
    learner = trained_model()
    train, test = dataframe("train"), dataframe("test")
    validation = train.iloc[int(len(train) * 0.8) :]
    baseline_calibration, calibration_log = score(learner, validation, "original")
    if not np.isfinite(baseline_calibration).all():
        raise RuntimeError("Nonfinite original calibration scores.")
    threshold = float(np.percentile(baseline_calibration, config()["threshold_percentile"]))
    save_json(
        RESULTS / "CALIBRATION.json",
        {
            "threshold": threshold,
            "percentile": config()["threshold_percentile"],
            "source": "original validation-tail detect_score; no test-label access",
            "validation_rows": len(validation),
            "scored_rows": len(baseline_calibration),
            "not_original_detect_label_policy": True,
        },
    )
    np.save(RESULTS / "calibration.npy", baseline_calibration)
    (RESULTS / "calibration.log").write_text(calibration_log)
    receipts = []
    expected = len(test) // learner.config.seq_len * learner.config.seq_len
    for repetition in range(config()["measured_passes"]):
        order = ARMS[repetition % len(ARMS) :] + ARMS[: repetition % len(ARMS)]
        for arm in order:
            output_path = RESULTS / f"{arm}-{repetition}.npz"
            if output_path.exists():
                raise FileExistsError(f"Preserve existing inference evidence: {output_path}")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            # Warm all real batch shapes for this arm after removing prior arm's cache.
            warm, _ = score(learner, test, arm)
            del warm
            torch.cuda.synchronize()
            before_allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            values, text_log = score(learner, test, arm)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if values.shape != (expected,) or not np.isfinite(values).all():
                raise RuntimeError(f"Invalid real-data scores for {arm}: {values.shape}")
            np.savez_compressed(output_path, scores=values)
            (RESULTS / f"{arm}-{repetition}.log").write_text(text_log)
            receipt = {
                "arm": arm,
                "repetition": repetition,
                "wall_seconds": elapsed,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "incremental_peak_bytes": torch.cuda.max_memory_allocated() - before_allocated,
                "scored_rows": len(values),
                "unscored_native_tail_rows": len(test) - len(values),
                "native_windows": len(values) // learner.config.seq_len,
                "score_file": output_path.name,
                "score_file_sha256": digest(output_path),
            }
            save_json(RESULTS / f"{arm}-{repetition}.json", receipt)
            receipts.append(receipt)
            print(
                "INFERENCE_PASS", arm, repetition,
                f"{elapsed:.6f}s", receipt["peak_allocated_bytes"], flush=True,
            )
    validate_manifest()
    save_json(
        RESULTS / "BENCHMARK.json",
        {
            "status": "EXECUTED",
            "records": receipts,
            "threshold": threshold,
            "checkpoint_sha256": digest(RESULTS / "checkpoint.pt"),
            "source_files_after": source_state(),
            "data_files_after": input_state(),
            "warmup": "one excluded full pass before each measured arm/pass",
            "timing_scope": "public detect_score including preprocessing, checkpoint load, forward, FFT, scoring and CPU score transfer",
            "note": "fixed common validation threshold, not the paper's detect_label policy",
        },
    )
    print("BENCHMARK_EXECUTED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "benchmark"))
    args = parser.parse_args()
    {"prepare": prepare, "train": train_model, "benchmark": benchmark}[args.stage]()
