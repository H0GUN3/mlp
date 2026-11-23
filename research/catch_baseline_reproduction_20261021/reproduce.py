"""Run the released CalIt2 recipes without changing the CATCH implementation."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shlex
import sys
import time
import traceback

BASE = Path(__file__).resolve().parent.parent / "catch_efficiency_20261020"
sys.path.insert(0, str(BASE))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import experiment as original
from ts_benchmark.utils.random_utils import fix_random_seed

ROOT = Path(__file__).resolve().parent
VENDOR = original.VENDOR
OUT = ROOT / "results"
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
from affiliation.generics import convert_vector_to_events
from affiliation.metrics import pr_from_events


def save(path, value):
    original.save_json(path, value)


def recipe(mode):
    path = VENDOR / f"scripts/multivariate_detection/detect_{mode}/CalIt2_script/CATCH.sh"
    args = shlex.split(path.read_text())
    assert args[args.index("--data-name-list") + 1] == "CalIt2.csv"
    return json.loads(args[args.index("--model-hyper-params") + 1])


def official_data():
    path = VENDOR / "ts_benchmark/data/utils.py"
    spec = importlib.util.spec_from_file_location("released_data_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = module.read_data(str(ROOT / "data/CalIt2.csv")).reset_index(drop=True)
    metadata = pd.read_csv(ROOT / "data/DETECT_META.csv")
    matched = metadata.loc[(metadata.astype(str) == "CalIt2.csv").any(axis=1)]
    if len(matched) != 1:
        raise ValueError("The official split row is not unique.")
    row = matched.iloc[0]
    train_len = int(row["train_lens"])
    if frame.shape != (5040, 3) or train_len != 2520:
        raise ValueError(f"Unexpected full evaluation unit: {frame.shape}, {train_len}")
    if "label" not in frame or not set(frame["label"].unique()) <= {0, 1}:
        raise ValueError("Invalid source labels.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite data requires an explicit source-policy decision.")
    if round(float(frame["label"].mean() * 100), 2) != 4.09:
        raise ValueError("Label prevalence does not match the published dataset statistics.")
    return frame, train_len, {key: str(value) for key, value in row.items()}


def official_pad(values, total):
    remaining = total - len(values)
    if remaining < 0:
        raise ValueError("Source output exceeds the test length.")
    return np.pad(np.asarray(values), (0, remaining), mode="constant", constant_values=0)


def affiliation(labels, prediction):
    value = pr_from_events(
        convert_vector_to_events(prediction), convert_vector_to_events(labels), (0, len(labels))
    )
    precision, recall = value["precision"], value["recall"]
    if not isinstance(precision, (int, float, np.floating)) or not isinstance(recall, (int, float, np.floating)):
        raise TypeError("Original affiliation precision/recall must be scalars.")
    precision, recall = float(precision), float(recall)
    score = 2 * precision * recall / (precision + recall)
    if not np.isfinite(score):
        raise ValueError("Original affiliation score is nonfinite.")
    return {"precision": precision, "recall": recall, "f1": score}


def extra_sources():
    names = [
        "ts_benchmark/data/utils.py",
        "ts_benchmark/utils/random_utils.py",
        "ts_benchmark/evaluation/strategy/anomaly_detect.py",
        "ts_benchmark/evaluation/metrics/classification_metrics_label.py",
        "ts_benchmark/evaluation/metrics/classification_metrics_score.py",
        "config/unfixed_detect_label_multi_config.json",
        "config/unfixed_detect_score_multi_config.json",
        "scripts/multivariate_detection/detect_label/CalIt2_script/CATCH.sh",
        "scripts/multivariate_detection/detect_score/CalIt2_script/CATCH.sh",
    ]
    return {name: original.digest(VENDOR / name) for name in names}


def prepare():
    frame, split, meta = official_data()
    source_files = {**original.source_state(), **extra_sources()}
    for mode in ("score", "label"):
        strategy = original.read_json(VENDOR / f"config/unfixed_detect_{mode}_multi_config.json")
        assert strategy["evaluation_config"]["strategy_args"]["seed"] == 2021
    save(OUT / "MANIFEST.json", {
        "series": "CalIt2.csv", "shape": list(frame.shape),
        "train_rows": split, "test_rows": len(frame) - split,
        "anomalies_total": int(frame.label.sum()),
        "anomalies_test": int(frame.label.iloc[split:].sum()),
        "metadata_row": meta,
        "source_commit": original.SOURCE_SHA, "source_files": source_files,
        "data_files": {name: original.digest(ROOT / "data" / name) for name in ("CalIt2.csv", "DETECT_META.csv")},
        "code_files": {name: original.digest(ROOT / name) for name in ("reproduce.py", "verify.py", "test_protocol.py")},
        "protocol_sha256": original.digest(ROOT / "PROTOCOL.md"),
        "recipes": {mode: recipe(mode) for mode in ("score", "label")},
        "seed": 2021, "reseed_between_fit_and_detect": False,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "paper_reference": {"score_auroc": 0.838, "label_affiliation_f1": 0.835},
        "environment_and_paper_batch_difference_disclosed": True,
    })
    print("PREPARE_PASS", frame.shape, split, meta, flush=True)


def validate():
    manifest = original.read_json(OUT / "MANIFEST.json")
    assert manifest["source_files"] == {**original.source_state(), **extra_sources()}
    for name, digest in manifest["data_files"].items():
        assert original.digest(ROOT / "data" / name) == digest
    for name, digest in manifest["code_files"].items():
        assert original.digest(ROOT / name) == digest
    assert original.digest(ROOT / "PROTOCOL.md") == manifest["protocol_sha256"]
    return manifest


def run(mode):
    manifest = validate()
    destination = OUT / mode
    if destination.exists():
        raise FileExistsError("Preserve prior attempts; do not retrain an existing result.")
    destination.mkdir()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("An idle GPU is required for this bounded check.")
    frame, split, _ = official_data()
    train, test = frame.iloc[:split], frame.iloc[split:]
    labels = test.label.to_numpy().astype(np.int64)
    config = manifest["recipes"][mode]
    fix_random_seed()
    learner = original.CATCH_MODULE.CATCH(**config)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    learner.detect_fit(train.drop(columns="label"), train[["label"]])
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started
    training_peak = torch.cuda.max_memory_allocated()
    rng = {
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
        "numpy": np.random.get_state(), "python": random.getstate(),
    }
    if not np.isfinite(float(learner.early_stopping.val_loss_min)):
        raise ValueError("Nonfinite validation loss.")
    if not all(torch.isfinite(value).all().item() for value in learner.early_stopping.check_point.values()):
        raise ValueError("Nonfinite learned checkpoint.")
    checkpoint = destination / "checkpoint.pt"
    payload = {
        "state_dict": {key: value.detach().cpu() for key, value in learner.early_stopping.check_point.items()},
        "scaler": vars(learner.scaler), "model_config": vars(learner.config),
        "rng_before_detection": rng, "source_files": manifest["source_files"],
        "data_files": manifest["data_files"], "recipe": config,
    }
    torch.save(payload, checkpoint)
    del payload
    checkpoint_sha256 = original.digest(checkpoint)
    save(destination / "TRAIN.json", {
        "status": "TRAINED", "checkpoint_sha256": checkpoint_sha256,
        "training_seconds": training_seconds, "training_peak_allocated": training_peak,
        "best_validation_mse": float(learner.early_stopping.val_loss_min),
        "rng_policy": "saved state immediately after training; no reseeding before detection",
    })
    print("CHECKPOINT_PRESERVED", mode, training_seconds, flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if mode == "score":
        raw, auxiliary = learner.detect_score(test.drop(columns="label"))
        prediction = None
    else:
        predictions, auxiliary = learner.detect_label(test.drop(columns="label"))
        if list(predictions) != [3]:
            raise ValueError("The released label ratio must remain exactly 3.")
        raw = predictions[3]
        prediction = official_pad(raw, len(labels))
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - started
    inference_peak = torch.cuda.max_memory_allocated()
    scores = official_pad(auxiliary, len(labels))
    if not np.isfinite(raw).all() or not np.isfinite(scores).all():
        raise ValueError("Original CATCH emitted nonfinite scores.")
    padding = len(labels) - len(raw)
    values = {"labels": labels, "native_output": raw, "native_scores": auxiliary,
              "padded_scores": scores, "padded_output": official_pad(raw, len(labels))}
    np.savez_compressed(destination / "OUTPUTS.npz", **values)
    observed = float(roc_auc_score(labels, scores)) if mode == "score" else affiliation(labels, prediction)["f1"]
    prefix = (
        float(roc_auc_score(labels[:len(raw)], auxiliary))
        if mode == "score" else affiliation(labels[:len(raw)], raw)["f1"]
    )
    expected = manifest["paper_reference"]["score_auroc" if mode == "score" else "label_affiliation_f1"]
    receipt = {
        "status": "EXECUTED", "mode": mode, "metric": "AUROC" if mode == "score" else "Affiliated-F1",
        "observed": observed, "reference": expected, "gap_percentage_points": 100 * (observed - expected),
        "displayed_value_match": round(observed, 3) == expected,
        "prefix_only_metric": prefix, "padding": padding,
        "tail_anomalies": int(labels[len(raw):].sum()),
        "training_seconds": training_seconds, "inference_seconds": inference_seconds,
        "training_peak_allocated": training_peak, "inference_peak_allocated": inference_peak,
        "parameters": sum(parameter.numel() for parameter in learner.model.parameters()),
        "best_validation_mse": float(learner.early_stopping.val_loss_min),
        "checkpoint_sha256": checkpoint_sha256,
        "outputs_sha256": original.digest(destination / "OUTPUTS.npz"),
        "config": vars(learner.config), "gpu": torch.cuda.get_device_name(0),
        "independent_trainings_for_this_recipe": 1,
    }
    validate()
    save(destination / "RESULT.json", receipt)
    print("RECIPE_EXECUTED", mode, observed, "paper", expected,
          "gap_pp", receipt["gap_percentage_points"], "rounded_match", receipt["displayed_value_match"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "score", "label"))
    argument = parser.parse_args().action
    try:
        prepare() if argument == "prepare" else run(argument)
    except Exception as error:
        failure = OUT / f"FAILURE-{argument}.json"
        if not failure.exists():
            save(failure, {"status": "FAIL", "exception": type(error).__name__,
                          "message": str(error), "traceback": traceback.format_exc()})
        raise
