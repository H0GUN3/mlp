from contextlib import redirect_stdout
import gc
import io
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
EFF = ROOT.parent / "catch_efficiency_20261020"
BASE = ROOT.parent / "catch_baseline_reproduction_20261021"
FUSION = ROOT.parent / "catch_affine_fusion_20261020"
for path in (EFF, BASE, FUSION):
    sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import reproduce as released
from fusion import FrozenRuntime, apply_fusion
from ts_benchmark.baselines.utils import anomaly_detection_data_provider, train_val_split

original = released.original


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def load_learner(mode, frame):
    started = time.perf_counter()
    payload = torch.load(BASE / "results" / mode / "checkpoint.pt", map_location="cpu", weights_only=False)
    learner = original.CATCH_MODULE.CATCH(**payload["model_config"])
    vars(learner.scaler).update(payload["scaler"])
    core = original.CATCH_MODULE.CATCHModel(learner.config)
    core.load_state_dict(payload["state_dict"])
    core.to(learner.device)
    learner.model = FrozenRuntime(core).eval()
    learner.early_stopping = SimpleNamespace(check_point=learner.model.state_dict())
    train, _ = train_val_split(frame.iloc[:2520].drop(columns="label"), 0.8, None)
    if not isinstance(train, pd.DataFrame):
        raise TypeError("The source training split must remain a DataFrame.")
    normalized = pd.DataFrame(
        learner.scaler.transform(train.values), columns=train.columns, index=train.index
    )
    learner.train_data_loader = anomaly_detection_data_provider(
        normalized, batch_size=learner.config.batch_size, win_size=learner.config.seq_len,
        step=1, mode="train",
    )
    rng = payload["rng_before_detection"]
    del payload
    torch.cuda.synchronize()
    return learner, rng, time.perf_counter() - started


def detect(learner, frame, mode, rng, aggregation="device"):
    restore_rng(rng)
    capture = io.StringIO()
    with original.aggregation(aggregation), redirect_stdout(capture):
        torch.cuda.synchronize()
        started = time.perf_counter()
        if mode == "score":
            output, scores = learner.detect_score(frame)
        else:
            outputs, scores = learner.detect_label(frame)
            if list(outputs) != [3]:
                raise ValueError("Native label ratio changed.")
            output = outputs[3]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    if len(scores) != 2496 or len(output) != 2496:
        raise ValueError("Invalid native result.")
    return np.asarray(output), np.asarray(scores), elapsed


def assess(labels, output, scores, mode):
    if not np.isfinite(scores).all() or not np.isfinite(output).all():
        raise ValueError("Nonfinite candidate output; do not turn it into a metric.")
    full_scores = released.official_pad(scores, len(labels))
    result = {
        "auroc": float(roc_auc_score(labels, full_scores)),
        "auprc": float(average_precision_score(labels, full_scores)),
    }
    if mode == "label":
        prediction = released.official_pad(output, len(labels))
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, prediction, average="binary"
        )
        result.update({
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "affiliation_f1": released.affiliation(labels, prediction)["f1"],
        })
    return result


def comparison(labels, output, scores, expected_output, expected_scores, mode):
    metrics = assess(labels, output, scores, mode)
    expected_metrics = assess(labels, expected_output, expected_scores, mode)
    mismatches = int(np.count_nonzero(output != expected_output)) if mode == "label" else None
    quality = all(abs(metrics[name] - expected_metrics[name]) <= 1e-6 for name in ("auroc", "auprc"))
    if mode == "label":
        quality = quality and mismatches == 0 and all(
            metrics[name] == expected_metrics[name]
            for name in ("precision", "recall", "f1", "affiliation_f1")
        )
    return {
        "quality_pass": bool(quality),
        "numerical_pass": bool(np.allclose(scores, expected_scores, rtol=1e-5, atol=1e-6)),
        "numerical_violations": int(np.count_nonzero(~np.isclose(scores, expected_scores, rtol=1e-5, atol=1e-6))),
        "max_score_difference": float(np.max(np.abs(scores.astype(np.float64) - expected_scores))),
        "prediction_mismatches": mismatches, "metrics": metrics,
        "metric_delta": {name: metrics[name] - expected_metrics[name] for name in ("auroc", "auprc")},
    }


def assert_replay(labels, output, scores, expected_output, expected_scores, mode):
    result = comparison(labels, output, scores, expected_output, expected_scores, mode)
    if not result["quality_pass"] or not result["numerical_pass"]:
        raise AssertionError(f"Baseline replay failed: {result}")
    return result


def release(learner):
    learner.model.close()
    learner.early_stopping.check_point = {}


def collect():
    gc.collect()
    torch.cuda.empty_cache()
