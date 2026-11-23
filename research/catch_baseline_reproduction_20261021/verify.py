"""Check stored native/padded outputs without importing the training runner."""

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "catch_efficiency_20261020"
VENDOR = BASE / "vendor/CATCH"
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
events = importlib.import_module("affiliation.generics").convert_vector_to_events
event_metrics = importlib.import_module("affiliation.metrics").pr_from_events


def load(path):
    with path.open() as stream:
        return json.load(stream)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = load(ROOT / "results/MANIFEST.json")
    for name, expected in manifest["source_files"].items():
        assert sha(VENDOR / name) == expected
    for name, expected in manifest["data_files"].items():
        assert sha(ROOT / "data" / name) == expected
    for name, expected in manifest["code_files"].items():
        assert sha(ROOT / name) == expected
    results = {}
    for mode in ("score", "label"):
        directory = ROOT / "results" / mode
        receipt = load(directory / "RESULT.json")
        assert receipt["status"] == "EXECUTED"
        assert sha(directory / "OUTPUTS.npz") == receipt["outputs_sha256"]
        assert sha(directory / "checkpoint.pt") == receipt["checkpoint_sha256"]
        with np.load(directory / "OUTPUTS.npz", allow_pickle=False) as archive:
            labels = archive["labels"]
            raw = archive["native_output"]
            raw_scores = archive["native_scores"]
            output = archive["padded_output"]
            scores = archive["padded_scores"]
        assert len(labels) == 2520 and len(raw) == 2496 and len(raw_scores) == len(raw)
        assert np.isfinite(scores).all() and np.isfinite(raw).all()
        np.testing.assert_array_equal(output[:2496], raw)
        np.testing.assert_array_equal(scores[:2496], raw_scores)
        assert (output[2496:] == 0).all() and (scores[2496:] == 0).all()
        if mode == "score":
            np.testing.assert_array_equal(raw, raw_scores)
            value = float(roc_auc_score(labels, output))
        else:
            assert set(output) <= {0, 1}
            pr = event_metrics(events(output), events(labels), (0, len(labels)))
            p, r = float(pr["precision"]), float(pr["recall"])
            value = 2 * p * r / (p + r)
        assert value == receipt["observed"]
        assert receipt["displayed_value_match"] == (round(value, 3) == receipt["reference"])
        results[mode] = {
            "metric": receipt["metric"], "observed": value, "paper": receipt["reference"],
            "gap_percentage_points": 100 * (value - receipt["reference"]),
            "displayed_value_match": round(value, 3) == receipt["reference"],
            "tail_padding": 24, "tail_anomalies": int(labels[2496:].sum()),
        }
    result = {
        "status": "SAVED_OUTPUT_VERIFICATION_PASS",
        "results": results,
        "all_published_displayed_values_match": all(row["displayed_value_match"] for row in results.values()),
        "unit": "CalIt2 full test set, two distinct released recipes",
        "source_and_data_unchanged": True,
        "single_training_per_recipe": True,
        "paper_batch_and_environment_differences_remain": True,
        "not_a_statistical_equivalence_test": True,
    }
    with (ROOT / "results/VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("SAVED_OUTPUT_VERIFY_PASS", result, flush=True)


if __name__ == "__main__":
    main()
