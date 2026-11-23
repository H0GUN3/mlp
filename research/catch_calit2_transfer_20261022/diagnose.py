"""Threshold ceilings are diagnostics using test labels, not method results."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "catch_baseline_reproduction_20261021"
VENDOR = ROOT.parent / "catch_efficiency_20261020/vendor/CATCH"
sys.path.insert(0, str(VENDOR / "ts_benchmark/evaluation/metrics"))
from affiliation.generics import convert_vector_to_events


def oracle_f1(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    denominator = precision + recall
    values = np.divide(2 * precision * recall, denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
    index = int(np.argmax(values))
    return {
        "test_oracle_only": True,
        "f1_ceiling": float(values[index]), "precision_at_ceiling": float(precision[index]),
        "recall_at_ceiling": float(recall[index]),
        "threshold_exported": False, "deployable_result": False,
    }


def main():
    results = {}
    for mode in ("score", "label"):
        with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
            labels, scores, output = archive["labels"], archive["padded_scores"], archive["padded_output"]
        positive, negative = scores[labels == 1], scores[labels == 0]
        row = {
            "mode": mode, "auroc": float(roc_auc_score(labels, scores)),
            "auprc": float(average_precision_score(labels, scores)),
            "test_anomaly_fraction": float(labels.mean()), "oracle": oracle_f1(labels, scores),
            "positive_score_quantiles": np.quantile(positive, [0.1, 0.5, 0.9]).tolist(),
            "negative_score_quantiles": np.quantile(negative, [0.5, 0.9, 0.99]).tolist(),
        }
        if mode == "label":
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels, output, average="binary"
            )
            events = convert_vector_to_events(labels)
            row.update({
                "precision": float(precision), "recall": float(recall), "f1": float(f1),
                "confusion_tn_fp_fn_tp": confusion_matrix(labels, output, labels=[0, 1]).ravel().tolist(),
                "true_events": len(events),
                "events_hit": sum(bool(output[start:end].any()) for start, end in events),
                "predicted_positive_points": int(output.sum()),
                "f1_threshold_headroom_oracle": row["oracle"]["f1_ceiling"] - float(f1),
            })
        results[mode] = row
    with (ROOT / "DIAGNOSIS.json").open("x") as stream:
        json.dump({"status": "DIAGNOSED_NOT_OPTIMIZED", "new_training_runs": 0,
                   "test_labels_used_only_for_analysis": True, "results": results},
                  stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("DIAGNOSIS", json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
