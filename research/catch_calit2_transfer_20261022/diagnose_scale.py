"""Descriptive scale/error check; no candidate or threshold is selected here."""

import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from common import BASE, ROOT, released


def main():
    frame, split, _ = released.official_data()
    values = frame.drop(columns="label")
    scaler = StandardScaler().fit(values.iloc[:int(split * 0.8)].values)
    transformed = scaler.transform(values.iloc[split:].values)
    if not isinstance(transformed, np.ndarray):
        raise TypeError("The source scaler must return a numeric array.")
    standardized = transformed.astype(np.float32)
    windows = standardized[:2496].reshape(13, 192, 2)
    variance = windows.var(axis=1).mean(axis=1)
    repeated = np.repeat(variance, 192)
    result = {"status": "DESCRIPTIVE_DIAGNOSIS", "new_inference_runs": 0,
              "window_count": 13, "window_size": 192, "p_values_claimed": False,
              "test_labels_used_for_error_analysis_only": True, "modes": {}}
    for mode in ("score", "label"):
        with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
            scores = archive["native_scores"]
            labels = archive["labels"][:2496]
            output = archive["native_output"]
        normal_means = np.array([
            scores[i * 192:(i + 1) * 192][labels[i * 192:(i + 1) * 192] == 0].mean()
            for i in range(13)
        ])
        row = {
            "correlation_normal_mean_score_with_window_variance": float(np.corrcoef(variance, normal_means)[0, 1]),
            "window_variance": variance.tolist(), "normal_window_mean_score": normal_means.tolist(),
        }
        if mode == "label":
            for name, mask in {
                "false_positive": (labels == 0) & (output == 1),
                "true_negative": (labels == 0) & (output == 0),
                "true_positive": (labels == 1) & (output == 1),
                "false_negative": (labels == 1) & (output == 0),
            }.items():
                row[name] = {"points": int(mask.sum()),
                             "median_window_variance": float(np.median(repeated[mask]))}
        result["modes"][mode] = row
    with (ROOT / "SCALE_DIAGNOSIS.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("SCALE_DIAGNOSIS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
