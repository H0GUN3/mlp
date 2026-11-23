"""Confirm saved targets directly against CSV rows, without the source reader."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "results/MANIFEST.json").open() as stream:
        manifest = json.load(stream)
    table = pd.read_csv(ROOT / "data/CalIt2.csv", dtype={"cols": str})
    full_labels = table.loc[table["cols"] == "label", "data"].to_numpy(dtype=np.int64)
    assert len(full_labels) == 5040
    expected = full_labels[manifest["train_rows"]:]
    for mode in ("score", "label"):
        with np.load(ROOT / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["labels"], expected)
        with (ROOT / "results" / mode / "RESULT.json").open() as stream:
            receipt = json.load(stream)
        for key, value in manifest["recipes"][mode].items():
            actual = receipt["config"][key]
            if key == "anomaly_ratio":
                assert actual == [value]
            else:
                assert actual == value, (mode, key)
    result = {"status": "SOURCE_ALIGNMENT_PASS", "test_rows": len(expected),
              "test_anomalies": int(expected.sum()), "recipes_match": True,
              "training_reruns": 0}
    with (ROOT / "results/SOURCE_ALIGNMENT.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("SOURCE_ALIGNMENT_PASS", result)


if __name__ == "__main__":
    main()
