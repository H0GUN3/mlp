"""Reconstruct all fixed ablations directly from persisted score components."""

import json

import numpy as np

from verify_cross import BASE, ROOT, metrics, read_json, sha


def main():
    modes = {}
    for mode in ("score", "label"):
        folder = ROOT / "component_results" / mode
        receipt = read_json(folder / "RESULT.json")
        assert sha(ROOT / "COMPONENT_PROTOCOL.md") == receipt["protocol_sha256"]
        for name, value in receipt["code_sha256"].items():
            assert sha(ROOT / name) == value
        assert sha(folder / "COMPONENTS.npz") == receipt["component_sha256"]
        with np.load(folder / "COMPONENTS.npz", allow_pickle=False) as archive:
            labels = archive["labels"]
            temporal, frequency = archive["temporal"], archive["frequency"]
            ct, cf = archive["calibration_temporal"], archive["calibration_frequency"]
        with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(labels, archive["labels"])
            baseline_output, baseline_scores = archive["native_output"], archive["native_scores"]
        weight = read_json(BASE / "results" / mode / "RESULT.json")["config"]["score_lambda"]
        assert receipt["score_lambda"] == weight
        assert len(temporal) == len(frequency) == 2496
        assert len(ct) == len(cf) == (797568 if mode == "label" else 0)
        baseline = metrics(labels, baseline_output, baseline_scores, mode)
        checked = {}
        for name, scores, calibration in (
            ("combined", temporal + weight * frequency, ct + weight * cf),
            ("temporal", temporal, ct),
            ("frequency", weight * frequency, weight * cf),
        ):
            output = (scores > np.percentile(calibration, 97)).astype(int) if mode == "label" else scores
            with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(output, archive["native_output"])
                np.testing.assert_array_equal(scores, archive["native_scores"])
            if name == "combined":
                np.testing.assert_allclose(scores, baseline_scores, rtol=1e-5, atol=1e-6)
                if mode == "label":
                    np.testing.assert_array_equal(output, baseline_output)
            if mode == "label" and not output.any():
                assert receipt["results"][name]["metrics"]["affiliation_f1"] is None
                assert receipt["results"][name]["joint_gain_observed"] is False
                checked[name] = {"joint_gain_observed": False, "no_alarms": True}
                continue
            observed = metrics(labels, output, scores, mode)
            for key, value in observed.items():
                assert value == receipt["results"][name]["metrics"][key]
            keys = list(observed)
            gain_keys = ["f1", "affiliation_f1"] if mode == "label" else keys
            gain = (name != "combined" and
                    all(observed[k] >= baseline[k] - 1e-6 for k in keys) and
                    any(observed[k] > baseline[k] + 1e-6 for k in gain_keys))
            assert bool(gain) == receipt["results"][name]["joint_gain_observed"]
            checked[name] = {"metrics": observed, "joint_gain_observed": bool(gain)}
        modes[mode] = checked
    result = {"status": "COMPONENT_AUDIT_VERIFIED", "modes": modes,
              "independent_confirmation": False, "new_training_runs": 0}
    with (ROOT / "component_results/VERIFY.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("COMPONENT_AUDIT_VERIFIED", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
