"""Reconstruct trial outputs from raw windows using independent scatter sums."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "catch_calit2_transfer_20261022"))
from common import BASE, assess, np, original, released
from affiliation.generics import convert_vector_to_events


def scatter_mean(matrix, starts):
    positions = starts[:, None] + np.arange(matrix.shape[1])[None, :]
    total = np.zeros(matrix.shape[0] + matrix.shape[1] - 1)
    counts = np.zeros_like(total)
    np.add.at(total, positions.ravel(), matrix.astype(np.float64).ravel())
    np.add.at(counts, positions.ravel(), 1)
    assert np.all(counts > 0)
    return total / counts


def main():
    checks, summaries = 0, {}
    for mode in ("score", "label"):
        folder = ROOT / "trials" / mode
        with (folder / "SUMMARY.json").open() as handle:
            manifest = json.load(handle)
        assert manifest["protocol_sha256"] == original.digest(ROOT / "TRIAL_PROTOCOL.md")
        assert manifest["checkpoint_sha256"] == original.digest(BASE / "results" / mode / "checkpoint.pt")
        for name, digest in manifest["code_sha256"].items():
            assert original.digest(ROOT / name) == digest
        records = []
        for draw in range(3):
            with (folder / f"draw{draw}.json").open() as handle:
                saved = json.load(handle)["variants"]
            with np.load(folder / f"draw{draw}.npz", allow_pickle=False) as raw:
                labels = raw["labels"]
                baseline_pred = raw["original_output"]
                for prefix in ("original", "isolated"):
                    native, dense = raw[f"{prefix}_native"], raw[f"{prefix}_dense"]
                    assert dense.shape == (2329, 192) and native.shape == (2496,)
                    np.testing.assert_array_equal(raw[f"{prefix}_dense_indices"], np.arange(2329))
                    consensus = scatter_mean(dense, raw[f"{prefix}_dense_indices"])
                    native_threshold = mean_threshold = None
                    if mode == "label":
                        train = raw[f"{prefix}_train"]
                        starts = raw[f"{prefix}_train_indices"]
                        np.testing.assert_array_equal(np.sort(starts), np.arange(1825))
                        native_threshold = float(np.percentile(np.concatenate([train.ravel(), dense.ravel()]), 97))
                        mean_threshold = float(np.percentile(np.concatenate([scatter_mean(train, starts), consensus]), 97))
                    expected = {
                        prefix: (native, native_threshold),
                        prefix + "_consensus": (consensus[:2496], mean_threshold),
                        prefix + "_reuse_only": (dense[::192].ravel(), native_threshold),
                    }
                    if mode == "label":
                        expected[prefix + "_consensus_original_threshold"] = (consensus[:2496], native_threshold)
                        expected[prefix + "_threshold_only"] = (native, mean_threshold)
                    for name, (scores, threshold) in expected.items():
                        np.testing.assert_allclose(raw[name + "_scores"], scores, atol=1e-12, rtol=0)
                        pred = (scores > threshold).astype(int) if threshold is not None else scores
                        np.testing.assert_allclose(raw[name + "_output"], pred, atol=1e-12, rtol=0)
                        metrics = assess(labels, pred, scores, mode)
                        for key, value in metrics.items():
                            assert abs(saved[name]["metrics"][key] - value) <= 1e-12
                        if threshold is not None:
                            assert abs(saved[name]["threshold"] - threshold) <= 1e-12
                            before, after = baseline_pred == labels[:2496], pred == labels[:2496]
                            assert saved[name]["point_changes"] == {
                                "repaired": int(np.sum(~before & after)), "damaged": int(np.sum(before & ~after)),
                            }
                            full = released.official_pad(pred, len(labels))
                            events = convert_vector_to_events(labels)
                            saved[name]["true_events_hit"] = sum(bool(full[a:b].any()) for a, b in events)
                            saved[name]["true_events_total"] = len(events)
                        checks += 1
                    assert saved[prefix]["cost"]["forward_windows"] == (4167 if mode == "label" else 13)
                    assert saved[prefix + "_consensus"]["cost"]["forward_windows"] == (4154 if mode == "label" else 2329)
                if draw == 0:
                    with np.load(BASE / "results" / mode / "OUTPUTS.npz") as base:
                        np.testing.assert_array_equal(raw["original_scores"], base["native_scores"])
                        np.testing.assert_array_equal(raw["original_output"], base["native_output"])
                for name, record in saved.items():
                    keys = ["auroc", "auprc"] + (["f1", "affiliation_f1"] if mode == "label" else [])
                    gain_keys = ["f1", "affiliation_f1"] if mode == "label" else keys
                    expected_gain = all(record["metric_delta"][k] >= -1e-6 for k in keys) and any(
                        record["metric_delta"][k] > 1e-6 for k in gain_keys
                    )
                    assert record["joint_gain"] == expected_gain
                records.append({"draw": draw, "variants": saved})
        summaries[mode] = records
    released.validate()
    original.save_json(ROOT / "TRIAL_VERIFY.json", {
        "status": "PASS", "reconstructed_variant_draws": checks,
        "independent_scatter_aggregation": True, "native_replay_exact": True,
        "unchanged_protocol_code_checkpoints": True, "source_data_manifest_pass": True,
        "results": summaries,
    })
    print("TRIAL_VERIFY_PASS", checks, flush=True)


if __name__ == "__main__":
    main()
