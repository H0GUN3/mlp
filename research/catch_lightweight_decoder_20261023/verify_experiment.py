"""Rebuild scores with independent scatter sums and verify saved student states."""

import json
import sys
from types import SimpleNamespace

from shared import BASE, ROOT, np, original, released, torch
sys.path.insert(0, str(ROOT))
from evaluate import ARMS, QUALITY_KEYS, metrics
from decoder import DirectCATCH, DirectDecoder
from verify_trials import scatter_mean


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def verify_fits():
    folder = ROOT / "training"
    fit = read_json(folder / "FIT.json")
    assert fit["protocol_sha256"] == original.digest(ROOT / "CANDIDATE_PROTOCOL.md")
    assert fit["cache_sha256"] == original.digest(folder / "CACHE.npz")
    for name, digest in fit["code_sha256"].items():
        assert original.digest(ROOT / name) == digest
    with np.load(folder / "CACHE.npz", allow_pickle=False) as cache:
        values = torch.as_tensor(cache["validation_latent"])
        target = cache["validation_target"].astype(np.float64)
    results = {}
    for form in ("linear", "residual"):
        checkpoint = folder / f"{form}.pt"
        assert original.digest(checkpoint) == fit["records"][form]["checkpoint_sha256"]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = SimpleNamespace(**payload["config"])
        width = ((config.seq_len - config.patch_size) // config.patch_stride + 1) * config.cf_dim
        model = DirectCATCH(config, DirectDecoder(width, config.seq_len, form)).eval()
        model.load_state_dict(payload["state_dict"])
        with torch.inference_mode():
            predictions = model.decoder(values).numpy()
        saved_predictions = np.load(folder / f"{form}_validation_prediction.npy")
        np.testing.assert_allclose(predictions, saved_predictions, rtol=1e-5, atol=1e-6)
        mse = float(np.mean((saved_predictions.astype(np.float64) - target) ** 2))
        assert abs(mse - fit["records"][form]["best_validation_mse"]) <= 1e-7
        assert sum(p.numel() for p in model.parameters()) == fit["records"][form]["parameters"]
        results[form] = {"validation_mse_recomputed": mse, "state_reload_pass": True}
    return results


def main():
    fits = verify_fits()
    summaries, checks = {}, 0
    with np.load(BASE / "results/label/OUTPUTS.npz", allow_pickle=False) as original_output:
        expected_labels = original_output["labels"]
    for arm in ARMS:
        folder = ROOT / "benchmark" / arm
        manifest = read_json(folder / "ARM.json")
        assert manifest["protocol_sha256"] == original.digest(ROOT / "CANDIDATE_PROTOCOL.md")
        for name, digest in manifest["code_sha256"].items():
            assert original.digest(ROOT / name) == digest
        verified_rows = []
        for draw in range(3):
            record = read_json(folder / f"draw{draw}.json")
            with np.load(folder / f"draw{draw}.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["labels"], expected_labels)
                np.testing.assert_array_equal(np.sort(raw["train_indices"]), np.arange(1825))
                np.testing.assert_array_equal(raw["dense_indices"], np.arange(2329))
                assert raw["train"].shape == (1825, 192) and raw["dense"].shape == (2329, 192)
                threshold = float(np.percentile(np.concatenate([raw["train"].ravel(), raw["dense"].ravel()]), 97))
                consensus = scatter_mean(raw["dense"], raw["dense_indices"])
                v0_threshold = float(np.percentile(np.concatenate([
                    scatter_mean(raw["train"], raw["train_indices"]), consensus,
                ]), 97))
                np.testing.assert_allclose(raw["consensus"], consensus[:2496], rtol=0, atol=1e-12)
                reference = read_json(ROOT / "benchmark/original" / f"draw{draw}.json")
                for name, score_key, pred_key, cutoff in (
                    ("native", "native", "native_prediction", threshold),
                    ("v0", "consensus", "v0_prediction", v0_threshold),
                ):
                    reproduced, prediction = metrics(raw["labels"], raw[score_key], cutoff)
                    np.testing.assert_array_equal(prediction, raw[pred_key])
                    assert abs(cutoff - record[name]["threshold"]) <= 1e-12
                    assert reproduced["confusion"] == record[name]["confusion"]
                    assert reproduced["event_hits"] == record[name]["event_hits"]
                    for key, value in reproduced["metrics"].items():
                        if value is None:
                            assert record[name]["metrics"][key] is None
                        else:
                            assert abs(record[name]["metrics"][key] - value) <= 1e-12
                    gate = all(
                        reproduced["metrics"][key] is not None
                        and reproduced["metrics"][key] >= reference[name]["metrics"][key] - 1e-6
                        for key in QUALITY_KEYS
                    )
                    assert gate == record[name]["quality_non_degradation"]
                    assert record[name]["cost"]["forward_windows"] == (4167 if name == "native" else 4154)
                    checks += 1
                verified_rows.append(record)
        assert manifest["native_quality_pass_all_draws"] == all(r["native"]["quality_non_degradation"] for r in verified_rows)
        assert manifest["v0_quality_pass_all_draws"] == all(r["v0"]["quality_non_degradation"] for r in verified_rows)
        summaries[arm] = manifest
    released.validate()
    eligible = [arm for arm in ("linear", "residual") if summaries[arm]["native_quality_pass_all_draws"]]
    original.save_json(ROOT / "VERIFY.json", {
        "status": "PASS", "reconstructed_variant_draws": checks,
        "student_reload_checks": fits, "arms": summaries,
        "eligible_for_transfer": eligible,
        "transfer_decision": "required_for_eligible_candidate" if eligible else "not_run_no_student_passed_primary_gate",
        "source_data_manifest_pass": True,
    })
    print("EXPERIMENT_VERIFY_PASS", checks, "transfer_eligible", eligible, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
