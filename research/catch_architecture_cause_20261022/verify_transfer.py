"""Verify persisted SMD transfer scores, metrics, provenance and fixed recipe."""

from pathlib import Path
import json

from trial import evaluate, joint_gain
from common import EFF, np, original
from verify_trials import scatter_mean

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / "transfer"
    with (folder / "SUMMARY.json").open() as handle:
        summary = json.load(handle)
    assert original.digest(ROOT / "TRANSFER_PROTOCOL.md") == summary["protocol_sha256"]
    assert original.digest(EFF / "results/checkpoint.pt") == summary["checkpoint_sha256"]
    for name, digest in summary["code_sha256"].items():
        assert original.digest(ROOT / name) == digest
    labels = np.loadtxt(EFF / "data/test_label.csv", delimiter=",").astype(int)[:28416]
    checks = 0
    for saved in summary["results"]:
        with np.load(folder / f"seed{saved['seed']}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["labels"], labels)
            assert raw["dense"].shape == (28288, 192)
            np.testing.assert_array_equal(raw["starts"], np.arange(28288))
            reconstructed = scatter_mean(raw["dense"], raw["starts"])[:28416]
            np.testing.assert_allclose(raw["consensus"], reconstructed, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(raw["reuse_only"], raw["dense"][::192].ravel())
            if saved["seed"] == 0:
                with np.load(EFF / "results/device-0.npz") as baseline:
                    np.testing.assert_array_equal(raw["original"], baseline["scores"])
            for name in ("original", "consensus", "reuse_only"):
                result, _ = evaluate(labels, raw[name], None, "score")
                recorded = saved["variants"][name]
                for key, value in result["metrics"].items():
                    assert abs(recorded["metrics"][key] - value) <= 1e-12
                assert recorded["joint_gain"] == joint_gain(
                    result["metrics"], saved["variants"]["original"]["metrics"], "score"
                )
                checks += 1
            assert saved["variants"]["original"]["cost"]["forward_windows"] == 148
            assert saved["variants"]["consensus"]["cost"]["forward_windows"] == 28288
    original.validate_manifest()
    original.save_json(ROOT / "TRANSFER_VERIFY.json", {
        "status": "PASS", "reconstructed_variant_draws": checks,
        "native_seed0_replay_exact": True, "source_data_manifest_pass": True,
        "protocol_code_checkpoint_hashes_pass": True,
    })
    print("TRANSFER_VERIFY_PASS", checks, flush=True)


if __name__ == "__main__":
    main()
