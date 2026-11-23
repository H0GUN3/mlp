"""Count the inspected source architecture without allocating model weights."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def counts(config):
    c = config
    assert not c["individual"]
    t, p, d, e = c["seq_len"], c["patch_size"], c["cf_dim"], 2 * c["d_model"]
    patches = (t - p) // c["patch_stride"] + 1
    n, compact = patches * e, patches * d
    inner, ff = c["n_heads"] * c["head_dim"], c["d_ff"]
    block = 4 * d + 3 * (d * inner + inner) + inner * d + d + 2 * d * ff + ff + d
    groups = {
        "revin": 2 * c["c_in"] if c["affine"] else 0,
        "unused_norm_rfftlayer_final": 2 * p + (2 * t - 2) * t + t + 2 * t * t + t,
        "mask_generator": 2 * p * c["c_in"],
        "channel_transformer_including_projection": 2 * p * d + d + c["e_layers"] * block + d * e + e,
        "get_r_get_i": 2 * (e * e + e),
        "two_reconstruction_heads": 2 * (3 * (n * n + n) + n * t + t),
        "ircom": 2 * t * t + t,
    }
    total = sum(groups.values())
    fused_total = total - 2 * n * (n - compact)
    remaining_dense = 4 * (n * n + n)
    return {
        "patches": patches, "channels": c["c_in"], "window": t,
        "transformer_width": d, "depth": c["e_layers"], "heads": c["n_heads"],
        "head_dimension": c["head_dim"], "ffn_hidden": ff,
        "expanded_patch_width": e, "flattened_head_width": n,
        "compact_flattened_width": compact,
        "groups": groups, "total": total,
        "reconstruction_head_fraction": groups["two_reconstruction_heads"] / total,
        "after_existing_affine_fusion": fused_total,
        "remaining_second_third_dense_parameters": remaining_dense,
        "remaining_dense_fraction_after_fusion": remaining_dense / fused_total,
        "single_head_square_weight_count": n * n,
        "scope": "Exact parameter accounting, not measured kernel time or trained-weight rank.",
    }


def main():
    target = ROOT / "ARCHITECTURE_COUNTS.json"
    if target.exists():
        raise FileExistsError(target)
    results = {}
    for mode in ("score", "label"):
        with (ROOT.parent / "catch_baseline_reproduction_20261021/results" / mode / "RESULT.json").open() as handle:
            receipt = json.load(handle)
        results[f"CalIt2_{mode}"] = counts(receipt["config"])
        assert results[f"CalIt2_{mode}"]["total"] == receipt["parameters"]
    with (ROOT.parent / "catch_efficiency_20261020/results/TRAIN.json").open() as handle:
        smd = json.load(handle)["model_config"]
    results["SMD_machine_1_1"] = counts(smd)
    assert results["SMD_machine_1_1"]["total"] == 229708784
    assert results["CalIt2_score"]["after_existing_affine_fusion"] == 49105696
    assert results["CalIt2_label"]["after_existing_affine_fusion"] == 562242156
    assert results["SMD_machine_1_1"]["after_existing_affine_fusion"] == 173085680
    with target.open("x") as handle:
        json.dump({"status": "PASS", "results": results, "new_model_runs": 0}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    for name, result in results.items():
        print("PARAMETER_AUDIT", name)
        for key, value in result.items():
            print(key, value)


if __name__ == "__main__":
    main()
