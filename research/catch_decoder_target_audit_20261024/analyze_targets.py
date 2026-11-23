"""Matched-test fidelity, ranking diagnostics, and independent result checks."""

import statistics

from target_audit import (
    ROOT, LEGACY, ARMS, AggregationCriterion, collect, immutable_files, load_json,
    np, original, prior, released, save_arrays, save_json, torch,
)
from decoder import DirectDecoder
from scipy.stats import rankdata


def rank_diagnostics(labels, scores, reference):
    if len(labels) != len(scores) or len(scores) != len(reference):
        raise ValueError("Mismatched score vectors.")
    if not np.isfinite(scores).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite scores.")
    positives, negatives = labels == 1, labels == 0
    if not positives.any() or not negatives.any():
        raise ValueError("Both label classes are required.")
    p, n = scores[positives], scores[negatives]
    bp, bn = reference[positives], reference[negatives]
    pair = (p[:, None] > n[None, :]).astype(float) + .5*(p[:, None] == n[None, :])
    base = (bp[:, None] > bn[None, :]).astype(float) + .5*(bp[:, None] == bn[None, :])
    gain = float(np.maximum(pair - base, 0).sum())
    loss = float(np.maximum(base - pair, 0).sum())
    rho = None
    if np.ptp(scores) > 0 and np.ptp(reference) > 0:
        rho = float(np.corrcoef(rankdata(scores), rankdata(reference))[0, 1])
    nq = np.quantile(n, [.25, .5, .75, .95, .99])
    pq = np.quantile(p, [.25, .5, .75])
    iqr = float(nq[2] - nq[0])
    return {
        "spearman_with_original": rho, "pairwise_auroc": float(pair.mean()),
        "pair_order_gain": gain, "pair_order_loss": loss, "pair_count": pair.size,
        "pairwise_auroc_delta": (gain - loss)/pair.size,
        "normal_q25_q50_q75_q95_q99": nq.tolist(), "anomaly_q25_q50_q75": pq.tolist(),
        "median_gap_over_normal_iqr": float((pq[1] - nq[1])/iqr) if iqr else None,
    }


def load_decoder(arm):
    path = ROOT / "raw.pt" if arm == "raw" else LEGACY / "training" / f"{arm}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    form = "residual" if arm == "residual" else "linear"
    model = DirectDecoder(92, 192, form)
    model.load_state_dict({
        key.removeprefix("decoder."): value
        for key, value in payload["state_dict"].items() if key.startswith("decoder.")
    })
    return model.cuda().eval(), payload


def main():
    if (ROOT / "ANALYSIS.json").exists() or (ROOT / "VERIFY.json").exists():
        raise FileExistsError("Preserve completed analysis.")
    prepare = load_json(ROOT / "PREPARE.json")
    assert prepare["protocol_sha256"] == original.digest(ROOT / "PROTOCOL.md")
    assert prepare["checkpoint_sha256"] == original.digest(ROOT / "raw.pt")
    released.validate()
    frame, _, _ = released.official_data()
    labels = frame.iloc[2520:]["label"].to_numpy().astype(int)
    summaries, checks, test_rows = {}, 0, []
    for arm in ARMS:
        manifest = load_json(ROOT / "benchmark" / arm / "ARM.json")
        assert manifest["protocol_sha256"] == original.digest(ROOT / "PROTOCOL.md")
        for draw in range(3):
            path = ROOT / "benchmark" / arm
            saved = load_json(path / f"draw{draw}.json")
            source_path = path / f"calibration{draw}.npz" if arm == "raw" else LEGACY / "benchmark" / arm / f"draw{draw}.npz"
            with np.load(source_path, allow_pickle=False) as source:
                threshold = float(np.percentile(np.concatenate([source["train"].ravel(), source["dense"].ravel()]), 97))
            with np.load(path / f"draw{draw}.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["labels"], labels)
                rebuilt, predicted = prior.metrics(labels, raw["scores"], threshold)
                np.testing.assert_array_equal(predicted, raw["prediction"])
            assert saved["threshold"] == threshold
            assert saved["confusion"] == rebuilt["confusion"]
            assert saved["event_hits"] == rebuilt["event_hits"]
            for key, value in rebuilt["metrics"].items():
                assert value == saved["metrics"][key]
            baseline = load_json(ROOT / "benchmark/original" / f"draw{draw}.json")
            gate = all(
                saved["metrics"][key] is not None
                and saved["metrics"][key] >= baseline["metrics"][key] - 1e-6
                for key in prior.QUALITY_KEYS
            )
            assert gate == saved["quality_non_degradation"]
            assert saved == manifest["records"][draw]
            checks += 1
        records = manifest["records"]
        summaries[arm] = {
            "parameters": manifest["parameters"],
            "time_median_seconds": statistics.median(r["cost"]["seconds"] for r in records),
            "time_range_seconds": [min(r["cost"]["seconds"] for r in records), max(r["cost"]["seconds"] for r in records)],
            "peak_allocated_MiB": max(r["cost"]["peak_allocated_bytes"] for r in records)/2**20,
            "peak_reserved_MiB": max(r["cost"]["peak_reserved_bytes"] for r in records)/2**20,
            "metrics_mean": {
                key: statistics.mean(r["metrics"][key] for r in records)
                if all(r["metrics"][key] is not None for r in records) else None
                for key in records[0]["metrics"]
            },
            "quality_gate_per_draw": [r["quality_non_degradation"] for r in records],
            "tp_per_draw": [r["confusion"]["tp"] for r in records],
            "fp_per_draw": [r["confusion"]["fp"] for r in records],
            "event_hits_per_draw": [r["event_hits"] for r in records],
        }
    _, payload = load_decoder("linear")
    from types import SimpleNamespace
    criterion = AggregationCriterion(SimpleNamespace(**payload["config"]), "device")
    models = {}
    for arm in ("linear", "residual", "raw"):
        models[arm], _ = load_decoder(arm)
    for draw in range(3):
        with np.load(ROOT / "teacher_test" / f"draw{draw}.npz", allow_pickle=False) as saved:
            values = {key: torch.as_tensor(saved[key], device="cuda") for key in saved.files}
        with np.load(ROOT / "benchmark/original" / f"draw{draw}.npz", allow_pickle=False) as saved:
            reference = released.official_pad(saved["scores"], len(labels))
        input_norm = ((values["input"] - values["mean"]) / values["std"]).transpose(1, 2)
        assert input_norm.shape == (13, 2, 192)
        observed_labels = labels[:2496]
        for arm in ("original", "linear", "residual", "raw"):
            with torch.inference_mode():
                normalized = values["teacher_normalized"] if arm == "original" else models[arm](values["latent"])
                output = normalized.transpose(1, 2)*values["std"] + values["mean"]
                reconstructed_scores = (
                    (values["input"] - output).square().mean(-1)
                    + payload["config"]["score_lambda"]*criterion(values["input"], output).mean(-1)
                ).cpu().numpy().ravel()
            with np.load(ROOT / "benchmark" / arm / f"draw{draw}.npz", allow_pickle=False) as saved:
                actual = saved["scores"].copy()
            np.testing.assert_allclose(reconstructed_scores, actual, rtol=1e-5, atol=1e-6)
            difference = (normalized - values["teacher_normalized"]).double()
            mse = difference.square().mean(1).cpu().numpy().ravel()
            scaled_mse = (difference*values["std"].transpose(1, 2)).square().mean(1).cpu().numpy().ravel()
            input_mse = (normalized.double() - input_norm.double()).square().mean(1).cpu().numpy().ravel()
            scores = released.official_pad(actual, len(labels))
            ranked = rank_diagnostics(labels, scores, reference)
            record = load_json(ROOT / "benchmark" / arm / f"draw{draw}.json")
            assert abs(ranked["pairwise_auroc"] - record["metrics"]["auroc"]) < 1e-12
            base_record = load_json(ROOT / "benchmark/original" / f"draw{draw}.json")
            assert abs(ranked["pairwise_auroc_delta"] - record["metrics"]["auroc"] + base_record["metrics"]["auroc"]) < 1e-12
            row = {
                "arm": arm, "draw": draw, "ranking": ranked,
                "teacher_mse_normalized": float(mse.mean()),
                "teacher_mse_scaled": float(scaled_mse.mean()),
                "input_mse_normalized": float(input_mse.mean()),
                "teacher_mse_normal_points": float(mse[observed_labels == 0].mean()),
                "teacher_mse_anomaly_points": float(mse[observed_labels == 1].mean()),
                "score_reconstruction_max_error": float(np.max(np.abs(reconstructed_scores - actual))),
            }
            test_rows.append(row)
            save_arrays(ROOT / "diagnostics" / f"{arm}_{draw}.npz",
                        teacher_mse=mse, scaled_teacher_mse=scaled_mse,
                        input_mse=input_mse, labels=observed_labels, scores=actual)
    target_delta = []
    for draw in range(3):
        teacher = load_json(ROOT / "benchmark/linear" / f"draw{draw}.json")["metrics"]
        direct = load_json(ROOT / "benchmark/raw" / f"draw{draw}.json")["metrics"]
        target_delta.append({
            key: teacher[key] - direct[key] if teacher[key] is not None and direct[key] is not None else None
            for key in prior.QUALITY_KEYS
        })
    immutable = load_json(ROOT / "IMMUTABLE.json")
    current = immutable_files()
    assert current == immutable, "Existing study files or checkpoint changed."
    save_json(ROOT / "ANALYSIS.json", {
        "status": "PASS", "api_summary": summaries, "validation_mse": prepare["validation"],
        "matched_test": test_rows, "teacher_minus_input_target_metrics": target_delta,
        "mse_scope": "same 13 native test windows / 2496 scored points, same original latent per draw",
        "ranking_scope": "official 2520-point denominator with 24 padded zero scores",
        "pair_warning": "Positive-negative pairs are not independent observations; no p-values are claimed.",
    })
    save_json(ROOT / "VERIFY.json", {
        "status": "PASS", "metric_and_threshold_checks": checks,
        "matched_feature_score_checks": len(test_rows), "immutable_files_checked": len(immutable),
        "protocol_sha256": original.digest(ROOT / "PROTOCOL.md"),
        "source_data_manifest_pass": True,
    })
    models.clear()
    collect()
    print("ANALYSIS_PASS", checks, len(test_rows), "VERIFY_PASS", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    (ROOT / "diagnostics").mkdir(exist_ok=True)
    main()
