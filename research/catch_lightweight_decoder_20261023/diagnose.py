"""Bounded GPU profiling, activation analysis and training-only causal probes."""

from collections import defaultdict
from contextlib import nullcontext
import json
import time

from shared import (
    BASE, ROOT, AggregationCriterion, assert_replay, collect, detect, load_learner,
    np, original, release, released, restore_rng, torch,
)
from runtime import fixed_statistics, without_aux


def energy(model, criterion, batch, weight):
    output = model(batch)[0]
    return (batch - output).square().mean(-1) + weight * criterion(batch, output).mean(-1)


def profile(model, criterion, batch, weight, instrument):
    pairs, stacks = defaultdict(list), defaultdict(list)
    handles = []
    if instrument:
        modules = {
            "revin": model.core.revin_layer, "mask": model.core.mask_generator,
            "channel_transformer": model.core.frequency_transformer,
            "real_projection": model.core.get_r, "imag_projection": model.core.get_i,
            "real_reconstruction_head": model.core.head_f1,
            "imag_reconstruction_head": model.core.head_f2,
            "ircom": model.core.ircom, "frequency_scoring": criterion,
        }
        for name, module in modules.items():
            def before(_module, _args, key=name):
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                stacks[key].append(start)

            def after(_module, _args, _output, key=name):
                finish = torch.cuda.Event(enable_timing=True)
                finish.record()
                pairs[key].append((stacks[key].pop(), finish))

            handles.extend([module.register_forward_pre_hook(before), module.register_forward_hook(after)])
    rows = []
    try:
        with torch.inference_mode():
            for iteration in range(7):
                pairs.clear()
                torch.manual_seed(14000)
                torch.cuda.synchronize()
                began = time.perf_counter()
                start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                energy(model, criterion, batch, weight)
                finish.record()
                torch.cuda.synchronize()
                wall_ms = 1000 * (time.perf_counter() - began)
                if iteration < 2:
                    continue
                stages = {name: sum(a.elapsed_time(b) for a, b in group) for name, group in pairs.items()}
                rows.append({"gpu_ms": start.elapsed_time(finish), "wall_ms": wall_ms, "stages_ms": stages})
    finally:
        for handle in handles:
            handle.remove()
    return rows


def summarize_profile(rows):
    keys = rows[0]["stages_ms"].keys()
    return {
        "gpu_median_ms": float(np.median([r["gpu_ms"] for r in rows])),
        "wall_median_ms": float(np.median([r["wall_ms"] for r in rows])),
        "stages_median_ms": {key: float(np.median([r["stages_ms"][key] for r in rows])) for key in keys},
        "reconstruction_fraction_median": float(np.median([
            sum(r["stages_ms"].get(key, 0) for key in ("real_reconstruction_head", "imag_reconstruction_head")) / r["gpu_ms"]
            for r in rows
        ])) if keys else None,
        "raw": rows,
    }


def covariance_rank(values):
    x = values.reshape(-1, values.shape[-1]).double()
    x = x - x.mean(0, keepdim=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh((x @ x.T).cpu().numpy()), 0)[::-1]
    total = eigenvalues.sum()
    cumulative = np.cumsum(eigenvalues) / total if total else np.zeros_like(eigenvalues)
    return {
        "samples": len(x), "feature_width": x.shape[1],
        "rank_95_energy": int(np.searchsorted(cumulative, .95) + 1) if total else 0,
        "rank_99_energy": int(np.searchsorted(cumulative, .99) + 1) if total else 0,
        "scope": "Sampled centered activation covariance; not full learned-weight rank.",
    }


def representations(model, batch, include_blocks):
    collected, handles = {}, []

    def latent_hook(_module, args):
        b, _, channels = batch.shape
        h = args[0].detach()
        patches = h.shape[0] // b
        collected["latent"] = h.reshape(b, patches, channels, -1).permute(0, 2, 1, 3).flatten(-2)

    def output_hook(_module, args):
        if args[1] == "denorm":
            collected["target"] = args[0].detach().transpose(1, 2)

    handles.append(model.core.frequency_transformer.mlp_head.register_forward_pre_hook(latent_hook))
    handles.append(model.core.revin_layer.register_forward_pre_hook(output_hook))
    if include_blocks:
        for branch in ("head_f1", "head_f2"):
            for block in (2, 3, 4):
                name = f"{branch}_input_linear{block}"
                def capture(_module, args, key=name):
                    collected[key] = args[0].detach()
                handles.append(getattr(getattr(model.core, branch), f"linear{block}").register_forward_pre_hook(capture))
    try:
        with torch.inference_mode():
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return collected


def linear_feasibility(train, valid):
    x = train["latent"].cpu().numpy().reshape(-1, train["latent"].shape[-1]).astype(np.float64)
    y = train["target"].cpu().numpy().reshape(-1, train["target"].shape[-1]).astype(np.float64)
    vx = valid["latent"].cpu().numpy().reshape(-1, valid["latent"].shape[-1]).astype(np.float64)
    vy = valid["target"].cpu().numpy().reshape(-1, valid["target"].shape[-1]).astype(np.float64)
    xmean, ymean = x.mean(0), y.mean(0)
    centered = x - xmean
    gram = centered.T @ centered
    ridge = max(float(np.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = np.linalg.solve(gram + ridge * np.eye(len(gram)), centered.T @ (y - ymean))
    predicted = (vx - xmean) @ weights + ymean
    mse = float(np.mean((predicted - vy) ** 2))
    mean_only = float(np.mean((ymean - vy) ** 2))
    np.savez_compressed(ROOT / "DIAGNOSTIC_REPRESENTATIONS.npz", train_latent=x, train_target=y,
                        validation_latent=vx, validation_target=vy)
    return {
        "training_rows": len(x), "validation_rows": len(vx), "ridge": ridge,
        "validation_teacher_mse": mse, "validation_mean_only_mse": mean_only,
        "fraction_mean_baseline_mse": mse / mean_only,
        "scope": "Teacher fidelity on chronological validation; no test scoring or anomaly-label use.",
    }


def context_probe(model, criterion, values, weight):
    centers = np.linspace(191, 1823, 32, dtype=int)
    offsets = (0, 64, 128, 191)
    anchor = torch.stack([values[t - 96:t + 96] for t in centers])
    mean = anchor.mean(1, keepdim=True)
    std = torch.sqrt(anchor.var(1, keepdim=True, unbiased=False) + model.core.revin_layer.eps)
    scores = {name: np.empty((3, 4, 32)) for name in ("natural", "fixed_stats", "circular_fixed_stats")}
    with torch.inference_mode():
        for repeat in range(3):
            for column, offset in enumerate(offsets):
                natural = torch.stack([values[t - offset:t - offset + 192] for t in centers])
                for name in scores:
                    batch = torch.roll(anchor, shifts=offset - 96, dims=1) if name == "circular_fixed_stats" else natural
                    torch.testing.assert_close(batch[:, offset], anchor[:, 96], rtol=0, atol=0)
                    manager = nullcontext() if name == "natural" else fixed_statistics(model.core.revin_layer, mean, std)
                    torch.manual_seed(15000 + repeat)
                    with manager:
                        scores[name][repeat, column] = energy(model, criterion, batch, weight)[:, offset].cpu().numpy()
    summary = {}
    for name, measured in scores.items():
        context_std = measured.mean(0).std(0)
        random_std = measured.std(0).mean(0)
        summary[name] = {
            "median_across_context_std": float(np.median(context_std)),
            "mean_across_context_std": float(context_std.mean()),
            "median_rng_std": float(np.median(random_std)),
        }
    np.savez_compressed(
        ROOT / "CONTEXT_CONTROLS.npz", centers=centers, offsets=offsets,
        natural=scores["natural"], fixed_stats=scores["fixed_stats"],
        circular_fixed_stats=scores["circular_fixed_stats"],
    )
    return {
        "summaries": summary,
        "scope": "Training-only interventions. Fixed statistics alter input conditioning; circular shifts change boundary/phase. Not an additive or decoder-only causal decomposition.",
    }


def main():
    destination = ROOT / "DIAGNOSIS.json"
    if destination.exists():
        raise FileExistsError(destination)
    released.validate()
    frame, split, _ = released.official_data()
    learner, rng, _ = load_learner("label", frame)
    model = learner.model
    values = torch.as_tensor(learner.scaler.transform(frame.iloc[:2016].drop(columns="label").values),
                             dtype=torch.float32, device=learner.device)
    validation = torch.as_tensor(learner.scaler.transform(frame.iloc[2016:2520].drop(columns="label").values),
                                 dtype=torch.float32, device=learner.device)
    train_batch = torch.stack([values[i:i + 192] for i in np.linspace(0, len(values) - 192, 128, dtype=int)])
    validation_batch = torch.stack([validation[i:i + 192] for i in np.linspace(0, len(validation) - 192, 128, dtype=int)])
    criterion = AggregationCriterion(learner.config, "device")
    weight = learner.config.score_lambda
    profiles = {}
    for name, manager in (("original", nullcontext()), ("without_aux", without_aux(model))):
        with manager:
            profiles[name] = {
                "uninstrumented": summarize_profile(profile(model, criterion, train_batch, weight, False)),
                "instrumented": summarize_profile(profile(model, criterion, train_batch, weight, True)),
            }
    print("PROFILE_COMPLETE", json.dumps(profiles, sort_keys=True), flush=True)
    torch.manual_seed(16000)
    train_rep = representations(model, train_batch, True)
    ranks = {name: covariance_rank(value) for name, value in train_rep.items() if name != "target"}
    torch.manual_seed(16000)
    validation_rep = representations(model, validation_batch, False)
    linear = linear_feasibility(train_rep, validation_rep)
    del train_rep, validation_rep
    contexts = context_probe(model, criterion, values, weight)
    with np.load(BASE / "results/label/OUTPUTS.npz", allow_pickle=False) as saved:
        labels, expected_output, expected_scores = saved["labels"], saved["native_output"], saved["native_scores"]
    test = frame.iloc[split:].drop(columns="label")
    with torch.inference_mode():
        output, actual, _ = detect(learner, test, "label", rng)
        replay = assert_replay(labels, output, actual, expected_output, expected_scores, "label")
        with without_aux(model):
            candidate_output, candidate, _ = detect(learner, test, "label", rng)
    np.testing.assert_array_equal(actual, candidate)
    np.testing.assert_array_equal(output, candidate_output)
    result = {
        "status": "PASS", "profiles": profiles, "sampled_activation_ranks": ranks,
        "linear_feasibility": linear, "context_interventions": contexts,
        "original_replay": replay, "without_aux_native_output_exact": True,
        "new_training_runs": 0, "checkpoint_sha256": original.digest(BASE / "results/label/checkpoint.pt"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("diagnose.py", "runtime.py", "shared.py")},
    }
    original.save_json(destination, result)
    release(learner)
    del learner, model
    collect()
    print("DIAGNOSIS_PASS", json.dumps({key: value for key, value in result.items() if key != "profiles"}, sort_keys=True), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
