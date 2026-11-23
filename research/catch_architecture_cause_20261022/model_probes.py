"""Frozen-weight causal probes; no fitting or test-driven parameter selection."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "catch_calit2_transfer_20261022"))
from common import (
    BASE, assert_replay, collect, detect, load_learner, np, original,
    release, released, restore_rng, torch,
)
from optimized import AggregationCriterion
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()), "median": float(np.median(values)),
        "p95": float(np.quantile(values, .95)), "max": float(values.max()),
    }


def run(mode):
    result_path = ROOT / f"MODEL_PROBES_{mode}.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    frame, split, _ = released.official_data()
    learner, rng, _ = load_learner(mode, frame)
    model = learner.model
    masks, probabilities, leakages = [], [], []
    handles = []

    def probability_hook(_module, _args, value):
        offdiag = ~torch.eye(value.shape[-1], device=value.device, dtype=torch.bool)
        probabilities.append(value[:, offdiag].detach().cpu().numpy().reshape(-1))

    def attention_hook(_module, _args, kwargs, output):
        mask = kwargs["attn_mask"].detach()
        blocked = (mask == 0).unsqueeze(1)
        attn = output[1].detach()
        leakages.append((attn * blocked).sum(-1).cpu().numpy().reshape(-1))
        masks.append(blocked.any(-1).expand_as(attn.sum(-1)).cpu().numpy().reshape(-1))

    handles.append(model.core.mask_generator.generator.register_forward_hook(probability_hook))
    for layer in model.modules():
        if isinstance(layer, c_Attention):
            handles.append(layer.register_forward_hook(attention_hook, with_kwargs=True))
    with np.load(BASE / "results" / mode / "OUTPUTS.npz", allow_pickle=False) as data:
        expected_output, expected_scores, labels = data["native_output"], data["native_scores"], data["labels"]
    try:
        with torch.inference_mode():
            output, scores, _ = detect(learner, frame.iloc[split:].drop(columns="label"), mode, rng)
        replay = assert_replay(labels, output, scores, expected_output, expected_scores, mode)
    finally:
        for handle in handles:
            handle.remove()
    p = np.concatenate(probabilities)
    leakage = np.concatenate(leakages)
    excluded = np.concatenate(masks)
    q = p * p / (p * p + (1 - p) ** 2)
    attention = {
        "offdiagonal_probability_p": summary(p),
        "effective_probability_q": summary(q),
        "fraction_q_between_0_1_and_0_9": float(np.mean((q > .1) & (q < .9))),
        "blocked_attention_mass_all_rows": summary(leakage),
        "rows_with_blocked_channels": int(excluded.sum()), "total_rows": len(excluded),
        "blocked_attention_mass_conditional": summary(leakage[excluded]) if excluded.any() else None,
    }
    del probabilities, leakages, masks, p, q, leakage, excluded

    # Training-only positions, fixed before viewing results; same batch row and RNG
    # across contexts, with three paired draws to separate context from sampling.
    normalized = learner.scaler.transform(frame.iloc[:2016].drop(columns="label").values)
    values = torch.as_tensor(normalized, dtype=torch.float32, device=learner.device)
    centers = np.linspace(191, 1823, 32, dtype=int)
    offsets = (0, 64, 128, 191)
    context_scores = np.zeros((3, len(offsets), len(centers)), dtype=np.float64)
    zero_counts = [0, 0]
    minimum_patch_loss = []
    criterion = AggregationCriterion(learner.config, "device")

    def patch_hook(_module, _args, loss):
        zero_counts[0] += int(torch.count_nonzero(loss == 0))
        zero_counts[1] += loss.numel()
        minimum_patch_loss.append(float(loss.min()))

    patch_handle = criterion.metric.register_forward_hook(patch_hook)

    def score_batch(batch):
        reconstruction = model(batch)[0]
        score = (batch - reconstruction).square().mean(-1)
        score = score + learner.config.score_lambda * criterion(batch, reconstruction).mean(-1)
        return reconstruction, score

    try:
        with torch.inference_mode():
            for repeat in range(3):
                for index, offset in enumerate(offsets):
                    batch = torch.stack([values[c - offset:c - offset + 192] for c in centers])
                    torch.manual_seed(12000 + repeat)
                    _, energy = score_batch(batch)
                    context_scores[repeat, index] = energy[:, offset].cpu().numpy()
            batch = torch.stack([values[c - 96:c + 96] for c in centers])
            restore_rng(rng)
            base_reconstruction, base_score = score_batch(batch)
            perturbations = {}
            for width in (1, 11, 192):
                perturbation = torch.zeros_like(batch)
                start = (192 - width) // 2
                perturbation[:, start:start + width, 0] = 1
                restore_rng(rng)
                reconstruction, energy = score_batch(batch + perturbation)
                reconstruction_delta = reconstruction - base_reconstruction
                residual_delta = perturbation - reconstruction_delta
                perturbations[str(width)] = {
                    "max_score_difference": float((energy - base_score).abs().max()),
                    "reconstruction_direction_gain": float(
                        (reconstruction_delta * perturbation).sum() / perturbation.square().sum()
                    ),
                    "residual_delta_norm_ratio": float(
                        torch.linalg.vector_norm(residual_delta) / torch.linalg.vector_norm(perturbation)
                    ),
                    "max_residual_shift_error": float(residual_delta.abs().max()),
                }
            # A replay detects unintended stateful behavior in the paired probes.
            restore_rng(rng)
            check_reconstruction, check_score = score_batch(batch)
            torch.testing.assert_close(check_reconstruction, base_reconstruction, rtol=0, atol=0)
            torch.testing.assert_close(check_score, base_score, rtol=0, atol=0)
    finally:
        patch_handle.remove()
    noise = context_scores.std(axis=0).mean(axis=0)
    context = context_scores.mean(axis=0).std(axis=0)
    result = {
        "mode": mode, "native_replay": replay, "attention": attention,
        "training_context_probe": {
            "physical_points": len(centers), "offsets": list(offsets), "paired_rng_draws": 3,
            "same_context_rng_std": summary(noise), "across_context_mean_std": summary(context),
            "median_context_to_rng_std_ratio": float(np.median(context / np.maximum(noise, 1e-12))),
            "fraction_context_std_exceeds_rng_std": float(np.mean(context > noise)),
        },
        "spectral_patch_losses": {
            "exact_zeros": zero_counts[0], "count": zero_counts[1],
            "minimum": min(minimum_patch_loss),
            "scope": "Training-window controlled probes, not all possible model inputs.",
        },
        "unit_channel_zero_shift_widths": perturbations,
        "within_probe_replay_exact": True, "new_training_runs": 0,
        "source_checkpoint_sha256": original.digest(BASE / "results" / mode / "checkpoint.pt"),
        "probe_code_sha256": original.digest(Path(__file__)),
    }
    np.savez_compressed(ROOT / f"MODEL_PROBES_{mode}.npz", context_scores=context_scores, centers=centers)
    original.save_json(result_path, result)
    release(learner)
    del learner, model, values, batch, base_reconstruction, base_score, check_reconstruction, check_score
    collect()
    print("MODEL_PROBES_PASS", mode, json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for setting in ("score", "label"):
        run(setting)
