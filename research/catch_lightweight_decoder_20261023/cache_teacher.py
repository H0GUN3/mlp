"""Collect only disjoint train/validation inputs and frozen teacher targets."""

import copy
import sys
import time

from shared import BASE, ROOT, collect, load_learner, np, original, release, released, torch
sys.path.insert(0, str(ROOT))
from diagnose import representations
from decoder import DirectDecoder, assemble, backbone_state


def cache_block(model, values, seeds):
    latents, targets = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        for start in range(0, len(values) - 192 + 1, 128):
            stop = min(start + 128, len(values) - 192 + 1)
            batch = torch.stack([values[i:i + 192] for i in range(start, stop)])
            recorded = representations(model, batch, False)
            latents.append(recorded["latent"].cpu().numpy().reshape(-1, recorded["latent"].shape[-1]))
            targets.append(recorded["target"].cpu().numpy().reshape(-1, 192))
    return np.concatenate(latents), np.concatenate(targets)


def main():
    folder = ROOT / "training"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Preserve existing teacher cache.")
    folder.mkdir(exist_ok=True)
    frame, _, _ = released.official_data()
    learner, rng, _ = load_learner("label", frame)
    training = torch.as_tensor(learner.scaler.transform(frame.iloc[:2016].drop(columns="label").values),
                               dtype=torch.float32, device=learner.device)
    validation = torch.as_tensor(learner.scaler.transform(frame.iloc[2016:2520].drop(columns="label").values),
                                 dtype=torch.float32, device=learner.device)
    began = time.perf_counter()
    x, y = cache_block(learner.model, training, (17100, 17101, 17102))
    vx, vy = cache_block(learner.model, validation, (17110,))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - began
    assert x.shape == (10950, 92) and y.shape == (10950, 192)
    assert vx.shape == (626, 92) and vy.shape == (626, 192)
    assert all(np.isfinite(a).all() for a in (x, y, vx, vy))
    context = {
        "config": dict(vars(learner.config)), "scaler": copy.deepcopy(vars(learner.scaler)),
        "rng_before_detection": rng, "backbone": backbone_state(learner.model.core),
        "teacher_sha256": original.digest(BASE / "results/label/checkpoint.pt"),
    }
    # Integration proof: new backbone gives exactly the original compact features.
    probe = torch.stack([validation[i:i + 192] for i in range(16)])
    torch.manual_seed(17200)
    expected = representations(learner.model, probe, False)["latent"]
    student = assemble(context, DirectDecoder(92, 192, "linear")).to(learner.device)
    captured = []
    handle = student.decoder.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
    try:
        torch.manual_seed(17200)
        with torch.inference_mode():
            output = student(probe)[0]
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)
        manual = student.decoder(expected).transpose(1, 2) * student.revin_layer.stdev + student.revin_layer.mean
        torch.testing.assert_close(output, manual, rtol=0, atol=0)
    finally:
        handle.remove()
    torch.save(context, folder / "TEACHER_CONTEXT.pt")
    np.savez_compressed(folder / "CACHE.npz", train_latent=x, train_target=y, validation_latent=vx, validation_target=vy)
    original.save_json(folder / "CACHE.json", {
        "status": "PASS", "train_shape": list(x.shape), "validation_shape": list(vx.shape),
        "training_raw_rows": [0, 2016], "validation_raw_rows": [2016, 2520],
        "test_rows_used": 0, "anomaly_labels_used": False, "wall_seconds": elapsed,
        "backbone_latent_exact": True, "denormalization_exact": True,
        "teacher_sha256": context["teacher_sha256"],
        "cache_sha256": original.digest(folder / "CACHE.npz"),
        "protocol_sha256": original.digest(ROOT / "CANDIDATE_PROTOCOL.md"),
    })
    release(learner)
    del learner, student
    collect()
    print("TEACHER_CACHE_PASS", x.shape, vx.shape, elapsed, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
