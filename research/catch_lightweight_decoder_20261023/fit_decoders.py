"""One fixed linear control and one fixed residual student; validation only."""

import time

from shared import ROOT, collect, np, original, torch
from decoder import DirectDecoder, assemble


def main():
    folder = ROOT / "training"
    if (folder / "FIT.json").exists() or any((folder / f"{name}.pt").exists() for name in ("linear", "residual")):
        raise FileExistsError("Preserve trained decoder artifacts.")
    context = torch.load(folder / "TEACHER_CONTEXT.pt", map_location="cpu", weights_only=False)
    with np.load(folder / "CACHE.npz", allow_pickle=False) as saved:
        x, y, vx, vy = (saved[name].astype(np.float64) for name in
                         ("train_latent", "train_target", "validation_latent", "validation_target"))
    started = time.perf_counter()
    center, ymean = x.mean(0), y.mean(0)
    centered = x - center
    gram = centered.T @ centered
    ridge = max(float(np.trace(gram) / len(gram)), 1e-12) * 1e-4
    weights = np.linalg.solve(gram + ridge * np.eye(len(gram)), centered.T @ (y - ymean))
    bias = ymean - center @ weights
    scale = np.maximum(x.std(0), 1e-3)
    linear_fit_seconds = time.perf_counter() - started
    arrays = [torch.as_tensor(a, dtype=torch.float32, device="cuda") for a in (x, y, vx, vy)]
    tx, ty, vtx, vty = arrays
    records = {}
    for form in ("linear", "residual"):
        torch.manual_seed(2021)
        decoder = DirectDecoder(x.shape[1], y.shape[1], form).cuda()
        with torch.no_grad():
            decoder.linear.weight.copy_(torch.as_tensor(weights.T, device="cuda", dtype=torch.float32))
            decoder.linear.bias.copy_(torch.as_tensor(bias, device="cuda", dtype=torch.float32))
            decoder.center.copy_(torch.as_tensor(center, device="cuda", dtype=torch.float32))
            decoder.scale.copy_(torch.as_tensor(scale, device="cuda", dtype=torch.float32))
        with torch.inference_mode():
            initial = float(torch.nn.functional.mse_loss(decoder(vtx), vty))
        best, best_epoch = initial, 0
        best_state = {key: value.detach().cpu().clone() for key, value in decoder.state_dict().items()}
        history = [{"epoch": 0, "validation_mse": initial}]
        started = time.perf_counter()
        epochs = 0
        if form == "residual":
            optimizer = torch.optim.Adam([p for p in decoder.parameters() if p.requires_grad], lr=1e-3)
            for epoch in range(1, 1001):
                decoder.train()
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(decoder(tx), ty)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite student loss.")
                loss.backward()
                optimizer.step()
                epochs = epoch
                if epoch % 10 == 0:
                    decoder.eval()
                    with torch.inference_mode():
                        validation_mse = float(torch.nn.functional.mse_loss(decoder(vtx), vty))
                    history.append({"epoch": epoch, "validation_mse": validation_mse, "training_mse": float(loss.detach())})
                    if validation_mse < best - 1e-8:
                        best, best_epoch = validation_mse, epoch
                        best_state = {key: value.detach().cpu().clone() for key, value in decoder.state_dict().items()}
                    if epoch % 100 == 0:
                        print("STUDENT_EPOCH", epoch, validation_mse, best, flush=True)
                    if epoch - best_epoch >= 150 or time.perf_counter() - started >= 600:
                        break
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - started
        decoder.load_state_dict(best_state)
        decoder.eval()
        with torch.inference_mode():
            prediction = decoder(vtx).cpu().numpy()
        np.save(folder / f"{form}_validation_prediction.npy", prediction)
        model = assemble(context, decoder.cpu())
        payload = {
            "form": form, "config": context["config"], "scaler": context["scaler"],
            "rng_before_detection": context["rng_before_detection"],
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "teacher_sha256": context["teacher_sha256"], "best_validation_mse": best,
            "protocol_sha256": original.digest(ROOT / "CANDIDATE_PROTOCOL.md"),
        }
        torch.save(payload, folder / f"{form}.pt")
        records[form] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "decoder_parameters": sum(p.numel() for p in decoder.parameters()),
            "best_epoch": best_epoch, "epochs_executed": epochs, "best_validation_mse": best,
            "initial_validation_mse": initial, "training_seconds": training_seconds,
            "history": history, "checkpoint_sha256": original.digest(folder / f"{form}.pt"),
        }
        del model, decoder
        if form == "residual":
            del optimizer
        collect()
        print("STUDENT_FIT_PASS", form, records[form]["parameters"], best, best_epoch, flush=True)
    original.save_json(folder / "FIT.json", {
        "status": "PASS", "records": records, "ridge": ridge,
        "linear_fit_seconds": linear_fit_seconds, "new_linear_fits": 1,
        "new_neural_training_runs": 1, "test_labels_used": False,
        "cache_sha256": original.digest(folder / "CACHE.npz"),
        "protocol_sha256": original.digest(ROOT / "CANDIDATE_PROTOCOL.md"),
        "code_sha256": {name: original.digest(ROOT / name) for name in ("decoder.py", "fit_decoders.py", "cache_teacher.py")},
    })


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
