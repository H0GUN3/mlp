"""Direction A: teacher-free scale/shape-separated detector (rule fixed in PROTOCOL.md before SMD evaluation).

Usage: python a_detector.py <dataset> [--measure] ; writes runs/<dataset>/A_RESULT.json (and A_MEASURE.json with --measure).
"""

import json
import sys
import time

import numpy as np
import torch

from gate import ROOT, load_unit, metrics, recipe, save_json, train_val_split, window_starts

WIDTH = 192
PCA_WINDOWS = 20000
ENERGY = 0.95
LOG_EPS = 1e-6
MAD_SCALE = 1.4826
KILL_CORR = 0.5


def robust(values):
    median = np.median(values)
    mad = MAD_SCALE * np.median(np.abs(values - median))
    return float(median), float(mad)


class ADetector:
    def __init__(self, fit_values, device):
        self.device = device
        channels = fit_values.shape[1]
        diffs = np.diff(fit_values, axis=0)
        self.floor = np.array([max(robust(diffs[:, c])[1], 1e-4) for c in range(channels)])
        starts = window_starts(len(fit_values), WIDTH, PCA_WINDOWS)
        windows = np.stack([fit_values[i:i + WIDTH] for i in starts])
        normalized, log_var = self._normalize(windows)
        flat = normalized.transpose(0, 2, 1).reshape(-1, WIDTH)
        sigma = flat.T @ flat / len(flat)
        eigval, eigvec = np.linalg.eigh(sigma)
        order = np.argsort(eigval)[::-1]
        eigval, eigvec = np.clip(eigval[order], 0, None), eigvec[:, order]
        self.k = int(np.searchsorted(np.cumsum(eigval) / eigval.sum(), ENERGY) + 1)
        self.residual_projector = np.eye(WIDTH) - eigvec[:, :self.k] @ eigvec[:, :self.k].T
        log_h = np.log((normalized.transpose(0, 2, 1) @ self.residual_projector.T) ** 2 + LOG_EPS)
        log_h = log_h.transpose(0, 2, 1)
        log_s = np.broadcast_to(log_var, log_h.shape)
        self.slope, self.intercept, self.z1, self.z2, self.use1, self.use2 = [], [], [], [], [], []
        for c in range(channels):
            s, h = log_s[:, :, c].ravel(), log_h[:, :, c].ravel()
            slope, intercept = np.polyfit(s, h, 1) if np.std(s) > 0 else (0.0, float(np.mean(h)))
            r = h - (slope * s + intercept)
            self.slope.append(slope)
            self.intercept.append(intercept)
            m1, d1 = robust(log_var[:, 0, c])
            m2, d2 = robust(r)
            self.z1.append((m1, d1))
            self.z2.append((m2, d2))
            use1, use2 = d1 > 1e-8, d2 > 1e-8
            if use1 and use2:
                a = (log_var[:, 0, c] - m1) / d1
                b = ((r.reshape(len(windows), WIDTH) - m2) / d2).mean(1)
                if abs(np.corrcoef(a, b)[0, 1]) > KILL_CORR:
                    use2 = False
            self.use1.append(use1)
            self.use2.append(use2)
        to = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32, device=device)
        self.t_floor2 = to(self.floor ** 2)
        self.t_proj = to(self.residual_projector)
        self.t_slope, self.t_intercept = to(self.slope), to(self.intercept)
        self.t_z1 = to(self.z1)
        self.t_z2 = to(self.z2)
        self.t_use1 = to(self.use1)
        self.t_use2 = to(self.use2)

    def _normalize(self, windows):
        mean = windows.mean(1, keepdims=True)
        var = windows.var(1, keepdims=True) + self.floor ** 2
        return (windows - mean) / np.sqrt(var), np.log(var)

    def score_windows(self, batch):
        mean = batch.mean(1, keepdim=True)
        var = batch.var(1, unbiased=False, keepdim=True) + self.t_floor2
        normalized = (batch - mean) / torch.sqrt(var)
        residual = torch.einsum("blc,ml->bmc", normalized, self.t_proj)
        log_h = torch.log(residual ** 2 + LOG_EPS)
        log_var = torch.log(var)
        r = log_h - (self.t_slope * log_var + self.t_intercept)
        z1 = (log_var - self.t_z1[:, 0]) / torch.clamp(self.t_z1[:, 1], min=1e-8) * self.t_use1
        z2 = (r - self.t_z2[:, 0]) / torch.clamp(self.t_z2[:, 1], min=1e-8) * self.t_use2
        return (z1 + z2).mean(-1)

    def dense_scores(self, values, step):
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        starts = np.arange(0, len(values) - WIDTH + 1, step)
        out = []
        with torch.no_grad():
            for b in range(0, len(starts), 2048):
                idx = torch.as_tensor(starts[b:b + 2048], device=self.device)
                batch = tensor[idx[:, None] + torch.arange(WIDTH, device=self.device)[None, :]]
                out.append(self.score_windows(batch).reshape(-1).cpu())
        return torch.cat(out).numpy()

    def parameters(self):
        return int(self.residual_projector.size + 6 * len(self.floor))


def detect(detector, fit_values, test_values, ratio):
    train_energy = detector.dense_scores(fit_values, 1)
    test_energy = detector.dense_scores(test_values, 1)
    threshold = np.percentile(np.concatenate([train_energy, test_energy]), 100 - ratio)
    scores = detector.dense_scores(test_values, WIDTH)
    return (scores > threshold).astype(int), scores


def main(name, measure):
    frame, split = load_unit(name)
    train, test = frame.iloc[:split], frame.iloc[split:]
    fit_part, _ = train_val_split(train.drop(columns="label"), 0.8, None)
    mean, std = fit_part.values.mean(0), fit_part.values.std(0)
    std = np.where(std > 0, std, 1.0)
    fit_values = (fit_part.values - mean) / std
    test_values = (test.drop(columns="label").values - mean) / std
    labels = test.label.to_numpy().astype(np.int64)
    ratio = recipe(name)["anomaly_ratio"]
    device = torch.device("cuda")
    torch.cuda.synchronize()
    began = time.perf_counter()
    detector = ADetector(fit_values, device)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - began
    record = {"dataset": name, "fit_seconds": fit_seconds, "k": detector.k, "parameters": detector.parameters(),
              "factor1_used": int(sum(detector.use1)), "factor2_used": int(sum(detector.use2)),
              "channels": len(detector.floor), "anomaly_ratio": ratio}
    timings = []
    for repetition in range(2 if measure else 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        alarms, scores = detect(detector, fit_values, test_values, ratio)
        torch.cuda.synchronize()
        timings.append({"seconds": time.perf_counter() - began, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
    record["metrics"] = metrics(labels, alarms, scores)
    record["cost_passes"] = timings
    folder = ROOT / "runs" / name
    target = folder / ("A_MEASURE.json" if measure else "A_RESULT.json")
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(folder / ("A_measure_outputs.npz" if measure else "A_outputs.npz"),
                        alarms=alarms, scores=scores, labels=labels)
    save_json(target, record)
    print("A_PASS", name, json.dumps({k: v for k, v in record.items() if k != "metrics"}),
          {k: round(record["metrics"][k], 4) for k in ("auroc", "ap", "f1", "aff_f1")}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1], "--measure" in sys.argv)
