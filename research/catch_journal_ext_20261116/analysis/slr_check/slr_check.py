"""slr-r2-check: label-free diagnostics for SLR-I applicability (PROTOCOL.md section slr-r2-check).

python slr_check.py <dataset> <seed>  -> analysis/slr_check/CHECK_<dataset>_s<seed>.json

Uses only the saved CATCH original (original.pt) and SLR-I head (qv.pt). Fit windows (first 80% of train) feed the
per-channel x->y ridge contrast; validation windows (last 20%, mask seed 17110) give D1/D2/D3. Test data is not read.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "analysis" / "why"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gate import (FIT_MASK_SEEDS, FIT_WINDOWS, VALIDATION_MASK_SEED, VALIDATION_WINDOWS,  # noqa: E402
                  load_unit, train_val_split, window_scores, window_starts)
from stage2 import load_original  # noqa: E402
from why_fits import triples  # noqa: E402

OUT = Path(__file__).resolve().parent


def main(name, seed):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    target = OUT / f"CHECK_{name}_s{seed}.json"
    if target.exists():
        raise FileExistsError(target)
    folder, learner, core = load_original(name, seed, device)
    config = learner.config
    L = config.seq_len
    frame, split = load_unit(name)
    train = frame.iloc[:split]
    fit_part, valid_part = train_val_split(train.drop(columns="label"), 0.8, None)
    fit_values = learner.scaler.transform(fit_part.values)
    valid_values = learner.scaler.transform(valid_part.values)
    C = fit_values.shape[1]
    binary_or_constant = int(sum(fit_part[c].nunique() <= 2 for c in fit_part.columns))

    qv = torch.load(folder / "qv.pt", map_location="cpu", weights_only=False)["state_dict"]
    W = qv["decoder.weight"].double().to(device)  # (out, in)
    bq = qv["decoder.bias"].double().to(device)

    # Per-channel joint sums of [x, y] on fit windows (for the per-channel ridge contrast).
    G = torch.zeros(C, 2 * L, 2 * L, dtype=torch.float64, device=device)
    S = torch.zeros(C, 2 * L, dtype=torch.float64, device=device)
    n = 0
    starts = window_starts(len(fit_values), L, FIT_WINDOWS)
    for mask_seed in FIT_MASK_SEEDS:
        for _, _, x, y, _, _, _ in triples(core, fit_values, starts, mask_seed, L, device):
            v = torch.cat([x, y], -1).double()  # (b, C, 2L)
            G += torch.einsum("bci,bcj->cij", v, v)
            S += v.sum(0)
            n += v.shape[0]
    mean = S / n
    gram = G - n * torch.einsum("ci,cj->cij", mean, mean)
    Wc, bc = [], []
    for c in range(C):
        gx = gram[c, :L, :L]
        lam = max(float(torch.diagonal(gx).mean()), 1e-12) * 1e-4
        w = torch.linalg.solve(gx + lam * torch.eye(L, dtype=gx.dtype, device=device), gram[c, :L, L:])
        Wc.append(w)
        bc.append(mean[c, L:] - mean[c, :L] @ w)
    Wc, bc = torch.stack(Wc), torch.stack(bc)  # (C, L, L), (C, L)
    del G, gram

    vstarts = window_starts(len(valid_values), L, VALIDATION_WINDOWS)
    zeros = lambda: torch.zeros(C, dtype=torch.float64, device=device)  # noqa: E731
    se_q, se_p, se_id, sy, sy2 = zeros(), zeros(), zeros(), zeros(), zeros()
    cnt = 0
    t_scores, s_scores = [], []
    for batch, _, x, y, output, stdev, mu in triples(core, valid_values, vstarts, VALIDATION_MASK_SEED, L, device):
        xd, yd = x.double(), y.double()
        pq = xd @ W.T + bq
        pp = torch.einsum("bci,cij->bcj", xd, Wc) + bc
        se_q += ((pq - yd) ** 2).sum((0, 2))
        se_p += ((pp - yd) ** 2).sum((0, 2))
        se_id += ((xd - yd) ** 2).sum((0, 2))
        sy += yd.sum((0, 2))
        sy2 += (yd ** 2).sum((0, 2))
        cnt += yd.shape[0] * yd.shape[2]
        t_scores.append(window_scores(batch, output, config).cpu())
        student = pq.float().transpose(1, 2) * stdev + mu
        s_scores.append(window_scores(batch, student, config).cpu())
    sst_c = sy2 - sy ** 2 / cnt
    tot = cnt * C
    sst_pool = float(sy2.sum() - sy.sum() ** 2 / tot)

    def pooled(se):
        return 1 - float(se.sum()) / sst_pool

    live = (sst_c > 1e-12 * float(sst_c.max())).cpu().numpy()
    r2c = (1 - se_q / sst_c).cpu().numpy()
    r2c_live = r2c[live]
    rho = float(spearmanr(torch.cat(t_scores).numpy(), torch.cat(s_scores).numpy())[0])
    r2_q, r2_p = pooled(se_q), pooled(se_p)
    record = {
        "dataset": name, "seed": seed, "channels": C, "binary_or_constant_channels_fit": binary_or_constant,
        "validation_windows": len(vstarts), "fit_rows_per_channel": n,
        "D1_shared_r2": r2_q,
        "D2_min_channel_r2": float(r2c_live.min()),
        "D2_p10_channel_r2": float(np.percentile(r2c_live, 10)),
        "D2_median_channel_r2": float(np.median(r2c_live)),
        "D2_argmin_channel": int(np.flatnonzero(live)[np.argmin(r2c_live)]),
        "zero_variance_channels_valid": int((~live).sum()),
        "D3_score_spearman": rho,
        "identity_r2": pooled(se_id),
        "perchannel_ridge_r2": r2_p,
        "unexplained_ratio_shared_over_perchannel": (1 - r2_q) / max(1 - r2_p, 1e-12),
        "channel_r2": [float(v) if ok else None for v, ok in zip(r2c, live)],
    }
    with target.open("x") as f:
        json.dump(record, f, indent=2)
    print("SLR_CHECK_PASS", name, seed, json.dumps({k: v for k, v in record.items() if k != "channel_r2"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
