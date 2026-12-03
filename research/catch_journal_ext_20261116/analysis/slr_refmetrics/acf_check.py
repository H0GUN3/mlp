"""Compare the numpy `acf` in tsb_ad_src/slidingWindows_npacf.py with statsmodels v0.14.4 acf (lead request, 2026-11-25).

statsmodels is not installed. The reference below is the statsmodels source path that TSB-AD's call
`acf(data, nlags=400, fft=True)` executes (adjusted=False, missing="none", qstat=False, alpha=None), transcribed
statement by statement from statsmodels_src/stattools.py (acovf L396-L533, acf L579-L722, tag v0.14.4,
commit 054a626210d919ebdd6296fa6b8d895f767bd544); `_next_regular` is executed verbatim from compat_scipy.py L14-L58.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from gate import load_unit  # noqa: E402

compat = (HERE / "statsmodels_src/compat_scipy.py").read_text().splitlines()
start = next(i for i, line in enumerate(compat) if line.startswith("def _next_regular"))
end = next(i for i in range(start + 1, len(compat)) if compat[i].startswith("def "))
namespace = {}
exec("\n".join(compat[start:end]), namespace)
_next_regular = namespace["_next_regular"]

spec = importlib.util.spec_from_file_location("npacf", HERE / "tsb_ad_src/slidingWindows_npacf.py")
npacf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(npacf)


def statsmodels_acovf(x):
    xo = x - x.mean()
    n = len(x)
    d = n * np.ones(2 * n - 1)
    nobs = len(xo)
    n = _next_regular(2 * nobs + 1)
    Frf = np.fft.fft(xo, n=n)
    acov = np.fft.ifft(Frf * np.conjugate(Frf))[:nobs] / d[nobs - 1 :]
    return acov.real


def statsmodels_acf(x, nlags):
    x = np.asarray(x, dtype=np.float64)
    avf = statsmodels_acovf(x)
    return avf[: nlags + 1] / avf[0]


def find_length_rank_with(acf_function, data):
    original = npacf.acf
    npacf.acf = lambda values, nlags, fft=True: acf_function(values, nlags)
    try:
        return int(npacf.find_length_rank(data, rank=1))
    finally:
        npacf.acf = original


def compare(label, data):
    data = np.asarray(data, dtype=np.float64)
    x = data.squeeze()[: min(20000, len(data))]
    ours, reference = npacf.acf(x, nlags=400, fft=True), statsmodels_acf(x, 400)
    finite = np.isfinite(reference)
    return {"case": label, "n": int(len(x)), "max_abs_diff": float(np.max(np.abs(ours[finite] - reference[finite]))) if finite.any() else None,
            "nan_pattern_equal": bool(np.array_equal(np.isnan(ours), np.isnan(reference))),
            "window_ours": int(npacf.find_length_rank(data.reshape(-1, 1), rank=1)),
            "window_reference": find_length_rank_with(statsmodels_acf, data.reshape(-1, 1))}


rng = np.random.default_rng(0)
t = np.arange(5000)
cases = [("sine_period_48_plus_noise", np.sin(2 * np.pi * t / 48) + 0.3 * rng.standard_normal(len(t))),
         ("random_walk", np.cumsum(rng.standard_normal(3000))),
         ("white_noise_odd_length", rng.standard_normal(1001))]
for name in ["CalIt2", "GECCO", "PSM", "MSL", "SMD"]:
    frame, _ = load_unit(name)
    cases.append((f"{name}_full_series_channel0", frame.drop(columns="label").to_numpy(dtype=np.float64)[:, 0]))
results = []
for label, data in cases:
    with np.errstate(invalid="ignore", divide="ignore"):
        results.append(compare(label, data))
    print(results[-1], flush=True)
with (HERE / "ACF_CHECK.json").open("x") as stream:
    json.dump(results, stream, indent=2)
