# CATCH same-weight inference efficiency

The original CATCH model is trained once. Three inference paths share its weights,
inputs, random seed, preprocessing, score fusion, and one validation-derived
threshold. Only overlapping frequency-score aggregation differs.

- `optimized.py`: allocation-only and direct-fold inference alternatives.
- `experiment.py`: provenance, original training, paired full scoring and timing.
- `verify.py`: verifies saved scores and computes common metrics independently.
- `test_optimized.py`: full-frequency CPU/GPU checks and failure/metric checks.
- `PROTOCOL.md`, `config.json`: question and fixed evaluation choices.
- `CHECKS.json`: static and focused-test evidence; not final real-data evidence.

## Provenance

Source: `decisionintelligence/CATCH`, commit
`3647c69be5eb56649b072596cf89098e689e20c3`. Its files are not edited.
The model settings match `scripts/multivariate_detection/detect_score/SMD_script/CATCH.sh`.

Data: `NetManAIOps/OmniAnomaly/ServerMachineDataset`, the original
`train`, `test`, and `test_label` files for `machine-1-1.txt`, stored here as
`data/train.csv`, `test.csv`, and `test_label.csv`.
Their exact hashes and dimensions are in `results/MANIFEST.json`.
No other series or protected RCA data is used.

The original normal train split is divided 80/20 by its own code.
One checkpoint is selected using the original validation MSE.
This is not a reproduction of the complete paper benchmark.

## Environment

Execution uses `environment/bin/python`, an experiment-local venv with access to
existing user packages. Local installation resolved NumPy ABI compatibility with
NumPy 1.26.4 and supplied einops/reformer-pytorch for the original eager imports.
The dependency resolver also installed a local PyTorch 2.14.1+cu130.
The user's existing PyTorch 2.11.0+cu130 was checked and remains unchanged.
Runtime versions are recorded in the manifest; do not compare new wall times
directly with the earlier Torch 2.11 isolated microbenchmark.

The project type-checker configuration names this environment and the inherited
user site-packages. Use that configuration, not a different workspace interpreter.

## Commands

Run these sequentially in this directory, with an available GPU selected:

```sh
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
pyright --project pyrightconfig.json
environment/bin/python -B -m unittest test_optimized -v
environment/bin/python -B experiment.py prepare
environment/bin/python -u -B experiment.py train
environment/bin/python -u -B experiment.py benchmark
environment/bin/python -u -B verify.py
```

These are fresh-run commands. Output files refuse overwrites. Do not rerun
`prepare` or training when valid receipts/checkpoints already exist. A training
completion followed by an inference/report failure does not justify retraining.
Preserve unsuccessful outputs and decide the narrow recovery step first.

## What the measurements mean

The timed public `detect_score` call includes standardization, checkpoint reload,
native window loading, network forward, FFT, score aggregation and CPU score
transfer. Shared random-seed reset and stdout capture overhead are also included.
Disk saving of evidence is outside the timer. GPU synchronization bounds timing.
There is one excluded full warm-up before each of the three measured passes
per arm; arm order rotates. Peak allocated and reserved memory are both recorded.

The model's stochastic masks remain enabled and use the same seed for each arm.
The shared threshold is the 99th percentile of original-model validation scores.
This is an explicitly common evaluator, not the original `detect_label` policy.
No point-adjustment is applied. The native loader excludes an incomplete final
window; the verifier reports its length and anomaly count rather than hiding it.

## Evidence

- `results/MANIFEST.json`: source/data/config hashes, environment and shapes.
- `results/TRAIN.json`, `checkpoint.pt`: original training and selected weights.
- `results/CALIBRATION.json`: threshold provenance.
- `results/{arm}-{repetition}.json/.npz`: full timings and raw scores.
- `results/BENCHMARK.json`: executed passes, not a correctness verdict.
- `results/VERIFY.json`: prediction/metric comparison and performance summary.
- `REPORT.md`, `results/FINAL_CHECK.json`: final interpretation and report/code checks.

Only an actual `VERIFY.json` PASS supports a completed correctness claim.
A microbenchmark speedup is not automatically a full-model speedup.
