# CalIt2 fixed-checkpoint transfer check

This reuses the two reproduced original models. It does not retrain either model.
`PROTOCOL.md` fixes the comparison and separates efficiency from higher accuracy.

The loader restores the source scaler, training loader and saved RNG states.
Original detection must first reproduce the saved original output. Both measured
arms then share GPU-direct frequency aggregation and one resident GPU weight copy.
Optimizer state from the earlier fitting process is not retained in either arm.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2021
PY=../catch_efficiency_20261020/environment/bin/python
pyright --project pyrightconfig.json
"$PY" -B -m unittest test_cross -v
"$PY" -u -B diagnose.py
timeout 600 "$PY" -u -B run_cross.py score
timeout 600 "$PY" -u -B run_cross.py label
"$PY" -u -B verify_cross.py
```

Preserve existing attempts; do not overwrite outputs or rerun finished work.
`results/{mode}/REPLAY.json` establishes checkpoint replay.
`COMPOSITION.json` reports one-time coefficient construction.
Each measured NPZ/JSON contains native scores and its measured full-call cost.
`results/VERIFY.json` checks both modes independently of the inference code.
Read `all_quality_pass` separately from execution completion.

`DIAGNOSIS.json` uses existing original predictions. Its oracle F1 values use test
labels solely to diagnose threshold headroom. They are **not** an improved model
result, and no test-selected threshold is exported.

Do not combine the score-mode AUROC and label-mode Affiliated-F1 with one model's
cost. They use different released configurations and different weights.
Do not interpret floating-point perturbations from an equivalent affine formula
as a new accuracy mechanism. No higher-accuracy method is claimed by this runner.

The bounded diagnostic follow-up is documented in `COMPONENT_PROTOCOL.md`.
`components.py` captures one public detection call per original configuration and
evaluates the fixed combined/temporal-only/frequency-only alternatives without
retraining or a coefficient sweep. In its receipt, `new_neural_inference_passes`
counts public calls, not individual model-forward batches.

```sh
"$PY" -B -m unittest test_components -v
"$PY" -u -B components.py
"$PY" -u -B verify_components.py
```

Read all component results, not only an improving metric. Final interpretation:
`REPORT.md`; execution/verification evidence: `FINAL_CHECK.json`.
