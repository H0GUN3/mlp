# Check CATCH's affine expansion path at fixed learned weights

This experiment reuses the source, environment, checkpoint, data and threshold
from `../catch_efficiency_20261020`. It does not train a model or edit vendor files.

`fusion.py` precomposes the two affine projections and the first head linear
transformation. A hook captures the actual 64-dimensional intermediate; the
original expanded residual is retained. Subsequent ReLUs and residual blocks stay
unchanged. The runtime clears the intermediate after successful and failed calls.

Both reference and fused runtimes retain one active GPU copy of their weights.
The existing scorer's checkpoint interface aliases the active state. This common
deployment adjustment is not counted as a contribution of affine fusion.

## Fresh-run commands

```sh
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
PYTHON=../catch_efficiency_20261020/environment/bin/python
pyright --project pyrightconfig.json
"$PYTHON" -B -m unittest test_fusion -v
"$PYTHON" -u -B run_check.py
"$PYTHON" -u -B verify_results.py
```

The runner refuses an existing `results/` directory. Do not overwrite a failed
attempt or blindly rerun a completed experiment. Raw scores and failure details
are preserved for inspection.

## Evidence and interpretation

- `PROTOCOL.md`: fixed numerical, quality and timing conditions.
- `results/PROVENANCE.json`: frozen inputs, weights, code and environment.
- `results/FUSION.json`: actual-weight algebra audit and composition cost.
- `results/{arm}-{repetition}.json/.npz`: raw outputs and measured inference costs.
- `results/EXECUTION.json`: execution completion, not an independent verdict.
- `results/VERIFY.json`: saved-score verification and common quality metrics.
- `results/FAILURE.json`, if present: an actual failed step, not an empty result.

Float64 algebra equivalence and float32 hidden-block differences are distinct.
The final quality gate is the original score tolerance and identical fixed-threshold
predictions. Affiliated-F1 is calculated from the vendor's event metric functions;
its value must not be relabeled as ordinary F1.

Reference timing is measured before fusion; a reloaded reference pass follows it
to expose order/drift. Report both controls and initialization/conversion cost,
not just a best-looking steady-state speedup. GPU allocated and reserved memory
have different meanings. The protocol covers one checkpoint, series and GPU;
it does not establish a new method's novelty over general graph optimizers.

## Separate quality-preservation track

The initial numerical gate failed. After inspecting the preserved failure, the
user selected diagnostic-quality preservation as the primary acceptance criterion.
See `QUALITY_AMENDMENT.md`; the original gate and failure are not changed.

```sh
"$PYTHON" -B -m unittest test_quality -v
"$PYTHON" -u -B quality_run.py
"$PYTHON" -u -B quality_verify.py
```

This track reuses the three valid reference passes. It still executes and records
the original numerical test, while independently requiring zero decision
mismatches and the fixed metric tolerances. The candidate is measured three times,
followed by a reloaded reference control. No model is retrained or retuned.

- Original numerical result: `results/FAILURE.json`, `FAILURE_ANALYSIS.json`.
- New acceptance conditions: `QUALITY_AMENDMENT.md`.
- Quality-track measurements: `quality_results/EXECUTION.json`.
- Quality-track verdict: `quality_results/VERIFY.json`.

`QUALITY_PASS_WITH_NUMERICAL_NON_EQUIVALENCE` is not a numerical-equivalence PASS.
Do not describe the method as preserving every float32 score.

The final measured result and evidence check are in `REPORT.md` and
`FINAL_CHECK.json`. They report quality acceptance and numerical non-equivalence
as separate verdicts.

The completed interpretation and evidence check are in `REPORT.md` and
`FINAL_CHECK.json`. The initial failure remains part of the final result.
