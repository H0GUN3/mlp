# CalIt2 transfer and detection-quality investigation

## Fixed questions and scope

1. Does the existing affine transformation preserve quality and reduce full
   inference cost on both reproduced CalIt2 configurations?
2. Is higher detection quality actually demonstrated, or merely possible?

Reuse the two saved original checkpoints, data, source and environment from
`catch_baseline_reproduction_20261021`. Reuse `fusion.py` unchanged.
No training, new dataset, external model, parameter sweep or test-label tuning.
The score and label configurations remain separate experiments.

## Replay first

Load the saved best weights and scaler. Rebuild the original normalized 80% train
loader for `detect_label`, and restore the saved Python/NumPy/Torch/CUDA states
immediately before detection. Check the unmodified original output against its
saved output before any transformation.

Both measured arms use the already validated GPU-direct aggregation and one active
GPU weight copy, without optimizer/gradient state. Check this common control
against the saved original too. Do not credit these common changes to fusion.
Earlier post-training memory/timing receipts are not the performance comparator.

Match the native evaluation: full 2,520 labels, 2,496 returned points plus 24 zeros.
Score mode has no official binary decision output; do not invent a threshold.
Label mode retains its source ratio-3 threshold procedure.

## Quality and timing, fixed before candidate results

- Baseline replay must pass score rtol=1e-5/atol=1e-6, metric differences <=1e-6,
  and exact binary decisions where applicable; otherwise stop.
- Candidate scores must be finite and the right length.
- Candidate AUROC/AUPRC differences must be <=1e-6 in each mode.
- Label mode additionally requires zero decision mismatches and identical
  precision/recall/raw F1/Affiliated-F1.
- Record original numerical allclose PASS/FAIL separately. Never relax it after
  failure or call rounding-induced metric changes a new accuracy mechanism.
- Preserve quality failures explicitly. Execution completion does not imply
  quality acceptance; performance for a failing candidate is not a valid joint win.

Per configuration: three warmed reference passes, three warmed fused passes,
then one warmed reloaded reference control. Synchronize CUDA and measure the
public detection call, including normalization/loaders/scoring/CPU return.
RNG restoration, checkpoint loading, compilation, validation and file writing
are outside that timed call. Record preparation separately.

## Higher-quality analysis

Use stored original outputs first. Separate binary threshold errors from ranking
quality using AUROC/AUPRC and an explicitly labeled test-oracle F1 ceiling.
An oracle ceiling is a diagnostic, not a deployable result; never publish its
test-selected threshold as our method.

The affine identity cannot systematically improve the real-valued learned function.
Any genuine quality change needs a distinct mechanism and evaluation.
Only test a small additional candidate if evidence identifies a relevant error
mechanism and its settings can be fixed using training/validation data without
test-label selection or extra supervision. Document that decision before running it.
Otherwise report what remains unproved rather than starting speculative training.

## Bounds

Same RTX A6000, one GPU at a time, one CPU thread. At most 10 minutes per
configuration's replay/benchmark run. Preserve all previous artifacts and source.
Use saved-output verification and focused restoration/gate checks; no broad
literature search, package changes, or automatic expansion.
