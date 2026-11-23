# Actual-weight check of CATCH affine-path fusion

## Scope

Reuse `catch_efficiency_20261020` source, data, checkpoint, environment and seed.
No training, new data, threshold tuning, vendor edits, or unrelated optimization.
The reference already uses GPU-direct frequency aggregation (`device`), not the
slow CPU-allocation implementation.

Fuse only the path from the channel-fusion module's 64-dimensional representation
through its 256-dimensional projection, real/imaginary projection, and the first
6,144-dimensional head linear transformation. Keep the original expanded input
for the residual addition, and preserve all later nonlinear/residual operations.
Patch-major ordering is mandatory.

## Common deployment policy

Both arms load the same trained weights once and retain one active GPU copy.
The public scorer's checkpoint interface aliases that active state, rather than
retaining a second GPU checkpoint. This common deployment adjustment is not part
of the candidate's claimed gain. It must reproduce the existing saved scores.

Weight composition uses float64 once, then stores the fused inference weights in
the original float32 dtype. Record composition time and peak allocation separately.
The inference path itself remains float32. Initialization and diagnostic probes
are excluded from steady-state inference timing but explicitly reported.

## Validation before timing

- Unit checks cover patch-major layout, both branches, bias, residual preservation,
  CPU/GPU, and clearing the temporary representation on normal/error exits.
- Capture an actual two-window input to the trained first blocks.
- Verify the affine identity in float64 using the actual trained weights and
  captured latent representation (`rtol=1e-10, atol=1e-10`).
- Report the float32 hidden-block differences; these are diagnostics rather than
  the final detection-quality criterion.
- Gate actual inference on score comparison with the original stored results:
  `rtol=1e-5, atol=1e-6`, same nonfinite masks and zero fixed-threshold mismatches.
  Do not loosen these criteria after a failure.

## Performance and final quality

Measure three full warmed test passes before and after fusion. Synchronize CUDA,
clear unused cache and perform one full excluded warm-up before each measurement.
Then reload the reference and measure one additional warmed control pass to
expose order/drift effects. No retraining is involved.

Record native public scoring wall time, peak allocated/reserved memory, parameter
counts and weight-composition/initialization cost. Report the gain relative to
both the original reference median and the post-fusion reference control.
Do not turn parameter savings into an unmeasured peak-memory claim.

Use the same validation-derived threshold and native scored prefix (28,416 points).
Compute raw precision/recall/F1, AUROC/AUPRC, and the vendor affiliation metric from
saved predictions. No point-adjustment or favorable-case filtering.
Raw classification and affiliation results must match; AUROC/AUPRC differences
must be <=1e-6. Preserve the native unscored tail.

## Failure and claims

Keep failures and partial output. On a genuine block/formula error fix only that
implementation; do not retrain or modify the baseline. If final score/decision
preservation fails, report the candidate as failing this contract.
This check can demonstrate a software effect, not establish novelty over all
existing graph optimizers or generality beyond the one model/data/GPU setting.
