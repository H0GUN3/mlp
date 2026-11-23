# Direct temporal decoder — fixed before candidate test scores

## Mechanism and scope

For this frozen network, each channel's post-Transformer latent h determines the
entire two-branch frequency reconstruction and final normalized time output.
Replace that expensive deterministic function F(h) with a shared small g(h).
Keep input normalization/denormalization, frequency patches, channel mask and
Transformer unchanged. Keep temporal/frequency anomaly scoring and calibration.
The student outputs time reconstruction directly; it is inference-only and does
not pretend to supply the original complex-spectrum training objective.

This is task-specific regression distillation, not a new compression principle.
It is not V0 itself: V0 remains the optional outer-window score averaging rule.

## Fixed forms

1. Linear control: a shared affine map from flattened latent to192 time values.
   Ridge fit, centered data; alpha=1e-4 times mean Gram diagonal.
2. Nonlinear candidate: the same frozen linear map plus a residual MLP
   `latent → 256 → ReLU → 256 → ReLU → 192`.
   Train-feature mean/std normalize the MLP input; std floor1e-3.
   Final residual layer starts at zero. Width256 is fixed, not searched.

For CalIt2 label the latent width is23×4=92. New parameters are shared across
channels, matching the source's shared reconstruction heads.

## Data and fitting

- Teacher and backbone: original fixed label checkpoint.
- Training raw rows0:2016, all1825 valid windows, three fixed mask draws
  seeds17100/17101/17102. Two channels give10950 latent/output examples.
- Validation raw rows2016:2520, all313 valid windows, seed17110.
  Separate chronological raw blocks; no overlapping raw observations across
  the train/validation boundary.
- Target: teacher normalized temporal reconstruction before RevIN denormalization.
  No anomaly labels are consumed for fitting, stopping or model selection.
- Linear solve in float64, inference weights float32.
- Residual training: seed2021, Adam lr1e-3, full-batch normalized-output MSE,
  maximum1000 epochs, validation every10 epochs, patience150 epochs without
  improvement greater than1e-8. Include the initial linear prediction as epoch0.
  Stop at ten GPU minutes. Save the best validation state, never the best test score.
- No width/rank/loss/threshold sweep or teacher retraining.

## Comparisons

On CalIt2 label, compare original, original without auxiliary work, existing
affine composition, linear student and nonlinear student. Each student skips
unused auxiliary work; the auxiliary-only arm separates that contribution.
Use a full excluded warmup per arm, then three paired inference RNG states
(saved original,2022,2023). For each arm, record native outputs and its existing
dense-window V0 outputs from the same source-equivalent loop.

Thus prior affine+V0 is directly tested. Models are loaded one at a time for
meaningful GPU peak accounting. Baselines and students use the same device
frequency scorer and evaluation denominator.

Do not claim comparison against every generic compression algorithm. The affine
student is a simple approximation control; no trained-weight SVD compression
baseline is run in this bounded trial. If needed for a later novelty claim it
remains an explicit gap.

## Gates

For every paired RNG state, AUROC/AP/raw-F1/Aff-F1 must not degrade by more than
1e-6 relative to original for detector-preserving success. Report exact alarm
matches separately; non-degradation is not bitwise numerical equivalence.
V0 variants are also compared to original V0, not presented as superior alarms
just because ranking improves. Efficiency gains cannot cancel quality failures.

Report raw score differences, precision/recall, event hits, parameter count,
runtime and GPU peak allocated memory. Verify normalized→denormalized wiring
and baseline replay before candidate results. Source and saved outputs remain
unchanged.

Only a candidate passing the native detector quality gate in all three primary
draws is transferred to an existing second evaluation unit. Otherwise stop the
candidate search and report the observed tradeoff, without test-driven repairs.
