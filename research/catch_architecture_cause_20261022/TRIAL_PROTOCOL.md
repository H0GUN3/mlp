# Frozen-weight architecture trial — fixed before candidate metrics

## Structures

Baseline: per-window RevIN → FFT patches → sampled channel interaction → original
reconstruction → temporal + .05 frequency score → select one nonoverlap context.

**C: physical-point consensus.** Preserve every learned operation and score.
For every physical point t, average scores from all length-192 windows containing
t, dividing by geometric coverage. Reuse the dense train/test passes already
present in `detect_label`; remove its final nonoverlap model pass. Track original
shuffled training indices so calibration means are aligned to physical points.
Use the native 97th percentile on concatenated per-point train/test means.
No test labels enter this computation. This keeps the native transductive use of
test scores; it is not a train-only/online calibration claim.

**I: exact channel isolation.** Keep the sampled binary mask, q/k/v, parameters,
scale, contrastive-loss computation and reconstruction. Apply negative infinity
to excluded scaled logits before softmax. The diagonal is always allowed.
This frozen-inference intervention is not a trainable implementation: no claim
is made about gradients through Boolean masking or the result of retraining.

Compare baseline, I, C and C+I. This factorial comparison separates both changes;
do not pick whichever metric or combination happens to improve.
Known overlap averaging and exact attention masking are prior mechanisms, not
new theoretical contributions.

## Ablations and predictions

- C with original threshold: separates score-flow change from recalibration.
- Native single-context scores with consensus threshold: threshold-only control.
- Single nonoverlap-context extraction from the already-computed dense pass:
  distinguishes reuse alone/different random draw from context aggregation.
- On score recipe, native API has no dense pass. C must pay for its extra windows;
  never describe its inference as free or as a speed improvement without timing.
- C may suppress random/boundary context artifacts, but can smear or dilute
  anomaly evidence; a repaired point is not a success if more points are damaged.
- I enforces zero blocked mass exactly but may hurt weights trained with leakage.
  If discrimination does not improve, isolation violation is not an established
  explanation of the low aggregate detection quality.

## Fixed evaluation

Use both existing CalIt2 recipes/weights, same scaler, split, lambda, native
2496 outputs plus official 24 zero pad. Do not exploit dense tail coverage to
change the scoring denominator. No training, fitting or coefficient search.

Use original saved RNG state and two fixed additional states, seeds 2022/2023.
Each I comparison restores the corresponding baseline RNG state. Training
shuffle, batch sizes and loader iterator RNG consumption must be identical.
Original-state baseline must replay saved native output and calibration scores.
Three RNG states are sensitivity checks, not independent datasets/training runs.

Primary label success: improve at least one of raw F1/Aff-F1 >1e-6 and degrade
none of raw F1/Aff-F1/AUROC/AUPRC by more than 1e-6.
Primary score success: improve at least one of AUROC/AUPRC >1e-6 and degrade neither.
Report all states, paired deltas, precision/recall, repaired/damaged points and
event coverage. This is a descriptive non-degradation rule, not a significance
or population-level equivalence test.

Measure synchronized neural scoring seconds, CPU aggregation/threshold seconds,
forward-window counts, GPU peak allocated bytes and parameter counts.
Same hardware, private environment, no affine fusion mixed into this test.
Indexed matrix capture overhead is common to the comparison and must be stated;
these timings are a bounded research harness, not deployment latency guarantees.

No new independent dataset is required to report a negative finding. A promising
joint gain requires a frozen transfer test on the existing SMD unit before any
generalization claim; no per-dataset retuning.

## Stop rule

Run these predeclared tests once per RNG state. If changes trade metrics or fail,
retain those results and do not optimize on the same test labels. Report the
root mechanisms actually demonstrated, the tested architecture, and why it is
or is not recommended. Further retraining is not justified solely by a negative
frozen intervention.
