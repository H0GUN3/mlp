# Bounded CATCH lightweight-decoder investigation

## Question

Can a lighter calculation or a single compact reconstruction function replace
the large reconstruction chain without degrading the evaluated detection task?
Do not assume that parameter concentration proves redundancy or improved accuracy.

Primary setting: the existing CalIt2 label checkpoint (837,423,724 parameters).
Reuse the score and SMD checkpoints only for a fixed transfer check of a promising
candidate. Preserve source, checkpoints, prior experiments and V0 naming.

## First decision: diagnostics, not candidate test selection

1. Profile disjoint modules and full score computation with CUDA events on
   128 fixed training windows; two warmups and five measurements.
   Parameter fractions are not runtime fractions. Instrumentation overhead is
   reported and this is not public-API latency.
2. Inspect sampled activation covariance of the compact latent and the residual
   reconstruction blocks. This is sampled activation rank, not global weight rank.
   A cheap linear map from latent to teacher output is a feasibility control,
   evaluated on chronological validation data, never test labels.
3. At 32 fixed training positions, compare natural window contexts against the
   same inputs using fixed per-position reference mean/std.
   Separately circularly reindex the same reference window with fixed statistics:
   this probes whole-network reindexing/boundary sensitivity, not a decoder-only
   attribution. Report confounding and do not force additive causal percentages.
4. Check whether skipping inference-only contrastive-loss work preserves original
   outputs. The channel mask itself remains active.

Diagnostic budget: one original checkpoint load, bounded batches, at most five
minutes of GPU execution. No full 11776×11776 SVD or model zoo.

## Conditional candidate and controls

If the expensive reconstruction function is indeed a main cost, expose its
compact input h (before the frequency-transformer output expansion).
For each channel, the entire two-branch reconstruction/iFFT/ircom chain is a
deterministic function of h in evaluation mode. Test replacing that function with
one shared compact decoder to normalized temporal output, keeping the original
backbone, mask, RevIN and scoring.

This is function approximation/distillation, not a new theorem or automatically
a new research method. Compare a simple linear decoder with a small nonlinear
decoder; freeze the exact architecture/training budget in a separate protocol
before obtaining candidate test scores. No architecture/width/rank sweep.
If diagnostics do not support this substitution, record that result and do not
train merely because the idea was mentioned.

Source train prefix: rows0:2016; validation:2016:2520; test:2520:5040.
Teacher/student fitting uses train inputs and teacher outputs only. Model selection
uses validation teacher fidelity, not test anomaly labels. Do not retrain the
837M-parameter original. Maximum new compact training budget: ten GPU minutes
per approved recipe, at most two compact forms (linear control and one fixed MLP).

## Required comparisons

- Original replay and prior GPU allocation policy.
- Inference auxiliary-work removal, with output and exception-restoration checks.
- Prior affine optimization plus V0: directly verify the combination rather than
  multiplying old speedup factors.
- Compact replacement vs original and linear control; also disclose what changes
  when its scores are fed into V0. No new name such as V1 until adopted.
- Three paired inference RNG states on the primary setting.
- Transfer only if the candidate passes the primary predeclared quality criterion;
  otherwise retain negative results and stop without another corpus.

## Acceptance and evidence

Same weights outside the replacement, scaler, input split, scores, calibration,
native output length, official zero padding, hardware and precision.
For quality: label AUROC/AP/raw-F1/Aff-F1 may not degrade by >1e-6; compare each
paired RNG state. Score mode: AUROC/AP use the same bound. Report precision/recall,
alarm disagreements and event hits separately. Inference replicates are not
independent training/data replicates. Never loosen this gate after seeing results.
Large efficiency gains with a failed quality gate remain tradeoffs, not success.

Measure parameter count, GPU peak allocated memory and synchronized runtime.
Include or separately disclose conversion/fitting/warmup costs. Restore runtime
patches on exceptions. Save raw scores, train/validation receipts and independent
reconstruction checks in this new folder; do not overwrite prior output.

## Stop conditions and recovery

No new package installation, full baseline benchmark, new data download or broad
literature campaign. Correct implementation failures and rerun only affected work.
Keep completed outputs; failed attempts get distinct receipts, not silently
overwritten evidence. If quality fails, explain the failure and the precise next
decision, rather than tuning against test labels.
