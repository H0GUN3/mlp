# CATCH inference aggregation efficiency — frozen question

## Goal and scope

Determine whether replacing CATCH's materialized overlap-score tensor reduces
whole-inference latency and peak GPU memory while preserving scores, thresholds,
predictions, and detection metrics.

Compare exactly three arms:

1. `original`: the pinned public implementation.
2. `device`: the same dense aggregation, with temporary allocation/index creation
   on the input device instead of CPU followed by transfer.
3. `fold`: direct overlap addition with `torch.nn.functional.fold`.

The source commit is `3647c69be5eb56649b072596cf89098e689e20c3`.
Vendor files remain unchanged. Extensions and execution evidence live here.
No additional model, accuracy-oriented modification, or hyperparameter search.

The fixed configuration is the official `detect_score/SMD_script/CATCH.sh` preset
recorded in `config.json`: five epochs, batch 64, sequence 192. Seed is 0.

## Ordered work and dependencies

Source/data/environment -> configuration manifest -> implementation and focused
checks -> one original trained checkpoint -> paired real-data scoring -> full
latency/memory measurements -> independent verification and report.

Reuse an authentic compatible checkpoint if available. Otherwise train the
original model once and reuse that checkpoint for all arms. Record the exact
configuration, training/validation split, selected checkpoint, and environment
before comparing outputs. Do not match the paper's reported accuracy as a gate.

## Data and fairness

Select SMD `machine-1-1`, a real public multivariate server-metric series, before
reading labels or results. Use its published train/test split and test labels.
This is one series, not a reproduction of the entire SMD benchmark.
Use the original CATCH preprocessing, window construction, forward computation,
loss/scoring settings, and fixed model configuration.

All three arms receive the same weights and batches in the same order.
Preserve stochastic inference behavior: reset/capture the same random state for
paired executions; do not silently replace stochastic channel masks.
Use an identical threshold for the three arms. Any original label-free threshold
calibration and its input data must be recorded. Labels are for scoring only,
never for choosing the series, checkpoint, optimization, or threshold.

Specifically, use the original public `detect_score` method. Calibrate one fixed
99th-percentile threshold from original-model scores on its normal validation
tail, then reuse it for every arm/pass. This common evaluator is not a reproduction
of the paper's `detect_label` threshold policy, which also scores overlapping
train/test windows. No test labels enter calibration.
The native nonoverlapping scoring loader drops an incomplete final window;
report its unscored tail explicitly rather than adding a different tail policy.
The synthetic regular DataFrame index satisfies the source API and is not a claim
about physical sampling cadence.

## Exact optimization boundary

Only replace the overlap aggregation in
`ts_benchmark/baselines/catch/utils/fre_rec_loss.py:frequency_criterion.forward`.
Keep patch extraction, FFT, per-patch frequency loss, padding and fusion unchanged.
The original denominator counts nonzero contributions, not all covering patches.
Retain zero-loss behavior, including NaN masks; do not repair unrelated behavior.
The rejected prefix-sum prototype is not an implementation candidate.

Focused checks cover ordinary values, zero/mixed-zero patches, one patch, stride
and padding boundaries, large/small magnitudes, and CPU/GPU paths.
Reuse valid prior evidence only for unchanged operations; test the full callable
and its real consumers after integration.

## Correctness and performance evidence

- Score comparison: exact shape/order/nonfinite masks, maximum/mean difference,
  and `rtol=1e-5, atol=1e-6`; do not relax this after seeing failures.
- Decisions: identical fixed-threshold predictions, report mismatch count.
- Metrics: common raw precision/recall/F1 and score-based AUROC/AUPRC where defined.
  No point-adjustment hidden behind an online-performance claim.
  Require exact confusion-matrix metrics and AUROC/AUPRC differences <=1e-6.
- Whole inference includes model forward, FFT/scoring, aggregation, and transfer
  of scores back to CPU. Report data loading/preprocessing and training separately.
- GPU synchronization at timing boundaries; warm-up excluded; alternate arm order;
  measure repeated full passes over the same test sequence without retraining.
- Report absolute latency and peak allocated/reserved GPU memory, not only ratios.
  Compare fold against both original and allocation-only control.
- Record any observer/timing overhead and actual batch/series/window counts.
- A local aggregation speedup is not a whole-model speedup.

Start with three measured full passes per arm after warm-up. Increase repetition
only if timing noise materially prevents interpreting the result, not routinely.
Before each measured pass, clear this process's unused GPU cache and perform one
excluded full warm-up for that arm, so peak-reserved memory does not merely inherit
the preceding arm's large cache. Rotate arm order across the three repetitions.

## Safety and recovery

Use one available GPU and one sequential experiment process. Do not touch other
users, shared/root accounts, RPC configuration, protected RCA data, or old runs.
Install missing packages only in an isolated experiment environment.
Keep checkpoints, logs, failed checks, and source/data hashes.
If an execution fails, identify whether training, inference, or derived reporting
failed and resume only the affected step; do not blindly rerun trained models.
No project git commit, external publication, or unrelated cleanup.

## Completion

Provide runnable isolated implementation, focused passing checks, actual
real-data prediction/metric comparison, whole-inference latency/memory results,
and a concise Korean report with remaining limitations.
