# CATCH: causal architecture investigation

## Goal and scope

Determine whether a structural information/score-flow limitation explains the
observed detection errors, then test a corresponding architecture change.
The target is meaningful detection-quality improvement with explicit computation
cost, not a new name for affine fusion or a favorable single metric.

Inspect the full flow: normalization → FFT/patch representation → channel
interaction → reconstruction → point scoring/overlap → threshold/evaluation.
Cover every stage, but do not execute a speculative model zoo.
Reuse CalIt2's two checkpoints and the existing SMD checkpoint/data/outputs.
Do not reproduce all paper tables, download new corpora, or alter existing artifacts.

## Existing evidence to reuse

- Affine composition preserves evaluated quality; it is not a new accuracy mechanism.
- CalIt2 label: TP13/FN61/FP74; 13 true events, 9 hit; raw F1 .16149, Aff-F1 .84060.
- Threshold oracle raw-F1 ceiling .17677 is diagnostic only.
- Removing temporal or frequency scoring does not jointly improve relevant metrics.
- Mean-score/variance correlation does not explain the observed false positives.
- Captured label calibration components contain 1,825 shuffled train windows and
  2,329 sequential test windows, each length 192; these are existing observations.

## Competing mechanisms and required tests

| ID | Mechanism | Mathematical/software implication | What would make it relevant |
|---|---|---|---|
| H0 | Large affine expansion before nonlinear head | Equivalent smaller-input evaluation | Already verified; no new accuracy claim |
| H1 | Input-derived normalization statistics | Full-window additive level shifts can cancel from residual scoring | Real missed events exhibit that kind of shift, not only a synthetic example |
| H2 | Reconstruction/learned channel behavior | Anomaly copying or stochastic instability may reduce residual separation | Controlled perturbation and repeat-input comparisons, not low F1 alone |
| H3 | Spectral patch loss broadcast to every covered point | Within-patch location information can be lost; zero-excluding denominator has special cases | Synthetic localization failure plus corresponding natural error support |
| H4 | Outer-window selection discards already computed contexts | Same physical point can receive inconsistent scores; label path recalculates a nonoverlap output | Trace-confirmed discarded evidence and controlled context sensitivity |
| H5 | Threshold and evaluation policy | Can change alarms without improving ranking | Already bounded by oracle/component evidence; do not tune on test labels |

Each mechanism needs its predicted observation, a counterexample/alternative,
and an empirical relevance verdict. A mathematical blind spot is not automatically
the cause of the measured failures.

## Conditional architecture directions

- H1: preserve a separate path for statistics only if lost statistics explain
  real errors; do not indiscriminately score normal distribution shifts as anomalies.
- H2: modify reconstruction/conditioning only if controlled sensitivity identifies
  copying or unstable channel behavior. New training needs a matched control.
- H3: retain frequency evidence but replace uniform point broadcast with a
  mathematically justified localization/synthesis path.
- H4: reuse and aggregate existing window evidence, separating context effects
  from random-mask effects. Do not call extra inference views free when absent
  from the original path.

Select at most two structure changes on mechanism evidence, not on the best test
metric. If two coupled changes are proposed, include their separate ablations.
Known normalization, overlap-add, ensembling and attribution ideas remain prior art.

## Ordered work

1. Trace relevant source and construct software/mathematical claims.
2. Reuse saved dense-window components for descriptive diagnostics.
3. Run small controlled mathematical and model probes to confirm/refute mechanisms.
4. Record cause verdicts and select an architecture before examining its new outputs.
5. Implement and validate baseline-equivalent controls, then run the selected comparison.
6. If promising, check a second existing setting/data unit and paired RNG states;
   do not hide unfavorable transfer or increase test-driven tuning.
7. Report scope, costs, alternatives refuted, and unresolved causes.

## Evaluation and interpretation

Same source, weights, data, native split, labels and evaluation denominator.
Preserve official calibration logic unless changing it is the named intervention.
Never choose a threshold/coefficient with test labels.
Primary score criteria: AUROC/AUPRC. Primary label criteria: Aff-F1/raw F1, with
AUROC/AUPRC and precision/recall reported to expose tradeoffs.
Keep the earlier non-degradation tolerance (1e-6) as a descriptive gate, not a
statistical equivalence claim; any changed criterion must be declared prospectively.

Discovery data has already been inspected. New architecture outputs on it are
exploratory, not unseen-test confirmation. Paired RNG repetitions do not create
independent training or dataset replicates. A root-cause statement is limited to
the tested failure type, never a claim to explain every CATCH error.

## Resources and recovery

Use existing environment and an idle GPU. No broad package changes.
Start with cached/CPU and small GPU probes; no new training by default.
If training is necessary, first freeze architecture/control, seeds, data and budget.
Use separate output paths and preserve negative results. Restore every runtime
replacement on exceptions; do not edit vendor code, old checkpoints, or old results.
