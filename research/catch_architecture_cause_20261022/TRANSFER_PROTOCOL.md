# SMD frozen transfer — after CalIt2, before SMD candidate outputs

CalIt2 consensus improves AUROC/AUPRC in all three score-recipe draws, but costs
many more windows. In the label recipe it improves ranking but worsens both F1
metrics. Exact isolation has negligible/inconsistent incremental gains.

Transfer **only unchanged physical-point consensus** to the existing
SMD/machine-1-1 checkpoint. Do not transfer a threshold or tune anything.
Use native full-window scores with the checkpoint's own lambda, window192,
stride-one contexts, geometric averaging, and native batch size64.
Score the same first28416 points as the previous SMD evidence. The native tail63
is excluded from both arms; do not add candidate-only tail coverage.

Use seed0 (previous SMD baseline) and seeds2022/2023, paired between native and
dense passes. No new training, dataset or parameter adjustment.
Require native seed0 scores to match the stored device-0 scores and reconstruct
consensus independently from saved window scores. Report AUROC/AP, all paired
deltas, original-rule joint gain and computation/memory. Include same-context
reuse-only extraction as a control without extra neural calls.

This is one existing dataset unit with fixed existing weights, not replication
across all SMD machines. Results may refute transfer. Do not broaden or tune after
an unfavorable result. Runtime budget: 10 minutes for three dense passes plus
native controls; stop and report if the measured run exceeds that bounded budget.
