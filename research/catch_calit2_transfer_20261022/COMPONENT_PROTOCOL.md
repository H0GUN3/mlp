# Bounded score-component audit

## Decision before component results

The saved label output has raw F1 0.16149 and a test-oracle threshold ceiling
0.17677. This does not support substantial point-F1 improvement by threshold alone.
AUROC cannot improve by changing a threshold.

Normal window mean score correlates with window variance (~0.95), but actual
false-positive points have *lower* median window variance (0.907) than true
negatives (0.980). This does not establish scale as the false-positive cause.
Do not implement variance normalization on the strength of the mean correlation.

Instead, make one diagnostic pass per original checkpoint, capturing the original
temporal and frequency losses. No retraining or new neural architecture.
Reconstruct the combined score and original label predictions exactly enough to
pass the fixed replay criteria before evaluating any component.

## Fixed ablations

Report all three scores, without choosing a favorable coefficient:

1. Original: temporal + original_lambda * frequency.
2. Temporal only.
3. Original_lambda * frequency only.

Keep every other source condition. In label mode, compute each threshold by the
unchanged ratio-3 percentile of its own captured train/test score distribution,
not from test labels. Keep official zero padding. In score mode use no threshold.
Do not optimize any weight, ratio, patch size or subset.

For a possible joint gain:
- score mode: AUROC/AUPRC do not fall by >1e-6 and at least one rises by >1e-6;
- label mode: AUROC/AUPRC/raw F1/Affiliated-F1 do not fall by >1e-6 and at least
  one of the two F1 metrics rises by >1e-6.

Report precision/recall and all adverse changes as well. A gain in only one metric
is a tradeoff, not unconditional higher quality.

This is an exploratory, predeclared component ablation following error analysis
on the same dataset. It is not independent confirmation, a new learned method,
or a reason to attribute accuracy gains to affine composition.
Even a favorable result requires separate confirmation before deployment claims.
Stop after these two component alternatives; no further candidate search.
