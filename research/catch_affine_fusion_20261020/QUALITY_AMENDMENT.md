# User-selected quality-preservation track

The original score-equivalence gate failed on 139/28,416 points. That gate,
`PROTOCOL.md`, `results/FAILURE.json`, and the failed score array remain unchanged.
The saved failure nevertheless produced identical threshold decisions and
raw/Affiliated F1; AUROC/AUPRC differences were within 1e-6.

After this result, the user explicitly selected **경보·지표 보존**:
keep the numerical failure visible and evaluate efficiency under diagnostic-quality
preservation. This is a disclosed change in the primary acceptance criterion,
not a retroactive PASS of the original numerical test.

## Fixed criteria for this separate track

- Same source, model transformation, checkpoint, data, seed and fixed threshold.
- Shape and finite scores required.
- Zero binary decision mismatches; identical raw precision/recall/F1 and
  Affiliated-F1 from identical predicted intervals.
- AUROC/AUPRC differences <=1e-6.
- Still execute the original `rtol=1e-5, atol=1e-6` test and record PASS/FAIL.
  Numerical failure is not hidden or relabeled.
- No retraining, new calibration, code change to the transformation, or new data.

Reuse the three completed reference timings and scores. Reconstruct the same
fused weights, measure three warmed full candidate passes, then reload and measure
one warmed reference control. Record composition cost and the reference drift.
Use `quality_results/`; never overwrite the first attempt.

The helper's output directory and gate are temporarily redirected in this track.
Its original numerical gate is called and logged inside the new quality gate.
The original helper functions and files are not edited, and runtime bindings are
restored on normal and exceptional exits.

An accepted result must be named **quality-preserving with numerical differences**,
not numerically equivalent. Standard-compiler, cross-dataset and novelty claims
remain outside this verification.
