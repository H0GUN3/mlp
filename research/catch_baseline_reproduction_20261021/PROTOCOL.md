# One complete CATCH baseline evaluation unit

## Scope fixed before training

Use **CalIt2**, the smallest complete real dataset by total length in CATCH Table 4,
to check the original implementation and released evaluation recipe. Do not select
a dataset after seeing its result. Expected shape: 5,040 rows, 2 observed variables;
the official metadata must give a 2,520-row training prefix and 2,520-row test suffix.
The original SMD efficiency results remain a separate experiment.

Retrieve only CalIt2.csv and DETECT_META.csv from the authors' TAB data archive,
which CATCH's README endorses as its evaluation framework/data source.
HTTP range requests must transfer at most 8 MiB; do not download the 2 GB bundle.
Verify dataset shape, split, labels, source URL, ZIP CRC and file hashes.

## Sources and explicit differences

- Paper: https://arxiv.org/html/2410.12261v3, Tables 2/4 and Appendix A.
- Pinned source: CATCH `3647c69be5eb56649b072596cf89098e689e20c3`.
- Released recipes: `scripts/multivariate_detection/detect_{score,label}/CalIt2_script/CATCH.sh`.
- Released strategy: `evaluation/strategy/anomaly_detect.py`.
- Reuse the existing experiment-local Python/PyTorch environment and RTX A6000.
  Do not represent this as the paper's Python 3.8/A800 environment.

The paper says initial batch size 32; the dataset-specific released recipes use
128. Use the released recipes unchanged as the primary reproducible specification,
and disclose this conflict. Do not silently claim both conditions matched.
No batch-size sweep or post-result hyperparameter search.

## Two primary metrics need two original configurations

The released score and label recipes have different architectures, training lengths,
and loss/threshold settings. Run each once, seed 2021, with its own best validation
checkpoint; do not pretend both published metrics come from our one prior checkpoint.

Call the original `detect_fit` and corresponding `detect_score`/`detect_label`.
Match the strategy: seed once before constructing/training; do not reseed between
training and inference. Reset the parsed source DataFrame index, split by metadata,
and pass original training labels as the unused second fit argument.

Use the source's own train/validation split, scaler, optimizer and early stopping.
No inference optimization, fusion, or parameter changes in this verification.
The official evaluator **zero-pads** an incomplete returned test tail; retain that
rule instead of our earlier prefix-only efficiency evaluation.

For labels, preserve the source threshold from combined train/test score
distributions and the released anomaly ratio 3. Do not substitute validation p99,
and do not use ground-truth test labels to tune a threshold.

## Reference and judgement

- Published CalIt2 AUROC: **0.838**.
- Published CalIt2 Affiliated-F1: **0.835**.

The paper gives three decimal places, not an uncertainty interval. Report exact
observed values and percentage-point gaps. Call it a *displayed-value match* only
if rounding to three decimals matches the reference. Do not invent a broad
success tolerance or call one run statistical equivalence.

Separate runnable official-protocol verification, published-value agreement, and
independent-seed stability. A metric gap is preserved, not tuned away.
If conditions cannot be verified, report the limitation before claiming reproduction.

## Bounds and evidence

Two original training runs maximum, one per released metric recipe, serially on
an idle GPU. At most 15 minutes per run; stop on OOM/nonfinite results rather than
silently altering batches, epochs or data. Preserve successful checkpoints so
future work does not retrain them. Keep original files/results untouched.

Record raw outputs, full/prefix metrics, padding count and tail labels, config,
seed/RNG policy, weights/source/data hashes, durations and allocated GPU peaks.
Use a focused local test for the adapter and independent saved-output verification.
Do not expand to all SMD, external models, compiler baselines or method changes.
