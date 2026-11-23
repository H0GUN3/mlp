# Diagnostic decision

`DIAGNOSIS.json`: original native replay exact; auxiliary-work removal exact on
the canonical full label call. Two focused runtime tests and Pyright passed.

- Original batch GPU time: 27.795ms without module hooks, 28.737ms with hooks.
  The two reconstruction heads account for median76.33% of instrumented GPU time.
  They are a demonstrated cost target, not only a parameter-count target.
- Removing unused auxiliary work gives27.507ms uninstrumented. Ranges overlap:
  do not claim a robust whole-model speedup from this small difference.
- In sampled activation covariance, 95% energy takes71–90 directions in hidden
  reconstruction activations;99% takes161–188, out of at most255 possible
  centered sample directions. This is NOT proof that11776-dimensional learned
  weights are globally rank90.
- A linear latent→teacher-output diagnostic fit has validation MSE .002926
  against .095731 for a mean-only predictor (3.06% of that baseline error).
  A compact approximation is plausible, but neither exact output nor detector
  preservation follows from this fit.
- Natural-context score SD median .159235 becomes .127847 when per-position
  reference statistics are fixed. The residual variation is substantial.
  Same-window circular reindexing with fixed statistics still has SD .107143,
  versus RNG SD .001892. Normalization is not the only route for sensitivity.
  These interventions are not additive causal percentages and do not isolate
  the decoder from Fourier phase/boundary effects.

Decision: retain the frozen frequency/channel backbone and test one direct
temporal decoder replacing expansion, separate real/imaginary heads, iFFT and
ircom. Use a simple linear map as the necessary small-model control.
This preserves the useful frequency/channel processing while targeting measured
cost. Whether approximation preserves anomaly scores must be measured.

Accounting clarification: `new_training_runs=0` in the diagnostic receipt means
zero neural training runs. One ridge-regression feasibility fit was performed
on256 training examples and evaluated on256 validation examples. It is not a
trained candidate detector or an independent dataset experiment.
