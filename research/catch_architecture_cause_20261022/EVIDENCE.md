# Working evidence and claim boundaries

## Source observations

- `CATCH_model.py`: input is instance-normalized; FFT patches enter a stochastic
  channel mask and channel transformer; separate real/imaginary heads reconstruct;
  a learned `ircom` mixes real/imaginary iFFT outputs; input statistics are restored.
- `RevIN.py`: mean and standard deviation are taken from the current input window.
  Exact per-channel additive-shift equivariance follows in real arithmetic, with
  paired random masks. Relevance to short natural anomalies is not yet established.
- `channel_mask.py`: the generator starts at zero weights, hence p=0.5. Its two
  Gumbel logits are log(p/(1-p)) and the negative of that value. The effective
  sampling probability is p²/(p²+(1-p)²). This can be a free-weight
  reparameterization; do not call it an accuracy defect without evidence.
- `cross_channel_Transformer.py`: blocked attention uses -log(1e10) before division
  by sqrt(head_dim), not negative infinity. Blocked channels therefore retain
  finite attention mass. Actual mass and relevance remain to be measured.
- `fre_rec_loss.py`: full FFT, complex modulus MAE, module-first averaging.
  Patch loss becomes one scalar per channel, is broadcast uniformly over the patch,
  then averaged with a denominator counting nonzero contributions.
- `CATCH.py:detect_label`: already evaluates all sliding test windows for threshold
  calibration, then performs a separate nonoverlapping pass for final output.
  The saved component audit contains this dense sliding test output.

## Claims to keep separate

| Claim | Current status |
|---|---|
| Large affine inference redundancy | Supported by prior paired experiments; not an accuracy mechanism |
| Whole-window additive shifts can be invisible to residual scores | Algebraic prediction; natural-error relevance unresolved |
| Binary masks strictly isolate excluded channels in this implementation | Contradicted by finite pre-scaled mask bias; effect magnitude unresolved |
| Scalar spectral patch loss uniquely localizes residual position | False in general; score-flow impact on natural errors unresolved |
| Dense test-context evidence is discarded by label final-output path | Source-supported; improvement from reusing it unresolved |
| Threshold changes alone substantially repair current point ranking | Not supported by prior oracle/component diagnostics |

A code discrepancy, synthetic counterexample, or literature limitation alone does
not identify the cause of a natural detection failure. Each intervention must
match its predicted mechanism and report newly damaged cases as well as repairs.

## Completed mathematical and cached diagnostics

`MATH_PROBES.json`, two alignment tests and Pyright passed (exit 0).

- Spectral Euler attribution `e * Re(IFFT(FFT(e)/abs(FFT(e))))` sums to
  mean absolute FFT loss (error <9e-16); negative point contributions exist.
  Conservation is not stability: a constant length-32 residual has uniform
  nonnegative budget allocation, but adding 1e-7 to one point concentrates
  essentially the entire budget there (peak 32.0000032 instead of 1).
  **Reject this naive phase-normalized allocation as the architecture candidate.**
- Source spectral broadcast maps one impulse to 63 positive points for patch 32.
  Exact-zero background gives 129 NaNs; a tiny nonzero background changes the
  rectangular response to a triangular one. Actual zero-loss prevalence is
  still needed before calling the denominator a cause of natural failures.
- A two-channel attention toy at head dimension 32 assigns 1.678% mass to the
  blocked channel; exact masking assigns zero. Natural magnitude is not inferred
  from this zero-logit toy.
- CalIt2's 13 events last 2–11 points, not the 192 points needed for the exact
  full-window shift invariance. This rejects that identity as a sufficient
  explanation of the observed events.
- Frequency removal changes only five decisions, removing three and adding two
  false positives. Only 25/74 false positives lie within 31 points of an anomaly.
  Spectral spreading cannot be asserted to explain most false alarms.
- Same physical nonoverlap windows from the dense pass differ from the final
  pass by MAE .00558 (max .06044), changing five decisions. Dense between-context
  standard deviations are much larger (FN median .3661, FP .7842), but this
  comparison still confounds random draws and batch execution.
- Cached FN scores tend to be below their context mean; FP scores above it.
  This is descriptive support for a controlled context test, not a performance
  result for averaging. No consensus candidate metrics have been inspected.

The independent mathematical review was analytic only. Executable main-agent
probes above verify the identities and counterexamples; neither is evidence of a
new theorem or a trained-model accuracy gain.

## Frozen-model probes (both original checkpoints, exit 0)

`MODEL_PROBES_score.json` and `MODEL_PROBES_label.json` reproduce original native
scores exactly, including label decisions, before the controlled probes.

- At 32 fixed training-only physical points, four contexts and three paired RNG
  draws, context variation exceeds random-mask variation at every point.
  Median ratios are 252.6 (score) and 57.3 (label). Median across-context SDs
  are .2587/.1567 versus same-context RNG SDs .00114/.00266.
  This establishes a substantial context-selection sensitivity independently
  of test labels. It does not establish that averaging improves discrimination.
- Natural blocked-channel attention mass averages .01258/.01766 conditional on
  a blocked row; maxima .03956/.05904. Exact isolation is genuinely violated,
  not only in a synthetic toy. The detection consequence requires intervention.
- All observed off-diagonal effective mask probabilities remain between .1/.9;
  their means are approximately .5. This does not prove failed learning or that
  deterministic masks are preferable.
- For length-1 and length-11 unit perturbations, residual norm ratios are
  .941/.859 (score), .984/.946 (label). Short-event copying is not supported as
  the dominant mechanism of these controlled perturbations. Whole-window
  shifts are invisible to float32 tolerance, as predicted.
- Zero spectral patch losses: 0/192576 (score), 0/175168 (label) in controlled
  training probes. The synthetic zero-denominator problem is not an established
  cause of current natural failures; no denominator redesign is selected.

Selected scope: test physical-point consensus and exact channel isolation.
The former addresses demonstrated context sensitivity/discarded evidence; the
latter repairs a demonstrated isolation contract. Neither is called an accuracy
improvement until the prospective paired comparison is finished.

## Remaining flow checks and scope verdict

- Both recipes use the full complex FFT and patch coverage spans all 192
  frequency bins. No missing spectral band is identified in these configurations.
  Real/imaginary heads plus learned `ircom` are not constrained to a conventional
  inverse-transform decoder, but both real and imaginary inverse outputs are
  consumed. A mismatch to a textbook inverse alone is not evidence of failure.
- The auxiliary spectral training target is the input transformed by the same
  saved RevIN statistics, not an unnormalized target paired with normalized
  output. A simple normalization-unit mismatch is therefore not supported.
- The compressed channel representation and very large residual head create a
  plausible capacity/optimization tradeoff. Size alone cannot establish either
  anomaly copying or underfitting; the short-perturbation probes do not support
  copying as the dominant tested mechanism. No speculative capacity sweep follows.
- Source mask updates use accumulated/previous gradients before the current
  backward call. This is observed optimizer scheduling, not proof that the mask
  failed or the cause of detection errors. The near-.5 probabilities alone do
  not justify a new training program.
- Fundamental **scoped** defects are finite mask leakage (isolation contract)
  and context-dependent point scoring with a single selected output context.
  These are not yet a complete explanation of aggregate accuracy. H1/H3 have
  mathematical failure cases but insufficient natural-error correspondence;
  H5 is an evaluation/threshold limitation rather than a representation repair.
