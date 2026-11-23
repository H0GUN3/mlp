# Primary foundations and scope limits

- CATCH frozen source commit: `3647c69be5eb56649b072596cf89098e689e20c3`,
  in `../catch_efficiency_20261020/vendor/CATCH`.
  Paper: `https://arxiv.org/html/2410.12261v3`.
  Native code and existing saved outputs are the primary implementation evidence.
- RevIN, ICLR 2022:
  `https://openreview.net/pdf?id=cGDAkQo1C0p`.
  Input normalization and output statistic restoration target distribution shift.
  This does not establish that every statistical shift should be ignored in
  anomaly detection, or that this is our observed error cause.
  Current OpenReview fetch encountered a verification wall. The algebraic claim
  here is supported directly by the inspected CATCH `RevIN.py` and model probes;
  no claim is made to have newly read the full RevIN paper in this trial.
- Non-stationary Transformers, NeurIPS 2022:
  `https://proceedings.neurips.cc/paper_files/paper/2022/hash/4054556fcaa934b0bf76da52cf4f92cb-Abstract-Conference.html`.
  Over-stationarization and lost distribution information are known issues in
  forecasting. Do not claim the general observation as new, or directly transfer
  the paper's forecasting gains to anomaly detection.
  The primary proceedings abstract was fetched and inspected in this task.
- PyTorch attention mask semantics:
  `https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html`.
  Boolean-disallowed positions receive negative-infinity bias in the reference
  formulation. This is a semantic reference, not evidence of CATCH accuracy gain.
- Integrated Gradients / attribution foundations, ICML 2017:
  `https://proceedings.mlr.press/v70/sundararajan17a.html`.
  Gradient-times-input and completeness are prior ideas. Any Fourier-loss
  attribution derivation here must be identified as an application, not a new theorem.
  The proceedings abstract was inspected, not a full-paper review. The specific
  Euler identity and counterexample are independently derived/tested locally;
  this paper is related attribution context, not evidence for those exact formulas.

Only primary sources support technical claims. Mathematical derivations and
measured effects will also have executable artifacts. New papers surfaced during
search are not automatically read or treated as relevant evidence.
