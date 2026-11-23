# Architecture figure

## Caption

**CATCH reconstruction-path replacement.** One retained, frozen CATCH encoder
normalizes each window with RevIN, applies full FFT and frequency patches, then
uses a channel mask and Channel Transformer. Attention operates across channels
within each frequency patch, not across time. In the CalIt2 example
(`L = 192`, `C = 2`), 23 patches × 4 features yield 92 features per channel.
The deployed replacement is a shared linear temporal decoder, followed by
inverse RevIN with the same window mean/std and the original temporal plus
frequency anomaly scoring, which uses both input `X` and the reconstruction.
Its output is a length-`L` score vector.
Training-only branches reuse the same `h` for frozen teacher reconstruction and
ridge fitting against normalized teacher time output `y_T`. Only fitted `W,b`
are transferred to the deployed decoder. Fitting uses the training split without
anomaly labels. The target control substitutes normalized input for `y_T` while
keeping the same features and decoder.

## Artifacts and rendering

- `architecture.svg`: editable text and vector geometry; 1880 × 1000 viewBox.
  A figure-local semantic palette, shared type styles, and an 8-unit layout grid
  are embedded in the SVG; no external assets or dependencies are referenced.
- `architecture.png`: **3760 × 2000**, rendered directly from the final SVG at
  2× scale using installed **librsvg 2.52.5 / Cairo 1.16.0**, via Python GI.
  Typeface: installed DejaVu Sans. No packages were installed.

## Checks

- Scoring-input clarification: replaced only the scoring box's bottom label
  with “uses X + reconstruction” on two legible lines. Re-rendered PNG once
  and inspected that label. SVG comparison confirms every other element and
  path is unchanged; PNG pixel differences are confined to the label area.
- Opened and visually inspected the actual final PNG: legible English labels,
  no clipping or text/connector overlap, and distinct blue encoder, teal linear
  head, and orange teacher/fitting blocks on white.
- Checked all **13 architecture connectors** and both legend samples. The
  inference chain is solid; feature/target transfer and fitted-weight loading
  are dashed and orthogonal. The training fork visibly starts at `h`.
- Exactly one encoder; encoder and teacher are frozen. Teacher stages include
  per-patch 4 → 512 expansion, real/imag projections, two residual MLP heads,
  iFFT, and learned real/imag fusion. No teacher decoder lies on the deployed
  path; there is no STFT, student encoder, statistics wire, or gradient arrow.
- Ridge receives `h` and normalized `y_T`; its sole output is `W,b` to the shared
  decoder, never to inverse RevIN or the encoder.
- Verified SVG XML and unique IDs, connector source/target metadata, English-only
  labels, PNG dimensions, and example arithmetic:
  `23 × 4 = 92`; `192 × 92 + 192 = 17,856`;
  `36,364 + 17,856 = 54,220`. Scores have length `L = 192`, not `C = 2`.

Verification is against the supplied scientific contract, not an independent
model-code audit. Manuscript and experiments were neither changed nor run.
