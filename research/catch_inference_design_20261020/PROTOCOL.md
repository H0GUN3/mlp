# Evidence before inference redesign

User goal: preserve detection quality while reducing the computation required
by the full inference procedure. Published task, dataset, metrics and cost
comparisons must be examined before selecting a design.

This stage performs a literature/evaluation audit and a bounded stage profile.
It does not train models, download new datasets, or implement a new detector.
The completed `catch_efficiency_20261020` experiment is read-only.

## Bounded profile

- Reuse its pinned source, exact checkpoint, SMD machine-1-1 test series, seed 0,
  preprocessing, and GPU-allocation-only control.
- One excluded warm-up, two uninstrumented reference passes, and two profiled
  passes. No tuning or additional dataset.
- Observe model forward, mask generation, channel-fusion module, real/imaginary
  reconstruction heads, auxiliary loss and frequency scoring with CUDA events.
- Auxiliary loss is nested inside channel fusion; do not add nested timings twice.
- Count parameters and record shapes without changing weights.
- Verify profile instrumentation against saved scores and fixed-threshold
  predictions; record measurement overhead.
- Use observations to select a bottleneck. Do not assume FFT or overlap aggregation
  dominates simply because its implementation can be improved.

## Decision boundary

An efficiency proposal must specify which computations are eliminated, shared,
or reparameterized; its validity conditions; and an optimized comparator.
Known GPU-placement fixes, discarded auxiliary losses, and FFT linearity are
controls/reused techniques, not automatically new research contributions.
Record quality and cost together. Do not merge incompatible published metrics,
subsets, hardware, or timing scopes into one ranking.
