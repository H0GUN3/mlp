# Scope of prior ideas

- CATCH fixed source commit `3647c69be5eb56649b072596cf89098e689e20c3` and
  the existing original checkpoints are the implementation reference.
  Prior architecture and score-flow evidence:
  `../catch_architecture_cause_20261022/RESEARCH_EVIDENCE_SUMMARY.md`.
- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*,
  `https://arxiv.org/abs/1503.02531` (2015).
  The primary abstract was inspected. Compressing expensive models/ensembles
  into a lighter student is established prior work.
  A continuous reconstruction-output student here would be a task-specific
  application of function approximation/distillation, not proof of a new method.

No new novelty claim is made from a small decoder, linear regression, low-rank
factorization or eliminating unused inference work alone. Accuracy, numerical
fidelity, efficiency, applicability and research novelty are separate verdicts.
