# Source anchors

## Paper

- Frozen planning reference: `https://arxiv.org/html/2410.12261v3`.
- HTML Table 2: CalIt2 Affiliated-F1 **0.835**, AUC-ROC **0.838**.
  The pinned official repository's `docs/experiment.png` was also read as an
  image and confirms the same CalIt2 values. The pre-training references did not change.
- HTML Table 4 / Appendix A.3: CalIt2 2 variables, 5,040 total rows,
  2,520 test rows, anomaly rate 4.09%; Python 3.8/A800 and initial batch 32.

The repository image has additional dataset rows compared with the arXiv v3 main
table. This experiment uses the common CalIt2 row, not a cross-version dataset-count claim.

## Code and data

- Author repository: `https://github.com/decisionintelligence/CATCH`.
- Pinned checkout: `3647c69be5eb56649b072596cf89098e689e20c3`.
- CATCH README identifies TAB as the study's evaluation framework/data source:
  `https://github.com/decisionintelligence/TAB`.
- Author TAB archive identifier: `1V5BAHWBKU8uih3hE1R7WdF6_crZlIbQT`.
- Selected entries:
  `dataset/anomaly_detect/data/CalIt2.csv`,
  `dataset/anomaly_detect/DETECT_META.csv`.
- Exact URL/ranges/ZIP CRC: `DOWNLOAD.json`.
- Parsed source row: `DETECT_META.csv`, CalIt2 entry, train/test 2520/2520.
  Shape, split and label prevalence agree with the published dataset statistics.
  A historical paper-era CSV checksum was not available; no bit-identical
  paper-era data-file claim is made.

All relevant source and selected data file hashes are in `results/MANIFEST.json`.
