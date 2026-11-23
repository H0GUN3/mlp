# CATCH: one full published evaluation unit

This checks the authors' released **CalIt2** recipes, not the old single-server
SMD efficiency experiment. Read `PROTOCOL.md` before interpreting any result.

The authors' score and label scripts have different settings and train separate
models. AUROC and Affiliated-F1 therefore have separate checkpoints and receipts.
The paper's generic batch-size statement and the released recipe differ; the
original experiment-local environment also differs from the paper's environment.
Neither difference is concealed.

## Data and commands

`fetch_unit.py` requests only the needed ZIP ranges from the authors' public TAB
archive. The complete 1,990,510,896-byte archive is not downloaded.
Only `CalIt2.csv` and `DETECT_META.csv` are extracted; ZIP CRCs and selected-file
hashes provide retrieval evidence. No full-archive checksum is claimed.

```sh
PY=../catch_efficiency_20261020/environment/bin/python
"$PY" -B -m unittest test_fetch -v
"$PY" -u -B fetch_unit.py
pyright --project pyrightconfig.json
"$PY" -B -m unittest test_protocol -v
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2021
"$PY" -u -B reproduce.py prepare
timeout 900 "$PY" -u -B reproduce.py score
timeout 900 "$PY" -u -B reproduce.py label
"$PY" -u -B verify.py
```

Commands refuse existing retrieval/training results. Preserve a failed attempt;
do not overwrite its record or rerun a completed training. Successful weights and
post-training RNG states are saved before detection, even if evaluation later fails.

## Evaluation details

- Source reader; metadata split 2,520 train / 2,520 test; two observed variables.
- Source `fix_random_seed()` once before model construction; seed 2021.
- Original fitting, validation selection and original score/label inference.
- No affine fusion, fold change or GPU-allocation optimization here.
- Source-compatible zero padding: 2,496 returned values + 24 zeros.
- Label recipe uses ratio 3 and the original combined train/test score threshold.
  It is not our earlier validation-p99 evaluation.
- The two published reference values are fixed before training, not selected
  from whichever metric or dataset happens to look favorable.

## Evidence

- `DOWNLOAD.json`: archive ranges, transfer count, entry sizes and CRCs.
- `results/MANIFEST.json`: input/source/config fingerprints and exact scope.
- `results/{score,label}/TRAIN.json` and `checkpoint.pt`: preserved training.
- `results/{score,label}/OUTPUTS.npz` and `RESULT.json`: native/padded results.
- `results/VERIFY.json`: independent evaluation of saved outputs and integrity.
- `SCORE.log`, `LABEL.log`: native training/inference logs.

`SAVED_OUTPUT_VERIFICATION_PASS` only means the saved experiment was verified.
It does **not** mean the published number matched. Read the separate
`displayed_value_match` and `gap_percentage_points` fields. A single training per
recipe is not an independent-seed stability study or a statistical equivalence test.

The measured comparison and scope judgement are in `REPORT.md`; the final
evidence summary is `FINAL_CHECK.json`. Source targets/settings were also checked
directly from the raw CSV and saved model configuration in `results/SOURCE_ALIGNMENT.json`.
