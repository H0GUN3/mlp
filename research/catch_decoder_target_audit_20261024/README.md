# CATCH 목표 대조 및 전체 추론 측정

결론과 표: `REPORT.md`. 기존 근거의 의미 정정: `EVIDENCE_CORRECTIONS.md`.
기존 연구 폴더·프로토콜·체크포인트·결과는 변경하지 않았다.

## 파일

- `PROTOCOL.md`: 새 결과를 보기 전에 고정한 조건.
- `target_audit.py`: 같은 h 검증, 원입력 목표 적합, 전체 source API 측정.
- `analyze_targets.py`: 같은 시험 h의 MSE/순위/분리 및 원시 검산.
- `PREPARE.json`, `raw.pt`, `TARGETS.npz`: 새 선형 목표 대조.
- `benchmark/`: 원본·합성·교사 선형·교사 비선형·원입력 선형 결과.
- `teacher_test/`, `diagnostics/`: 같은 시험 표현과 점수/오차 자료.
- `ANALYSIS.json`, `VERIFY.json`: 집계,15조건 검산,12점수 재구성,73파일 보존.

## 실행에 사용한 명령

```sh
pyright --project pyrightconfig.json
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../catch_efficiency_20261020/environment/bin/python
$PY -B -m unittest test_audit -v
$PY -B target_audit.py prepare
$PY -B target_audit.py benchmark original affine linear residual raw
$PY -B analyze_targets.py
```

이미 있는 실험 파일은 덮어쓰지 않도록 막는다. 새 실행이 필요하면 같은
research 부모 아래의 별도 폴더에서 실행하고 원본 자료를 삭제하지 않는다.
현재 명령은 GPU1을 사용했으며 다른 프로세스를 중지하지 않았다.
`raw`는 원입력 목표이고, 다른 설정이나 새로운 데이터가 아니다.

전체 API 시간은 모델/학습 loader가 준비된 상태의 예측 호출이며 적재·학습
비용은 제외한다. 일반화 시험이나 V0 추가 시험은 수행하지 않았다.
