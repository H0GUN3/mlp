# CATCH 구조 원인 진단과 고정 가중치 시험

- `RESEARCH_EVIDENCE_SUMMARY.md`: 원논문의 우위·장단점, 우리가 확인한 문제·결과, 미확인 사항 종합.
- `CONCRETE_ARCHITECTURE.md`: 실제 Transformer/잔차 MLP 차원, 파라미터 분해와 경량화 단서.
- `ARCHITECTURE_COUNTS.json`: 기존 모델·행렬 합성 모델의 파라미터 산술 검산.
- `MODEL_COMPARISON.md`: 원본·계산 최적화·V0의 구조 도식과 핵심 차이.
- **V0**: 이번 문맥 평균 모델의 이름. 구성·기존 최적화 포함 여부는 `V0.md`.
- `V0_DIAGNOSIS.md`: 2026-10-23 비용 증가와 사건별 탐지 저하 원인 분석.
- `REPORT.md`: 결론, 전 흐름 판정, 품질·비용·한계.
- `PLAN.md`: 전체 흐름·경쟁 가설·범위.
- `EVIDENCE.md`: 관찰, 수학적 반례, 실제 가중치 대조와 판정.
- `ARCHITECTURE.md`: 시험한 물리 시점별 문맥 평균(C)과 정확 채널 차단(I).
- `TRIAL_PROTOCOL.md`, `TRANSFER_PROTOCOL.md`: 후보 결과를 보기 전 고정한 시험.
- `SOURCES.md`: 기존 연구와 직접 확인 범위.
- `MATH_PROBES.json`, `CACHED_DIAGNOSTICS.json`, `MODEL_PROBES_*.json`:
  원인 진단 원시 결과.
- `trials/{score,label}/`: 3개 난수 상태의 원시 창 점수·결정·지표·시간.
- `TRIAL_VERIFY.json`: 독립 scatter 합산으로 48개 variant-draw 검산.
- `transfer/`: 기존 SMD machine-1-1 무조정 이전 시험.
- `TRANSFER_VERIFY.json`: 저장된 SMD 원시 점수와 이전 결과 검산.

원본/vendor/체크포인트/앞선 결과를 수정하지 않았다. 새 학습은 없다.
모든 실행은 기존 개인 환경과 GPU1에서 수행했다.

## 재실행

검사만:

```sh
pyright --project pyrightconfig.json
../catch_efficiency_20261020/environment/bin/python -B -m unittest test_architecture test_cached -v
```

실험 스크립트는 기존 출력이 있으면 중단한다. 원시 결과를 지우고 실행하지
말고 별도 복사 폴더에서 출력 경로를 분리해야 한다.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../catch_efficiency_20261020/environment/bin/python
$PY -B math_probes.py
$PY -B cached_diagnostics.py
$PY -B model_probes.py
$PY -B trial.py
$PY -B verify_trials.py
$PY -B transfer.py
```

`architecture.py`는 평가 전용 연구 구현이다. exact-mask 변경은 학습 모드를
거부하며, native label과 같은 transductive 교정·offline 창 입력을 사용한다.
실시간 경보 시스템이나 새 학습용 모델로 배포한 것이 아니다.
