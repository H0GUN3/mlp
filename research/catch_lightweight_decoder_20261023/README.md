# CATCH 단일 경량 복원기 시험

현재 연구의 문제·방법·비교·기여·원고용 요약은 `RESEARCH_SYNTHESIS.md`.
범위는 CATCH의 특정 설정에 대한 추론 효율화 사례이며, 다중 데이터 검증을
현재 정리의 자동 필수 조건으로 두지 않는다.

실행 결과는 `REPORT.md`, 변화 크기·세 난수 전체·연구적 해석은
`METRIC_INTERPRETATION.md`에 정리했다. 원본 모델과 이전 실험은 변경하지 않았다.
V0 이름은 이전의 문맥 평균 구조를 계속 가리킨다.

## 산출물

- `PLAN.md`, `CANDIDATE_PROTOCOL.md`: 진단 및 후보 시험의 사전 조건.
- `DIAGNOSIS.json`: GPU 모듈 시간, 활성 공분산, 정규화/위치 대조.
- `DIAGNOSTIC_INTERPRETATION.md`: 진단에서 허용되는 결론과 다음 선택.
- `training/`: 라벨 없는 교사 자료, 선형/작은 잔차 학생 가중치와 검증 기록.
- `benchmark/`: 원본·보조 계산 생략·행렬 합성·선형·잔차 모델의 원시 결과.
- `VERIFY.json`: 30개 결과조합 독립 집계·지표 검산, 작은 가중치 재적재 검사.
- `runtime.py`: 원본 attention 의미를 유지하는 평가 전용 보조 계산 생략.
- `decoder.py`: 동결 backbone과 단일 시간 복원기.
- `SOURCES.md`, `EXECUTION_NOTES.md`: 선행 아이디어 및 실행 오류/복구 기록.

## 확인 명령

```sh
pyright --project pyrightconfig.json
../catch_efficiency_20261020/environment/bin/python -B -m unittest test_runtime test_decoder -v
```

실험은 기존 결과를 덮어쓰지 않도록 막는다. 아래를 재실행하려면 원본 결과를
삭제하지 말고 같은 research 부모 아래의 별도 작업 폴더와 출력 경로를 사용한다.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../catch_efficiency_20261020/environment/bin/python
$PY -B diagnose.py
$PY -B cache_teacher.py
$PY -B fit_decoders.py
$PY -B evaluate.py original no_aux affine linear residual
$PY -B verify_experiment.py
```

어떤 arm이 실패해도 완료된 arm을 다시 실행하지 않는다. `evaluate.py`에는
아직 실행하지 않은 arm만 전달할 수 있다. 검산은 모든 필요한 출력이 있어야
통과하며, 빠진 결과를 성공으로 처리하지 않는다.

경량 `DirectCATCH`는 평가 전용이다. 원본의 복소수 학습 목표·원본 학습 API를
지원한다고 주장하지 않으며, 학습 모드 호출을 거부한다.
