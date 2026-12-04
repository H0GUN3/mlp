# TSB-AD 소스 사본 안내

- 출처: TSB-AD (Liu & Paparrizos, NeurIPS 2024 Datasets and Benchmarks), https://github.com/TheDatumOrg/TSB-AD
- 커밋: `303dffbfc11612995b17b06633f8c9d0ea0e38e5`
- 라이선스: Apache License 2.0. 원문은 같은 폴더의 [LICENSE](LICENSE)에 있어요(상류 저장소의 LICENSE 사본).
- 원본 위치: `basic_metrics.py` = `TSB_AD/evaluation/basic_metrics.py`, `slidingWindows.py` = `TSB_AD/utils/slidingWindows.py`,
  `Run_Detector_M.py` = `benchmark_exp/Run_Detector_M.py`, `metrics.py` = `TSB_AD/evaluation/metrics.py`(`.basic_metrics`를 가져오는 같은 패키지 파일).
- 우리가 바꾼 점: `slidingWindows_npacf.py`만 `slidingWindows.py`에서 statsmodels `acf` 호출을 같은 정의의 numpy 구현으로 바꾸고 쓰지 않는 `plot_acf` import를 뺀 파생 파일이에요(파일 머리말에 명시). 나머지 파일은 수정하지 않았어요.
