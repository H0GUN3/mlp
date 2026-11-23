# 방향 A 선행 연구 확인 (분산·모양 분리형 교사 없는 점수)

작성일: 2026-11-17. 수단: 웹 검색, arXiv 초록·본문 HTML, OpenAlex 레코드.
로컬 자료는 같은 폴더의 DIRECTIONS.md(A절)와 LITERATURE.md만 읽었다.
검색 엔진(DuckDuckGo·Exa 등)이 세션 중간부터 봇 차단·요청 한도에 걸렸다.
그래서 이후 검색은 arXiv API와 OpenAlex로 대신했다. 검색 범위가 좁아졌다는 점이 이 문서의 한계다.

표기
- [본문] 논문 본문(HTML)에서 해당 부분을 직접 읽었다.
- [초록] 초록 페이지나 OpenAlex 초록만 읽었다.
- [미확인] 열지 못했거나 검색 결과 제목만 봤다. 내용은 추정하지 않았다.

검사 대상 A
- 채널 창 x(길이 L)마다 두 요인을 계산한다.
  - 규모 요인: s = log Var(x).
  - 모양 요인: r = ‖(I−UUᵀ)x̃‖², 여기서 x̃=(x−μ)/σ다.
    U는 정상 학습 창의 x̃로 맞춘 PCA 기저(누적 95% 분산)다.
- 두 요인을 정상 학습 통계(중앙값/MAD)로 강건 z화한다.
  필요하면 log r을 s에 대해 잔차화한다.
- 두 z를 더하고, 시점 점수는 채널 평균으로 만든다.
- 동기: RevIN 재구성 탐지기의 오차가 σ²·(정규화 모양 잔차)라는 곱 결합이다.

---

## 1. RevIN·비정상성 정규화 계열

### 1-1. Kim et al., "Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift", ICLR 2022
- URL: https://openreview.net/forum?id=cGDAkQo1C0p. 열었지만 OpenReview 봇 확인 페이지에 막혔다. 검색 요약만 확인했다 [미확인].
- 내용(검색 요약): 예측 모델 입력을 인스턴스 정규화하고, 출력에서 통계를 되돌리는 학습 가능한 affine 방법이다.
- 판정: **DIFFERENT**. 예측 정확도를 위한 정규화다. 이상 점수의 분산·모양 곱 결합은 다루지 않는다.

### 1-2. "On the Role of Reversible Instance Normalization", arXiv 2603.11869 (2026)
- URL: https://arxiv.org/abs/2603.11869 [초록]
- 내용: 예측에서 정규화가 다루는 세 가지 분포 이동(시간·공간 입력, 조건부 출력)을 정리한다.
  ablation으로 RevIN 구성요소 일부가 불필요하거나 해롭다고 보인다.
- 판정: **DIFFERENT**. 예측 전용이고 이상 점수 분석은 초록에 없다.

### 1-3. Liu et al., "Non-stationary Transformers", NeurIPS 2022 (arXiv 2205.14415)
- URL: https://arxiv.org/abs/2205.14415 [초록]
- 내용: 정상화된 입력이 서로 구분되지 않는 attention을 만드는 문제를 "over-stationarization"이라 부른다.
  De-stationary Attention으로 제거된 통계(μ, σ)를 attention에 되돌려 넣는다.
- 판정: **PARTIAL OVERLAP(개념만)**. "정규화로 지운 통계에 정보가 있다"는 동기는 같다.
  하지만 예측 모델 내부에 통계를 다시 넣는 방식이고, 이상 점수를 규모·모양으로 분리하지 않는다.

### 1-4. Fan et al., "Dish-TS", AAAI 2023 (arXiv 2302.14829)
- URL: https://arxiv.org/abs/2302.14829 [초록]
- 내용: 예측의 분포 이동을 입력 공간 내 이동과 입력·출력 공간 사이 이동으로 나누고, 학습된 계수로 정규화한다.
- 판정: **DIFFERENT**. 예측 전용이다.

### 1-5. Ye et al., "Frequency Adaptive Normalization (FAN)", NeurIPS 2024 (arXiv 2409.20371)
- URL: https://arxiv.org/abs/2409.20371 [초록]
- 내용: 평균·분산뿐 아니라 Fourier 주성분(추세·계절)까지 인스턴스 단위로 제거하고, 예측 뒤에 복원한다.
- 판정: **DIFFERENT**. 예측 전용이다.

### 1-6. Liu et al., SAN (Slice-Adaptive Normalization), NeurIPS 2023
- OpenReview가 봇 확인 페이지에 막혔다 [미확인]. 예측용 정규화로 알려져 있으나 직접 확인하지 못했다.

### 1-7. Song et al., "Anomaly Detection in Time Series Data Using Reversible Instance Normalized Anomaly Transformer (RINAT)", Sensors 2023
- DOI: 10.3390/s23229272. OpenAlex 초록으로만 확인했다 [초록].
- 내용: Anomaly Transformer에 RevIN을 붙인 모델이다.
  초록 범위에서는 RevIN이 이상 점수에서 규모 정보를 숨기는 문제나, 분산과 모양의 분리는 보이지 않는다.
- 판정: **DIFFERENT**. RevIN을 TSAD에 쓰기만 하고, 그 결합 효과는 분석하지 않는다. 본문은 열지 않았다.

### 1-8. TSAD에서 RevIN 효과를 분석한 논문 검색 결과
- arXiv API 검색어: `ti:anomaly AND abs:"instance normalization"`, `ti:anomaly AND abs:"reversible instance normalization"`, `ti:anomaly AND abs:"z-normalization"`.
- 결과: 세 검색 모두 0건이었다.
- OpenAlex 검색 "instance normalization time series anomaly detection"에서도 RINAT 외에 관련 결과가 없었다.
  나머지 결과는 일반 서베이와 TAB 같은 벤치마크였다.
- 일반 검색 엔진은 차단돼서 검색이 불충분하다.
- 서브시퀀스 이상 탐지(행렬 프로파일 등)의 z-정규화 거리가 진폭·오프셋 이상에 둔감하다는 지적은 알려진 논점이다.
  다만 이번 세션에서는 원문을 찾아 열지 못했다 [미확인]. 리뷰어가 가장 먼저 들 수 있는 선행 논점이다.

## 2. 공정 모니터링: SPE(Q) + Hotelling T² 결합지수

### 2-1. Yue & Qin, "Reconstruction-Based Fault Identification Using a Combined Index", Ind. Eng. Chem. Res. 2001
- DOI: 10.1021/ie000141+. ACS 페이지는 403으로 막혀 OpenAlex 초록만 확인했다 [초록].
- 내용: PCA 모니터링에서 잔차 공간의 SPE와 주성분 공간의 T²를 하나의 결합지수로 묶어 탐지·식별에 쓴다.
  결합지수 φ = SPE/δ² + T²/χ²는 표준 교과서 형태로 알려져 있다.
  이 식은 초록에 없으므로 [미확인] 표시를 붙인다.
- A와 비교:
  - 같은 점: "부분공간 밖 잔차"와 "다른 성분의 크기 통계"를 각각 정상 자료 기준으로 척도를 맞춘 뒤 **더한다**.
    A의 모양 항은 SPE와 수학적으로 같은 형태다. 다만 입력이 시점 벡터가 아니라 창별 정규화 창 x̃다.
  - 다른 점: T²는 부분공간 **안** 점수의 마할라노비스 거리다. A의 규모 항은 정규화 전에 떼어 낸 창 분산이다.
    즉 A는 정규화로 제거된 통계를 독립 축으로 되살린다.
  - 다른 점: 척도 맞춤이 관리한계(δ², χ²)가 아니라 중앙값/MAD z다. 로그 변환과 잔차화도 들어간다.
- 판정: **PARTIAL OVERLAP(구조가 가장 가까움)**. 구조는 "SPE 계열 잔차 + 다른 성분 통계, 각각 척도화 후 합"으로 같다.
  "창 정규화 + 제거된 분산을 두 번째 지수로" 쓰는 점은 φ에 없다.

### 2-2. Alcala & Qin 등, "Generalization and analysis of sufficient conditions for PCA-based fault detectability and isolability", Annual Reviews in Control 2013
- DOI: 10.1016/j.arcontrol.2013.04.005. ScienceDirect는 캡차에 막혔다. 검색 요약만 확인했다 [미확인].
- 검색 요약: 결합지수와 SPE·T² 각각의 검출 가능성 조건을 비교한다.
- 판정: 2-1과 같은 계열이다. 분석 틀(어떤 고장이 어느 지수에서 검출되는가)은 A의 "곱 결합은 한 요인 이상을 억누른다"는 논증과 같은 종류다.

## 3. 단순 기준선 연구

### 3-1. Sarfraz et al., "Position: Quo Vadis, Unsupervised Time Series Anomaly Detection?", ICML 2024
- URL: https://arxiv.org/html/2405.02678v3 [본문]
- 확인한 내용:
  - PCA reconstruction error는 **시점 단위 특징 벡터**에 맞춘다.
    센서가 50개를 넘으면 상위 30개 성분, 아니면 10개를 쓴다. 단변량에서만 창 5와 성분 2를 쓴다.
  - 오차 벡터는 센서별로 median-IQR(GDN 방식)이나 평균-표준편차로 정규화한 뒤 L∞로 합친다.
    4.4절 ablation은 정규화 방식이 성능을 바꾼다고 보고한다.
  - "Sensor range deviation"은 학습 구간 [min, max]를 벗어나면 1인 규모 이탈 점수다.
- 판정: **PARTIAL OVERLAP**.
  - PCA 잔차, 강건 정규화, 규모 이탈 점수가 모두 개별 기준선으로 있다.
  - 하지만 창 단위 정규화, 창 분산 요인 분리, 두 요인의 합산은 없다.
  - 결합도 채널 간 L∞이고, 요인 간 합이 아니다.

### 3-2. Garg et al., "An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series", IEEE TNNLS 2022 (arXiv 2109.11428)
- URL: https://arxiv.org/html/2109.11428 [본문]
- 확인한 내용:
  - Gauss-S는 채널별 학습 오차에 가우시안을 맞춘다. 점수는 −log(1−Φ((Er−μ̂)/σ̂))이고 채널별로 **합산**한다.
  - Gauss-D는 μ̂, σ̂를 시험 구간의 이동창(W) 통계로 바꾼다.
  - PCA는 분산 90% 성분을 쓰는 비교 대상이다.
  - 결론은 "점수 함수 선택이 모델 선택보다 중요"하고, 채널별 UAE와 Gauss-D가 최고라는 것이다.
- 판정: **PARTIAL OVERLAP**. 채널별로 오차를 표준화한 뒤 합치는 부분은 A의 "강건 z화 후 결합"과 같은 계열이다.
  다만 표준화 대상이 한 종류의 재구성 오차다. 규모·모양 두 요인 분리는 없다.
  Gauss-D는 오히려 시험 구간 통계에 적응한다. 반면 A는 정상 학습 통계로 고정한다.

### 3-3. Kim et al., "Towards a Rigorous Evaluation of Time-series Anomaly Detection", AAAI 2022 (arXiv 2109.05257)
- URL: https://arxiv.org/abs/2109.05257 [초록]
- 내용: point adjustment가 성능을 과대평가함을 보이고, 학습하지 않은 모델도 비슷한 성능을 낸다고 지적한다.
- 판정: **DIFFERENT**. 평가 비판 논문이다. 다만 "단순 점수가 강하다"는 배경 근거라서, A를 방법 기여로 내세울 때의 기준선 압력을 키운다.

### 3-4. Audibert et al., "Do deep neural networks contribute to multivariate time series anomaly detection?", Pattern Recognition 2022 (arXiv 2204.01637)
- URL: https://arxiv.org/abs/2204.01637 [초록]
- 내용: 전통·ML·딥 방법 16종을 비교한 결과, 전통 방법(PCA 등)이 딥 방법에 뒤지지 않는다.
- 판정: **DIFFERENT**. 비교 연구다. 분산·모양 분리는 초록에 없다.

### 3-5. Liu & Paparrizos, "The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD)", NeurIPS 2024 D&B
- URL: https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf
  - PDF 텍스트 추출에 실패했다.
  - https://thedatumorg.github.io/TSB-AD/ 에서는 데이터 목록만 확인했다.
- 내용(검색 요약만): 데이터 결함, 평가 지표 편향, 비교 관행 문제를 바로잡는 벤치마크다.
  단순 통계 방법이 경쟁력 있다는 결론은 직접 확인하지 못했다 [미확인].
- 판정: 방법 중복은 확인할 수 없다. PCA·Sub-PCA 같은 기준선 포함 여부도 미확인이다.

## 4. 점수 정규화·융합

### 4-1. Jain, Nandakumar, Ross, "Score normalization in multimodal biometric systems", Pattern Recognition 2005
- URL: https://www.cse.msu.edu/~rossarun/pubs/RossScoreNormalization_PR05.pdf. 검색 결과만 봤고 본문은 열지 않았다 [미확인].
- 검색 요약: 여러 출처의 매칭 점수를 z-score, tanh, median/MAD 등으로 정규화한 뒤 합 규칙으로 융합하는 방법을 비교한다.
- 판정: **PARTIAL OVERLAP(결합 규칙)**. "요인별 강건 z 후 합"이라는 결합 규칙 자체는 오래된 표준이다.
  A의 결합 단계는 이 계열의 재사용이다.

### 4-2. Kriegel et al., "Interpreting and Unifying Outlier Scores", SDM 2011
- DOI: 10.1137/1.9781611972818.2. 검색 결과로만 봤다 [미확인].
- 검색 요약: 이질적인 이상 점수를 정규화·통일해 앙상블한다.
- 판정: **PARTIAL OVERLAP(결합 규칙)**. 4-1과 같다.

### 4-3. GDN (Deng & Hooi, AAAI 2021)
- 원문은 열지 않았다. Quo Vadis 본문의 인용으로만 확인했다.
- 내용: 센서별 오차를 median/IQR로 정규화한 뒤 최대값을 쓴다.
- 판정: **PARTIAL OVERLAP**. 오차 강건 정규화만 겹친다.

---

## 5. 종합 판정

**(b) 알려진 부품의 재조합에 가깝다. (c) 신규성은 동기와 분해 쪽에 좁게 남는다.**
열람한 범위에서는 (a) 같은 방법이 이미 출판된 사례를 찾지 못했다.

알려진 부품
1. 모양 항: 부분공간 잔차는 PCA SPE/Q-statistic이고, Quo Vadis와 Garg의 PCA 재구성 오차다.
   차이는 창별 z-정규화된 창 x̃에 적용한다는 것뿐이다.
2. 규모 항: 창 분산이나 이동 통계는 고전 SPC·이동창 통계다.
   Quo Vadis의 sensor range deviation도 규모 이탈 점수다.
3. 결합: 정상 기준으로 척도화한 두 지수의 합은 Yue & Qin(2001) 결합지수 φ의 형태다.
   강건 z 후 합은 점수 융합 문헌(4-1, 4-2)과 Garg의 채널별 표준화 합산 형태다.
4. 채널 평균 집계: 표준 방식이다.

신규로 주장할 수 있는 좁은 범위(열람한 범위에서 선행을 찾지 못함)
- RevIN 계열 재구성 탐지기의 점수가 **σ²×(정규화 모양 잔차) 곱 형태임을 보인 분해**.
- 그 곱 결합이 데이터별로 한 요인이 지배하는 현상을 만든다는 진단.
- 이 분해를 근거로 "정규화로 제거한 통계를 독립 지수로 되살려 더한다"는 설계 논리.
- 예측 분야(Non-stationary Transformers 등)는 "제거된 통계 복원" 동기를 공유한다.
  하지만 이상 점수 분해로 쓴 사례는 찾지 못했다.
- 다만 검색 엔진 차단으로 TSAD×RevIN 분석 논문 검색이 불충분하다. 이 부분은 [미확인]으로 남긴다.

가장 강한 선행 위험
1. **PCA 결합지수 φ(SPE + T²)**: 리뷰어는 A를 "창 정규화 위의 SPE + 분산 지수 = φ의 변형"으로 읽을 수 있다.
   방어하려면 두 가지를 보여야 한다.
   - 두 번째 지수가 부분공간 안 T²가 아니라 정규화 전 분산이라는 점.
   - φ, 혹은 x̃의 SPE+T²와 직접 비교했을 때 이긴다는 점.
2. **Quo Vadis PCA Error + sensor range deviation**: 두 단순 기준선을 각각 이미 제시했다.
   A는 "두 기준선의 강건 z 합"으로 축소될 위험이 있다. 두 기준선을 각각, 그리고 단순 합으로도 비교해야 한다.
3. **z-정규화 거리의 진폭·오프셋 둔감성**: 서브시퀀스 이상 탐지 문헌에 알려진 논점일 가능성이 높다 [미확인].
   제출 전 행렬 프로파일 계열 원문을 직접 확인해야 한다.

권고: 방법 자체를 신규라고 주장하지 않는다. "RevIN 곱 결합 분석과 그로부터 도출한 교사 없는 가법 대체"로 위치를 잡는다.
비교군에는 φ(Yue & Qin), Quo Vadis PCA Error, sensor range deviation, Garg Gauss-S를 포함한다.
