# CATCH 헤드 경량화(ridge 출력정합 증류) 관련 문헌 조사

작성일: 2026-11-16. 조사 수단: 웹 검색, OpenAlex/arXiv API, 논문·학회 페이지 및 GitHub README 직접 열람.
로컬 연구 자료는 참조하지 않았다.

표기 규칙
- [확인] 열람한 페이지(초록, 본문 HTML 또는 학회 페이지)에서 내용을 직접 확인했다.
- [메타] 서지 정보와 초록은 OpenAlex 레코드로만 확인했고 본문은 열지 않았다.
- [미확인] 해당 항목은 확인하지 못했다. 추정치를 넣지 않았다.
- 코드 항목에서 "README 열람"은 저장소 README를 실제로 받아 확인했다는 뜻이다.
- 우리 방법: CATCH(ICLR 2025)의 두 대형 재구성 헤드(2채널 데이터에서 837M 중 99.91%)를
  frozen feature 위의 공유 선형 ridge 재구성기 하나로 사후 교체한다. 원 모델의 (정규화된)
  재구성 출력에 닫힌 해로 맞추는 출력정합 증류다. 이상 점수 정의는 유지한다.
  CalIt2에서 추론 시간 약 60%, GPU 메모리 96%가 줄었고 AUROC/AP/F1/Aff-F1은 거의 같았다.

---

## 0. 기준 문헌 (CATCH)

**Wu, X., Qiu, X., Li, Z., et al. "CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching." ICLR 2025.**
- URL: https://arxiv.org/abs/2410.12261 (v5, "Accepted by ICLR 2025"), 본문 HTML 열람 [확인]
- 방법: 주파수 패칭으로 스펙트럼을 재구성한다. 패치 단위 mask generator와 masked attention을 쓰는
  Channel Fusion Module(CFM)로 채널 상관을 활용한다. bi-level 최적화를 사용한다.
- 데이터: 실데이터 12개와 합성 12개. 본문에서 CalIt2, MSL, SMAP, SMD, PSM, GECCO, Genesis, NYC,
  CICIDS, Creditcard, ASD가 확인된다.
- 지표: AUC-ROC, AUC-PR, VUS-ROC, VUS-PR, Range-F, Aff-F 등.
- 코드: https://github.com/decisionintelligence/CATCH (README 열람, TAB 프레임워크 위에서 구현됨)

---

## 그룹 1. 사후 헤드 교체 / 증류·압축 기반 TSAD

### 1-1. Sarfraz et al., "Position: Quo Vadis, Unsupervised Time Series Anomaly Detection?" ICML 2024 — 가장 가까운 선행
- 서지: M. S. Sarfraz, M.-Y. Chen, L. Layer, K. Peng, M. Koulakis. Proc. 41st ICML, PMLR 235:43461-43476, 2024.
- URL: https://proceedings.mlr.press/v235/sarfraz24a.html, https://arxiv.org/abs/2405.02678 (본문 HTML 열람) [확인]
- 방법: 평가 관행을 비판하고 PCA 재구성 오차 등 단순 기준선을 제안한다. 4.3절에서는 학습된 딥 모델
  M의 출력 M(X)를 목표로 1-layer 선형 모델 L을 MSE로 학습한다. 저자들은 이를 "a simple form of
  distillation"이라고 부르며 L의 이상 탐지 점수가 원 모델과 매우 가깝다고 보고한다. 예를 들어
  SWaT에서 single Transformer block은 0.787에서 0.772로, WADI_112에서는 0.534에서 0.521로 바뀌었다.
  저자들은 SOTA 딥 TAD 모델이 사실상 선형 사상을 학습한다고 결론짓는다.
- 데이터: SWaT, WADI, SMD, MSL, SMAP, UCR 등.
- 지표: point-adjust를 배제한 F1, Affiliation 계열 지표 등.
- 코드: https://github.com/ssarfraz/QuoVadisTAD (README 열람)
- 우리와의 차이: 이 연구는 입력 X에서 출력으로 가는 전체 모델을 선형화했고, 대상은 단일 블록 수준의
  소형 모델이었다. 우리는 SOTA 주파수 도메인 모델(CATCH)의 frozen feature를 유지한 채 헤드만 ridge
  닫힌 해로 교체한다. 또한 속도와 메모리 절감을 정량화한다.

### 1-2. Pietroń, Żurek, Faber, Corizzo, "Towards Efficient Deep Autoencoders for Multivariate Time Series Anomaly Detection." ICCS 2024, LNCS (Springer)
- DOI: 10.1007/978-3-031-63759-9_46 (pp.461-469), arXiv: https://arxiv.org/abs/2403.02429 (본문 HTML 열람) [확인]
- 방법: 딥 오토인코더 압축 기법이다. 빠른 탐색으로 높은 sparsity를 찾는 pruning과 선형/비선형 혼합
  quantization을 결합한다. 압축률 80~95%에서 탐지 성능이 크게 떨어지지 않았다고 보고한다.
- 데이터: MSL, SMAP, WADI가 본문에서 확인된다.
- 지표: F1, Affiliation 계열.
- 코드: 본문에서 GitHub 링크를 찾지 못했다 [미확인].
- 학회 등급: ICCS는 LNCS 학회로, 요청 기준(SCI/top venue)에 미달할 수 있다. 내용상 가장 직접적인
  TSAD 압축 사례라서 포함했다.
- 우리와의 차이: 이 연구는 가중치를 희소화·저비트화할 뿐 구조는 유지한다. 우리는 헤드를 구조적으로
  다른 선형 사상으로 교체하고 재학습 없이 닫힌 해로 맞춘다.

### 1-3. Cheng, Li, Ma, "S-KDGAN: Series-Knowledge Distillation With GANs for Anomaly Detection of Sensor Time-Series Data in Smart IoT." IEEE Sensors Journal 24(15):24344-24354, 2024 (SCIE)
- DOI: https://doi.org/10.1109/JSEN.2024.3415390 [메타]
- 방법: 인코더-디코더 구조의 attention GAN(Att-ADGAN)을 교사로 학습한 뒤 progressive KD로 경량 학생에게
  증류한다. 압축비는 SWMRU 2.37:1, KDDCUP99 48.85:1, HomeC 15.93:1이고 성능 저하율은 1.38%, 2.27%,
  1.61%로 보고된다.
- 데이터: SWMRU, KDDCUP99, HomeC. 지표: 초록 기준 성능 저하율. 세부 지표는 [미확인].
- 코드: [미확인]
- 우리와의 차이: 이 연구는 학생 네트워크 전체를 경사하강으로 재학습한다. 우리는 인코더를 고정하고
  헤드만 닫힌 해로 정합한다.

### 1-4. Liu, He, Zhou, Li, Meng, "Large Language Model Guided Knowledge Distillation for Time Series Anomaly Detection (AnomalyLLM)." IJCAI 2024, pp.2162-2170
- DOI: https://doi.org/10.24963/ijcai.2024/239, arXiv 2401.15123 (본문 HTML 열람) [확인]
- 방법: LLM 기반 교사의 특징을 학생이 모방하도록 KD하고, 시험 시 교사와 학생 특징의 불일치를 이상
  점수로 쓴다. 증류 자체가 점수가 된다는 점에서 압축 목적과는 다르다.
- 데이터: MSL, SMAP, SMD, PSM, GECCO, SWAN, UCR. 지표: F1(PA 포함), Affiliation.
- 코드: 본문 링크가 익명 placeholder(github.com/xxxxxxx)라서 [미확인].
- 우리와의 차이: 이 연구의 KD는 탐지 신호를 만드는 수단이다. 우리 증류는 원 점수를 보존하는 경량화 수단이다.

### 1-5. Park, Jang, "Enhancing Time Series Anomaly Detection: A Knowledge Distillation Approach with Image Transformation." Sensors 24(24):8169, 2024 (SCIE)
- DOI: https://doi.org/10.3390/s24248169 [메타]
- 방법: GAF로 시계열을 이미지로 바꾼 뒤 이미지 AD용 KD 기법인 Reverse Distillation과 EfficientAD를 적용한다.
- 데이터: SWaT, UCR, NAB. 지표: F1, recall.
- 코드: [미확인]
- 우리와의 차이: 이 연구는 표현 영역을 바꾸고 KD 기반 탐지기를 새로 학습한다. 기존 모델의 사후 경량화가 아니다.

### 1-6. (참고, 사후·닫힌형·CATCH 직접 적용) Kim, Lee, Kwon, "SBAND: Spectral Band-wise Score Debiasing for MTSAD." CIKM 2026 short, pp.7349-7354
- DOI: https://doi.org/10.1145/3799682.3839982 [메타], 코드 README 열람: https://github.com/bigbases/SBAND
- 방법: MSE 점수의 스펙트럼 사각지대를 학습 입력의 스펙트럼 통계만으로 닫힌 형태로 보정한다. 재학습이
  없는 사후 점수 단계 보정이다. CATCH의 FFT를 rFFT로 바꾸어 학습 속도를 2.6배 높였다(16.97h에서 6.48h).
- 데이터: 벤치마크 12개(CATCH 계열로 추정되나 목록은 [미확인]). 지표: AUROC. 평균 0.802로 CATCH 0.759보다 높다.
- 우리와의 차이: 이 연구는 점수 단계를 보정해 정확도를 높인다. 우리는 점수를 그대로 두고 헤드를 교체해
  추론 비용을 줄인다. 두 방법은 직교하므로 결합할 수 있다. 사후·닫힌형이라는 점에서 가장 가까운 동계열
  작업이라 리뷰어 비교 요구가 예상된다.

추가 확인: Almaraz-Rivera et al., Smart Cities 2025, 8, 198은 frozen TabNet 인코더와 MLP 디코더로
입력을 재구성한다. 상위 세션에서 이미 확인했으며 이번에는 다시 열지 않았다.

---

## 그룹 2. 경량·효율 지향 TSAD

### 2-1. Zhong, Yu, Yang, Wang, Yang, Chen, "PatchAD: A Lightweight Patch-Based MLP-Mixer for Time Series Anomaly Detection." IEEE Trans. Big Data 11(6):3460-3473, 2025
- DOI: https://doi.org/10.1109/TBDATA.2025.3596745, arXiv 2401.09793 (본문 HTML 열람) [확인]
- 방법: 멀티스케일 패치 MLP-Mixer 4개, contrastive 표현, dual project constraint를 사용한다. 파라미터는 0.403M이다.
- 데이터: MSL, SMAP, PSM, WADI, GECCO, SWAN, UCR, 합성(8개). 지표: F1, PA-F1, Aff-F1, VUS-ROC.
- 코드: https://github.com/EmorZz1G/PatchAD (arXiv 초록에 명시)
- 우리와의 차이: 처음부터 작은 모델을 새로 설계한다. 우리는 기존 SOTA를 사후에 축소한다.

### 2-2. Zhou, Pei, et al., "KAN-AD: Time Series Anomaly Detection with Kolmogorov-Arnold Networks." ICML 2025, PMLR 267:79136-79149
- arXiv: https://arxiv.org/abs/2411.00278 (arXiv API의 journal_ref로 ICML 확인) [확인]
- 방법: B-spline 대신 절단 Fourier 전개를 쓰는 KAN이다. 학습 파라미터는 1,000개 미만이고 원 KAN보다 추론이 50% 빠르다.
- 데이터: 초록에는 "four popular TSAD benchmarks"로만 나온다. 목록은 [미확인]이며 단변량 중심으로 보인다.
- 코드: https://github.com/CSTCloudOps/KAN-AD (README 열람)
- 우리와의 차이: 초경량 신규 모델이며 주로 단변량 대상이다. 다변량 SOTA를 압축하는 우리와 문제 설정이 다르다.

### 2-3. Xu, Miao, Wang, Yu, Wang, "PeFAD: A Parameter-Efficient Federated Framework for Time Series Anomaly Detection." KDD 2024, pp.3621-3632
- DOI: https://doi.org/10.1145/3637528.3671753 [메타]
- 방법: PLM을 로컬 모델 몸체로 쓰고 소규모 파라미터만 미세조정·전송한다. 합성 데이터에 KD를 적용해
  클라이언트 이질성을 완화한다.
- 데이터: 실데이터 4개(목록 [미확인]). 코드: [미확인]
- 후속: Miao et al., IEEE Trans. Mobile Computing 24(9):8872-8885, 2025 (DOI 10.1109/TMC.2025.3558964) [메타].
  스트리밍 확장판이며 OpenAlex상 CATCH를 인용한다.
- 우리와의 차이: 학습·통신 효율이 목표다. 우리는 추론 비용과 메모리를 줄인다.

### 2-4. Chao et al., "CARE: A Cascaded Framework for Efficient and Reliable Time Series Anomaly Detection." arXiv 2608.01885, 2026 (프리프린트, 게재처 [미확인])
- URL: https://arxiv.org/abs/2608.01885 (본문 HTML 열람) [확인]
- 방법: Residual MLP AE 기반 경량 pre-filter가 확실한 정상 샘플을 걸러내고 불확실한 샘플만 고용량
  모델(CDM)로 보낸다. 2.7~4.8배 추론 가속을 보고한다.
- 데이터: CalIt2, MSL, SMAP, PSM, GECCO, NYC 등 8개. CATCH를 비교군으로 쓰고 CalIt2의 Aff-F와 추론
  시간 표에 CATCH를 포함한다. 지표: Aff-F, A-P(AUC-PR), VUS, 추론 시간, throughput.
- 코드: 본문에서 링크를 확인하지 못했다 [미확인].
- 우리와의 차이: 샘플 단위로 CDM 호출을 줄이는 라우팅이다. 우리는 모델 내부 헤드를 교체한다. CalIt2·CATCH·
  추론 시간이라는 설정이 우리와 거의 같아 직접 비교 대상이 된다. 다만 정식 게재 전이다.

### 2-5. (비교 맥락) Garg et al., "An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series." IEEE TNNLS 33(6):2508-2517, 2022
- DOI: https://doi.org/10.1109/TNNLS.2021.3105827 [메타]
- 요지: 10개 모델과 4개 점수 함수의 격자 비교를 수행했다. 단순한 channel-wise 완전연결 AE에 dynamic
  Gaussian scoring을 결합한 조합이 SOTA를 이겼다. 점수 함수 선택이 모델 선택보다 중요한 경우가 많다고
  보고하며, composite F-score(Fc1)를 제안한다.
- 우리와의 차이: 경량 모델이 경쟁적이라는 근거를 제공한다. 우리는 "점수를 고정하고 헤드를 단순화"하는
  쪽이라서 이 연구의 결론과 맞물린다.

---

## 그룹 3. 선형/단순 모델 대 딥 모델

### 3-1. Zeng, Chen, Zhang, Xu, "Are Transformers Effective for Time Series Forecasting?" AAAI 2023, 37(9):11121-11128
- DOI: https://doi.org/10.1609/aaai.v37i9.26317, arXiv 2205.13504 [확인]
- 요지: 1-layer 선형 모델(DLinear/NLinear)이 장기 예측에서 Transformer 계열을 능가한다. 예측 연구이며 AD가 아니다.
- 데이터: ETT, Weather, Electricity, Traffic 등 LTSF 벤치마크. 지표: MSE/MAE.
- 코드: https://github.com/cure-lab/LTSF-Linear
- 우리와의 차이: 이 연구는 모델 전체를 선형으로 대체한다. 우리는 딥 특징을 유지하고 헤드만 선형화한다.
  헤드 대부분이 선형으로 충분하다는 우리의 관찰은 이 연구의 결론을 AD 헤드 수준으로 옮겨 놓은 증거가 된다.

### 3-2. Kim, Choi, Choi, Lee, Yoon, "Towards a Rigorous Evaluation of Time-Series Anomaly Detection." AAAI 2022, 36(7):7194-7201
- DOI: https://doi.org/10.1609/aaai.v36i7.20680, arXiv 2109.05257 (본문 HTML 열람) [확인]
- 요지: point adjustment(PA)는 무작위 점수조차 SOTA처럼 보이게 만든다. PA를 쓰지 않아도 untrained 모델이
  기존 방법과 비슷한 성능을 낸다. 새 기준선과 평가 프로토콜을 제안한다.
- 데이터: SWaT, WADI, SMD, MSL, SMAP. 지표: F1(PA 유무), AUROC.
- 코드: 본문에서 링크를 확인하지 못했다 [미확인].
- 우리와의 차이: 평가 방법론 논문이다. 우리가 PA-F1을 쓰지 않고 AUROC/AP/Aff-F1을 보고하는 근거가 된다.

### 3-3. Liu, Paparrizos, "The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD)." NeurIPS 2024 D&B, pp.108231-108261
- DOI: 10.52202/079017-3437. URL: https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html [확인]
- 요지: 40개 데이터셋의 시계열 1,070개를 정제하고 40개 알고리즘을 평가했다. 가장 신뢰할 지표로 VUS-PR을 권고한다.
  "simpler architectures and statistical methods often yield better performance"라고 보고하며,
  다변량에서는 신경망의 성능이 유망하다고 덧붙인다.
- TSB-AD-M 데이터(프로젝트 페이지 확인): GHL, Daphnet, Exathlon, Genesis, OPP, SMD, SWaT, PSM, SMAP, MSL,
  CreditCard, GECCO, MITDB, SVDB, LTDB, CATSv2, TAO.
- 코드: https://github.com/TheDatumOrg/TSB-AD (README 열람, `pip install TSB-AD`, 리더보드 운영)

### 3-4. Audibert, Michiardi, Guyard, Marti, Zuluaga, "Do Deep Neural Networks Contribute to Multivariate Time Series Anomaly Detection?" Pattern Recognition 132:108945, 2022 (SCIE)
- DOI: https://doi.org/10.1016/j.patcog.2022.108945, arXiv 2204.01637 (초록 열람) [확인]
- 요지: 전통 기법, ML 기법, DNN 기법 16개를 실데이터 5개로 비교했다. 어떤 계열도 다른 계열을 일관되게
  이기지 못했다.
- 데이터: 5개 공개 데이터(목록 [미확인]). 코드: [미확인]

### 3-5. Wu, Keogh, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress." IEEE TKDE, 2021 (online, DOI 10.1109/TKDE.2021.3112126)
- [메타]. 요지: Yahoo, NAB, NASA(SMAP/MSL), OMNI(SMD) 벤치마크에 네 가지 결함(trivial, 비현실적 이상 밀도,
  오표기, run-to-failure bias)이 있다고 지적하고 UCR TSAD Archive를 제안한다.
- 우리와의 차이: 데이터셋 선택에서 MSL·SMAP·SMD를 쓸 때 주의할 근거가 된다.

### 3-6. (참고, 워크숍) Pinet, Cumin, Berlemont, Vaufreydaz, "Anomalies in Multivariate Time Series Benchmarks Are Mostly Univariate." MiLeTS@KDD 2026 워크숍, arXiv 2606.02670
- [확인] (본문 HTML 열람). 8개 벤치마크(MSL, SMAP, SMD, PSM, SWaT, WADI, GECCO, SWAN 등)에서 단변량 이탈 없이
  채널 간 구조만 깨지는 이상은 없었다. 통제 실험에서는 평탄화한 LinearAE-CD(NPROLL AUC-PR 0.89)가
  CrossAD-CD(0.61)와 CATCH(0.37)보다 높았다.
- 코드: https://github.com/marcpinet/mtsad-benchmarks-are-mostly-univariate (본문 링크, README 미열람)
- 워크숍 논문이라 등급은 낮다. 다만 "CATCH 내부의 대형 채널 결합 헤드가 꼭 필요한가"라는 우리 주장을
  직접 뒷받침한다.

---

## 그룹 4. CATCH 후속·인용 연구와 CATCH 사용 벤치마크

OpenAlex 기준 CATCH 인용 문헌은 36편이다(2026-11-16 조회). 아래에서 "인용만 확인"은 비교군 사용 여부를 확인하지 못한 경우다.

### 4-1. Qiu, Li, Qiu, Hu, Zhou, Wu, Li, Guo, et al., "TAB: Unified Benchmarking of Time Series Anomaly Detection Methods." PVLDB 18(9):2775-2789, 2025
- DOI: https://doi.org/10.14778/3746405.3746407, PDF https://www.vldb.org/pvldb/vol18/p2775-hu.pdf, arXiv 2506.18046 (본문 HTML 열람) [확인]
- 내용: 다변량 데이터셋 29개와 단변량 시계열 1,635개로 구성된다. 비학습, ML, DL, LLM, 사전학습 방법을
  통합 파이프라인에서 평가한다. CATCH 코드가 이 프레임워크 위에 있다.
- 데이터(본문 확인 일부): CalIt2, MSL, SMAP, SMD, PSM, SWaT, GECCO, SWAN, Genesis, NYC, CICIDS, Creditcard,
  ASD, Exathlon, Daphnet, GHL, LTDB, MITDB, SVDB, TAO, CATSv2, SKAB, UCR, NAB 등.
- 지표: AUC-ROC, AUC-PR, VUS-ROC, VUS-PR, Range-F, Aff-F, PA 계열 등.
- 코드: https://github.com/decisionintelligence/TAB (README 열람). 리더보드는 OpenTS에 있다.

### 4-2. Li, Shentu, Shu, Zhang, Li, Jin, Yang, Guo, "CrossAD: Time Series Anomaly Detection with Cross-scale Associations and Cross-window Modeling." NeurIPS 2025, pp.153038-153064
- DOI: 10.52202/085713-4605, arXiv 2510.12489 (본문 HTML 열람) [확인]
- 방법: 거친 스케일에서 세밀 스케일을 재구성하는 cross-scale reconstruction과 query library 기반 cross-window 문맥을 쓴다.
- 데이터: MSL, SMAP, SMD, PSM, SWaT, GECCO, SWAN, UCR 등. 지표는 9개(VUS-PR/ROC, AUC-ROC/PR, Aff-F, PA-F1 등).
- 코드: https://github.com/decisionintelligence/CrossAD (README 열람)
- 비고: CATCH와 같은 그룹(ECNU, Guo/Yang)이다. 본문에서 "CATCH" 문자열은 찾지 못했다. 비교군 사용 여부는 [미확인].
  CARE 논문에서는 CATCH와 나란히 비교군으로 쓰인다.

### 4-3. Kim, Lee, Kwon, SBAND, CIKM 2026: 1-6 참조. CATCH 비교군과 backbone 사용을 확인했다(초록 기준).

### 4-4. Chao et al., CARE, arXiv 2026: 2-4 참조. CATCH 비교군 사용과 CalIt2 추론 시간 보고를 확인했다(본문 기준).

### 4-5. Qiu, Liu, Hu, Li, Guo, Yang, "Multi-View Ensemble for Time Series Anomaly Detection via Coupling Flows (FlowFuse)." IJCAI 2026, pp.2988-2996
- DOI: https://doi.org/10.24963/ijcai.2026/332 [메타]. 시간·주파수, 클러스터링·재구성 관점의 4개 모듈 점수를
  coupling flow로 융합한다. 벤치마크는 18개다. CATCH와 같은 그룹이다. 인용만 확인했고 비교군 사용은 [미확인]. 코드 [미확인].

### 4-6. 그 밖의 CATCH 인용 저널·학회 논문 (인용만 확인, 비교군 사용 [미확인])
- Dou et al., "DeAnomaly: ... Robust Decomposition and Memory-Augmented Diffusion Models." IEEE TIM 74:1-14, 2025. DOI 10.1109/TIM.2025.3570337 [메타]. 실데이터 4개, 비교군 13개.
- Maleki, Pourmoazemi, "Pi-Transformer: A prior-informed dual-attention model for MTSAD." Applied Soft Computing 195:115029, 2026. DOI 10.1016/j.asoc.2026.115029 [메타].
- Sun, Zhou, Wu, Li, "State-Derivative-Aware Neural CDEs for MTSAD and Diagnosis (SDA2D)." AAAI 2026, 40(30):25727-25735. DOI 10.1609/aaai.v40i30.39770 [메타].
- Wu et al., "A Diffusion-Based Time-Frequency Dual-Stream Contrastive Learning Model for MTSAD (TFCID)." Entropy 28(4):448, 2026. DOI 10.3390/e28040448 [메타].
- 서베이: "A Survey of Deep Anomaly Detection in Multivariate Time Series." Sensors 25(1):190, 2025. DOI 10.3390/s25010190 [메타].

---

## (a) 신규성 포지셔닝

가장 가까운 선행 연구는 Sarfraz et al.(ICML 2024) 4.3절이다. 이 연구는 딥 TAD 모델의 출력을 1-layer 선형
모델로 MSE 증류하면 이상 탐지 성능이 거의 유지된다는 것을 보였다. 다만 대상이 단일 블록 수준의 소형
모델이었고, 입력에서 출력까지 전체를 선형화하는 진단 실험이었다. 효율 이득은 측정하지 않았다.
우리 연구는 세 가지 점에서 다르다. 첫째, 대상이 주파수 패칭과 채널 마스킹 attention을 쓰는 최신 SOTA
(CATCH, 837M)다. 둘째, frozen 딥 특징은 유지하고 파라미터의 99.91%를 차지하는 재구성 헤드만 공유 ridge
닫힌 해로 교체한다. 셋째, 원 이상 점수를 그대로 쓰면서 추론 시간과 GPU 메모리 절감을 정량화한다.
따라서 우리 연구는 "딥 TAD는 선형 사상을 배운다"는 가설을 헤드 수준에서, 그리고 배포 효율 관점에서
검증하는 확장으로 포지셔닝하는 것이 정직하다. 압축 계열(Pietroń 2024의 pruning·quantization, S-KDGAN의 KD)은
경사하강 재학습이나 비트 축소를 쓰는 반면, 우리는 재학습 없는 닫힌형 구조 교체다. SBAND(CIKM 2026)는
같은 "사후·닫힌형·CATCH" 축에 있지만 점수 단계 보정으로 정확도를 노리므로 우리와 직교하고 결합할 수 있다.
CARE(2026, 프리프린트)는 CalIt2에서 CATCH 추론 비용을 줄이는 또 다른 경로(샘플 라우팅)이므로 비교·결합 실험의
대상이 된다. 신규성 주장 시 Quo Vadis의 선형 증류 결과를 반드시 인용하고, 차별점은 "모델 전체 대신 헤드,
소형 대신 SOTA 대형, 진단 대신 배포 효율"로 한정하는 것이 안전하다.

## (b) 비교 기준선 추천 (공개 코드 기준)

1. **QuoVadisTAD의 단순 기준선과 선형 증류** (https://github.com/ssarfraz/QuoVadisTAD)
   PCA 재구성 오차 기준선과 1-layer 선형 증류 프로토콜이 공개되어 있다. 같은 데이터에서 "입력에서 바로
   가는 선형 모델/PCA"와 "CATCH 특징에서 가는 ridge 헤드"를 비교하면, frozen 딥 특징이 실제로 기여하는지
   보여 주는 핵심 대조군이 된다. 이 비교가 없으면 리뷰어가 "그냥 선형 모델을 쓰면 되지 않느냐"고 반문할 수 있다.
2. **PatchAD** (https://github.com/EmorZz1G/PatchAD, IEEE TBD 2025, 0.403M 파라미터)
   다변량 경량 SOTA로서 "처음부터 작게 설계한 모델" 대 "큰 모델을 사후에 축소한 모델"의 정확도·비용을
   비교하기에 적합하다. 같은 TAB 파이프라인을 원하면 **CrossAD**(https://github.com/decisionintelligence/CrossAD)도
   후보다. TAB/CATCH와 코드 생태계가 같아 이식 비용이 낮지만, 경량 모델은 아니다.
- 보조: SBAND(https://github.com/bigbases/SBAND)는 결합 실험(ridge 헤드 + SBAND 점수 보정)으로 쓸 수 있다.

## (c) 데이터셋 교집합 (열람한 본문·페이지 기준)

| 데이터셋 | CATCH | TAB | TSB-AD-M | QuoVadis | PatchAD | CrossAD | CARE | Pinet | Kim'22 |
|---|---|---|---|---|---|---|---|---|---|
| MSL | O | O | O | O | O | O | O | O | O |
| SMAP | O | O | O | O | O | O | O | O | O |
| SMD | O | O | O | O | - | O | - | O | O |
| PSM | O | O | O | - | O | O | O | O | - |
| GECCO | O | O | O | - | O | O | O | O | - |
| SWaT | - | O | O | O | - | O | - | O | O |
| CalIt2 | O | O | - | - | - | - | O | - | - |
| Genesis | O | O | O | - | - | - | - | - | - |
| NYC | O | O | - | - | - | - | O | - | - |
| CreditCard | O | O | O | - | - | - | - | - | - |
| SWAN | - | O | - | - | O | O | - | O | - |
| WADI | - | - | - | O | O | - | - | O | O |

(O는 본문 텍스트에서 데이터셋 이름이 확인된 경우다. 일부는 관련연구에서만 언급된 것일 수 있으므로
실험 표 기준 재확인이 필요하다. SWaT·WADI는 접근 신청이 필요하다.)

권장 선택
- 핵심: **MSL, SMAP, PSM, SMD, GECCO**. CATCH, TAB, TSB-AD-M과 대부분 후속 연구에 공통으로 나와 비교 가능성이 가장 높다.
- CATCH·CARE 직접 비교용: **CalIt2, NYC**. 2채널·소채널이라 헤드 비중이 극단적인 경우를 보여 준다.
- 채널 수 축(헤드 크기 대비 효과): Genesis(18), CreditCard(29), PSM(25), SMD(38), MSL(55), 가능하면 SWaT(59).
- 주의: Wu & Keogh(TKDE)의 결함 지적과 Pinet(2026)의 단변량 우세 결과가 있으므로, MSL·SMAP·SMD에서 PA-F1은
  쓰지 말고 VUS-PR(TSB-AD 권고), AUC-PR, Aff-F1을 함께 보고한다.

## 조사 한계

- 웹 검색 엔진이 rate limit에 자주 걸려 OpenAlex/arXiv API 위주로 수집했다. KCI 등재 관련 논문은 찾지 못했다.
- [메타] 항목은 초록만 확인한 것이다. 데이터셋 목록과 코드 공개 여부는 본문 확인이 필요하다.
- Pietroń 2024(ICCS), Pinet 2026(워크숍), CARE(프리프린트)는 요청한 등급 기준에 미달하거나 게재 전이다.
  내용상 가장 가까워서 등급 표시와 함께 포함했다.


## 방향 A 선행 확인 (2026-11-17, 상세 LITERATURE_A.md)

- 판정: 알려진 부품의 재조합. 같은 방법(정상 통계로 창 분산과 정규화 모양 잔차를 따로 표준화해 더하는 교사 없는 점수,
  또는 RevIN 역정규화의 곱 결합 분석)이 출판된 사례는 열람 범위에서 찾지 못했다. 일반 검색이 차단돼 arXiv API·OpenAlex로 대체했으므로 완전한 배제는 아니다.
- 가장 가까운 위험: Yue & Qin(2001) PCA 결합지수 φ(SPE와 T²를 척도화해 합산, 초록만 확인·식 미확인).
  Quo Vadis(PCA Error, median-IQR 정규화, sensor range deviation; 본문 확인). Garg TNNLS 2022(채널별 오차 표준화 후 합산; 본문 확인).
- RevIN·Non-stationary Transformers·Dish-TS·FAN은 예측용 정규화이며 이상 점수의 분산·모양 분리는 다루지 않는다(SAN·RevIN 원문은 미확인).
- 권고된 위치: 새 탐지기라기보다 "RevIN 곱 결합 분해와 그로부터 도출한 교사 없는 가법 대체". 제출 전 z-정규화 거리의 진폭 둔감성 논의 확인 필요(미확인).
