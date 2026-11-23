# 비교 연구·데이터·지표 확인

## 1. 범위

연구 질문은 **다변량 시계열 이상 탐지의 품질을 보존하면서 추론 계산 비용을
줄일 수 있는가**이다. 원인 서비스 순위인 TORAI의 AC@1 등과 혼합하지 않는다.
논문에 실린 비교와 우리 실행 결과는 별도 표로 관리한다.

## 2. 기존 모델과 데이터

| 연구 | 원문에서 확인한 데이터 | 평가 해석 |
|---|---|---|
| USAD, KDD 2020 [U] | SWaT/WADI/SMAP/MSL/SMD, 별도 비공개 산업 자료 | Precision/Recall/F1. 구간 보정 결과와 비보정 결과, 최고 F1 임계값 선택을 구분 |
| TranAD, PVLDB 2022 [T] | Table 1: NAB/UCR/MBA/SMAP/MSL/SWaT/WADI/SMD/MSDS | Precision/Recall/F1 및 변수 진단 지표. 이상 구간 보정 정책 확인 필요 |
| CATCH, ICLR 2025 [C] | MSL/SMAP/PSM/SMD/SWAT/Creditcard/CICIDS/CalIt2/NYC/GECCO | 주 비교: Affiliated-F1와 AUROC. PA-F1 등 추가 지표는 별도 |
| Isolation Forest | 원래는 일반 이상 탐지. 현재 역할은 같은 시계열 평가기에 넣는 비딥러닝 비교군 | 원논문의 다른 표 데이터를 가져와 CATCH 점수와 섞지 않음 |

TranAD는 개수에 대한 본문 표현보다 Table 1에 열거된 실제 목록을 기준으로
정리했다. 같은 데이터셋 이름이 있어도 처리 단위와 지표가 다르면 논문 간
수치만 붙여 순위를 매기지 않는다.

## 3. 같은 표에서 확인한 진단 성능

CATCH 원문 Table 2의 **SMD**, 단위 %. 아래는 원문 보고값이며 우리 재실행이 아니다.

| 방법 | Affiliated-F1 | AUROC |
|---|---:|---:|
| CATCH | 84.7 | 81.1 |
| PatchTST | 84.5 | 73.6 |
| ModernTCN | 84.0 | 72.2 |
| Anomaly Transformer | 72.4 | 50.8 |
| Dual-TF | 67.9 | 63.1 |
| Isolation Forest | 62.6 | 66.4 |
| AutoEncoder | 43.9 | 77.4 |

원문 SMD 규모: train 708,405, test 708,420, 변수 38개.
우리가 수행한 개발 실험은 machine-1-1의 train/test 각 28,479행이며
공용 로더가 반환한 28,416시점을 채점했다. 기존 raw F1 61.65%는
위 Affiliated-F1 84.7%와 직접 비교할 수 없다.

Affiliated-F1는 예측·정답 이상 구간의 관계를 이용한다. 공개 평가기
`classification_metrics_label.py:affiliation_f`는 사건 구간으로 변환하고
`pr_from_events`의 precision/recall을 조화평균한다.
일반적인 시점별 F1나 PA-F1와 같은 지표로 이름을 바꿔 부르면 안 된다.
고정 임계값에서 모든 예측이 같으면 이 지표도 같지만,
원문의 임계값 정책까지 재현했다는 뜻은 아니다.

## 4. 계산 비용에 대한 외부 근거

TAB 원문 Table 6 [B]는 **NYC**, Xeon Gold 5318Y·NVIDIA A800에서 다음 값을 보고한다.

| 방법 | 학습 시간(초) | 추론 시간(초) | 보고된 GPU 메모리(GB) |
|---|---:|---:|---:|
| CATCH | 51.000 | 0.049 | 5.154 |
| TranAD | 20.314 | 0.108 | 0.111 |
| ModernTCN | 3.892 | 0.017 | 0.130 |
| Isolation Forest | 0.222 | 0.038 | 0 |

이 값은 SMD/RTX A6000에서 얻은 우리 시간과 직접 경쟁 비교하지 않는다.
표의 GPU 메모리 측정 구간을 추론 전용 peak allocated라고 단정하지 않는다.
SMD의 정확도와 NYC의 시간을 한 모델의 동일 조건 품질-비용 점으로 합치지도 않는다.

## 5. 효율화 선행연구와 차별성의 기준

- **FITS, ICLR 2024 [F]**: 복소수 영역 보간을 쓰는 경량 시계열 구조다.
  단순히 주파수 표현이나 작은 모델을 썼다는 주장은 새롭지 않다.
  원문 Table 6의 파라미터/MAC 비교는 예측 과제 조건이므로,
  이상 탐지 추론 비용과 섞지 않는다. 우리의 후보는 새 모델로 재학습하기보다
  이미 학습한 CATCH 함수의 계산을 보존하는 변환이라는 점을 구분한다.
- **Dual-TF, ICDE 2024 [D]**: 시간·주파수 분석의 해상도 차이를 다루는 별도 탐지법이다.
  시간과 주파수를 함께 쓴다는 것 자체는 신규성이 아니다.
- **PFT [P]**: 일부 주파수 영역의 Fourier 계산을 가속하는 선행 방법이다.
  FFT 횟수/주파수 선택을 줄였다는 이유만으로 새로운 계산 원리라고 주장하지 않는다.
- **RepVGG/RepMLPNet [R1,R2]**: 학습 구조를 동등한 추론 구조로 바꾸는
  구조 재매개화가 이미 연구됐다. 선형 연산을 합쳤다는 사실만으로
  신규성을 주장하지 않고 대상 구조·유효 조건·기존 최적화 대비 효과를 확인해야 한다.

## 6. 사용할 비교의 역할

1. **주 효과 비교:** 같은 체크포인트의 CATCH와 계산 절차를 바꾼 CATCH.
   새 탐지 정확도 우위가 아니라 품질 보존과 비용 감소를 측정한다.
2. **구현 대조:** 기존 GPU 할당 개선을 공통 적용하고, 보조 손실 제거 등
   알려진 단순 최적화의 효과를 제안 설계와 분리한다.
3. **외부 품질·비용 맥락:** 같은 평가 계약의 ModernTCN, Dual-TF 등을 참고한다.
   USAD/TranAD를 다른 논문 표의 숫자만으로 CATCH보다 높거나 낮다고 하지 않는다.
4. **현재 단계:** 새 외부 모델 학습·전체 SMD 다운로드/재학습은 하지 않는다.

## 출처

- [C] `https://arxiv.org/html/2410.12261v3` — §4.1, Table 2/4.
- [B] `https://arxiv.org/html/2506.18046v1` — Table 6 및 본문 측정 조건.
- [U] `https://www.researchgate.net/publication/343779877_USAD_UnSupervised_Anomaly_Detection_on_Multivariate_Time_Series`
  — 저자 업로드 원문, §4·Table 4.
- [T] `https://arxiv.org/pdf/2201.07284` — Table 1, 평가 절차.
- [F] `https://proceedings.iclr.cc/paper_files/paper/2024/file/701251e1db4a2e4dd2ef23f5265d5936-Paper-Conference.pdf`
- [D] `https://arxiv.org/abs/2302.04522`
- [P] `https://arxiv.org/abs/2008.12559`
- [R1] `https://openaccess.thecvf.com/content/CVPR2021/papers/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.pdf`
- [R2] `https://openaccess.thecvf.com/content/CVPR2022/html/Ding_RepMLPNet_Hierarchical_Vision_MLP_With_Re-Parameterized_Locality_CVPR_2022_paper.html`
