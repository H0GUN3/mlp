# 공유 선형 복원기를 이용한 CATCH의 추론 비용 감소

## Reducing CATCH Inference Cost with a Shared Linear Reconstructor

### 초록

이 연구는 학습된 CATCH의 복원 후단을 공유 선형 복원기로 대체해 시계열 이상 탐지의 추론 비용을 줄인다. 건물 입실·퇴실 기록인 CalIt2에서 원본 CATCH의 특징 추출과 점수 계산을 유지하고, 원본 복원값을 목표로 선형 복원기를 적합했다. 임계값 교정과 전체 시험 처리를 포함한 예측 호출 시간은 60.8%, 최대 GPU 할당 메모리는 96.0% 감소했다. 네 탐지 지표의 세 추론 난수 조건 평균은 원본에 근접했으나, 일부 조건에서 AP와 F1이 하락해 모든 조건의 품질을 보존하지는 못했다.

**주제어:** 다변량 시계열, 이상 탐지, 추론 효율화, 복원 모델, 지식 증류, 릿지 회귀

### Abstract

This study reduces time-series anomaly detection inference cost by replacing the reconstruction backend of a trained CATCH model with a shared linear reconstructor. On CalIt2 building entrance/exit records, the reconstructor is fitted to the original reconstructions while retaining the original CATCH feature extraction and scoring. Runtime for the complete prediction call, including threshold calibration and full test processing, decreased by 60.8%, and peak allocated GPU memory decreased by 96.0%. The mean of each of four detection metrics over three inference-randomization conditions remained close to the original, but AP and F1 declined in some conditions, leaving detection quality incompletely preserved.

**Keywords:** multivariate time series, anomaly detection, inference efficiency, reconstruction, knowledge distillation, ridge regression

## Ⅰ. 서론

건물 입실·퇴실 같은 다변량 시계열에서 복원 기반 이상 탐지기는 입력과 복원값의 차이로 이상을 구분한다. 복원 계산의 경량화는 이상 점수도 바꾸므로, 실행 시간·메모리와 탐지 품질을 함께 평가해야 한다.

CATCH는 주파수 패치별로 변수 사이의 관계를 학습한다[1]. 특징 추출부인 인코더가 관측 구간을 수치 표현으로 바꾸면, 복원 후단이 시계열 복원값을 만든다. 이 연구는 입실·퇴실 기록인 CalIt2[2]에서 학습한 원본 CATCH를 다룬다. 이 설정에서는 복원 헤드에 파라미터가 집중되어, 학습된 특징을 유지하면서 후단을 줄일 여지가 있다.

핵심 질문은 학습된 특징을 유지한 채 복원 후단을 작은 함수로 바꾸었을 때 비용과 탐지 품질이 어떻게 달라지는가이다. 대체 함수를 적합할 때에는 관측 입력과 원본 복원값 중 학습 목표를 선택해야 한다. 같은 크기의 목표 대조와 추가 비선형 용량 대조를 통해 이 선택을 비교한다.

이 연구는 인코더와 점수 공식을 유지하고, 원본 복원값을 학습하는 공유 선형 복원기로 CATCH의 복원 후단을 대체한다. 원본과의 비교로 비용 절감과 남은 품질 손실을 밝힌다. 같은 특징과 선형 구조의 입력 복원 대조는 목표 선택의 차이를, 잔차 신경망을 더한 대조는 추가 근사 용량의 효과를 구분한다.

## Ⅱ. 관련 연구

### 2.1 CATCH의 복원 기반 탐지

CATCH는 입력을 주파수 패치로 나누고, 채널 마스크와 Transformer로 같은 패치 안의 변수 관계를 학습한다[1]. 채널은 함께 측정한 변수 하나를 뜻한다. 학습된 표현에서 주파수 성분과 시계열을 복원한 뒤 시간·주파수 오차를 탐지에 사용한다. 이 연구는 채널 관계를 학습하는 인코더를 유지하고, 그 표현에서 시계열 복원값으로 이어지는 계산을 바꾼다.

### 2.2 복원 목표와 경량 대체

지식 증류는 교사 모델의 출력을 작은 학생 모델의 목표로 사용해 모델 동작을 전달한다[3]. LIT는 교사의 중간 표현을 학생 블록의 학습 입력으로 사용한다[4]. 이 연구는 학습된 표현을 재사용하되 인코더를 추론 경로에 남긴다. AnomalyLLM은 교사와 학생의 특징 불일치를 탐지에 사용하지만[5], 이 연구는 원본 복원값을 적합하고 기존의 시간·주파수 점수 공식을 유지한다.

SqueezeMe는 3차원 인체 아바타의 자세별 보정값을 만드는 합성곱 신경망 복원기를 선형 최소제곱 변환으로 대체한다[6]. 이 연구에서는 출력이 이상 점수를 결정하므로, 원본 출력의 근사 정확도와 레이블 기준 탐지 품질을 구분한다.

## Ⅲ. 연구 방법론

### 3.1 전체 흐름과 대체 경계

원본 CATCH의 같은 순전파에서 수집한 인코더 특징과 원본 복원값의 대응을 공유 선형 복원기에 적합한다. 추론에서는 정규화, 인코더, 역정규화와 점수 계산을 유지하고 후단만 바꾼다. 이 구성을 선형 대체 모델이라 한다. 그림 1은 두 추론 경로와 계수 적합의 관계다.

한 번에 처리하는 연속 관측 구간을 입력 창이라 한다. 길이 192인 창에서 얻은 채널별 특징 \(h\in\mathbb{R}^{92}\)를 공유 선형 복원기가 192개 시점의 출력으로 직접 바꾼다. 대체 범위는 원본의 특징 확장 직전부터 역정규화 직전까지로, 실수부·허수부 투영, 두 복원 헤드, 역 푸리에 변환과 시간 신호 결합을 포함한다. 인코더 가중치는 고정하지만, 특징은 추론 때 입력과 확률적 채널 마스크에서 새로 계산한다.

원자료에 학습 분할로 적합한 스케일러를 적용한 입력을 \(X\)라 한다. 가역 인스턴스 정규화(RevIN)는 창별 평균과 표준편차 기반 통계로 입력을 정규화하고 복원 후 같은 통계를 되돌린다[7]. 정규화 입력 \(\widetilde X\), 원본 복원값 \(y_T\), 대체 출력 \(y_S\)는 같은 RevIN 공간에 놓인다. 역 RevIN을 거친 복원값 \(\widehat X\)는 스케일러가 적용된 입력 \(X\)와 같은 공간으로 돌아간다.

![그림 1. CATCH 복원 후단의 공유 선형 대체 구조](../../generated-images/ig_0b85227f83fd61eb016adf7767545087d0b4e902d3e34bddbf.png)

**그림 1. 원본 CATCH와 공유 선형 복원기의 대체 구조.** 위의 두 경로는 추론, 하단은 계수 적합 과정을 나타낸다.

**Fig. 1. Original and shared-linear reconstruction paths of CATCH.**

### 3.2 공유 선형 복원기의 적합

공유 선형 복원기는 원본 헤드의 채널 공유 방식을 따라 같은 계수 \(W,b\)를 적용한다. 창 \(i\), 마스크 상태 \(r\), 채널 \(c\)의 출력은 다음과 같다.

\[
y_{S,i,r,c}=Wh_{i,r,c}+b,\quad
W\in\mathbb{R}^{192\times92},\quad b\in\mathbb{R}^{192}.
\]

학습 자료에서 수집한 \(N\)개 예제의 특징 행렬을 \(H\in\mathbb{R}^{N\times92}\), 원본 복원값 행렬을 \(Y\in\mathbb{R}^{N\times192}\)라 한다. 릿지 회귀[8]로 다음 목적함수를 최소화한다. \(\mathbf{1}\)은 원소가 모두 1인 \(N\)차원 벡터, \(\|\cdot\|_F\)는 Frobenius 노름, \(\alpha\)는 규제 계수다. 편향은 규제하지 않는다.

\[
\min_{W,b}\|HW^\top+\mathbf{1}b^\top-Y\|_F^2+\alpha\|W\|_F^2.
\]

계수 적합에는 학습 자료만 사용한다. 공유 선형 복원기의 파라미터는 17,856개이며, 유지한 인코더의 36,364개를 포함한 전체는 54,220개다.

### 3.3 목표·용량 대조와 이상 점수

입력 복원 대조는 같은 특징 행렬 \(H\), 선형 구조와 규제를 사용하고 목표만 해당 창·채널의 \(\widetilde X\)로 바꾼다. 비선형 대체 모델은 원본 복원값을 목표로 선형 출력에 잔차 신경망을 더한다. 이 모델의 학습 상태는 검증 자료의 원본 복원값에 대한 평균제곱오차(MSE)가 가장 작을 때로 선택한다. 연속된 선형층만 합치고 비선형 연산은 유지하는 행렬 합성 대조도 두어, 단순한 연산 재배열과 후단 대체를 구분한다.

모든 구성은 역정규화 후 시간 제곱오차 \(e_{i,t,c}=(X_{i,t,c}-\widehat X_{i,t,c})^2\)와 주파수 오차 \(f_{i,t,c}\)를 사용한다. 후자는 겹치는 시간 구간에서 입력과 복원값의 주파수 성분 차이를 시점별로 집계한 값이다. 원본과 같은 최종 점수는 채널 수 \(C\)에 대해 \(\frac{1}{C}\sum_c(e_{i,t,c}+0.05f_{i,t,c})\)다.

## Ⅳ. 실험 및 결과 분석

### 4.1 실험 환경과 비교 대상

표 1은 CalIt2의 입실·퇴실 흐름을 시간순으로 정렬한 자료와 실행 환경이다. 스케일러는 학습 분할에만 적합했고, 원본 CATCH는 한 번 학습했다. 다섯 비교군은 적합 후 가중치를 고정하고 같은 세 추론 난수 조건에서 평가했다.

**표 1. 자료와 실험 환경.**

**Table 1. Dataset and experimental settings.**

| 항목 | 설정 |
|---|---|
| 자료 | CalIt2, 5,040시점·입실 및 퇴실 2채널; 레이블은 특징에서 제외 |
| 시간순 분할 | 학습 2,016점 / 검증 504점 / 시험 2,520점 |
| 입력 창 | 길이 192, 이동 간격 1 |
| 추론 장비 | NVIDIA RTX A6000, 배치 128 |
| 비용 측정 | 비교군당 워밍업 1회 후 추론 조건당 전체 호출 1회 |

### 4.2 평가 절차와 측정 범위

원본 CATCH의 절차에 따라 학습 점수와 무레이블 시험 점수를 합친 분포의 97백분위수를 임계값으로 사용했다. 시험 레이블은 교정에 사용하지 않는다. 전체 예측 호출은 전처리, 학습·조밀한 시험 창의 임계값 교정, 최종 시험 점수·예측과 길이 정렬을 포함하며, 모델 적재·학습·지표 계산은 제외한다. 시간은 세 조건 중앙값, 메모리는 상주 모델을 포함한 최대 GPU 할당량의 세 조건 최대값이다.

탐지 평가는 마지막 24개 점수·예측의 0 패딩을 포함한 2,520시점, 복원 MSE 평가는 패딩을 제외한 실제 2,496시점을 사용한다. AUROC·AP는 점수 순위 지표이고 F1은 시점별 정밀도·재현율의 조화평균이다. Aff-F1은 이상 구간과 예측 구간의 시간적 근접성을 평가하는 affiliation 정밀도·재현율의 조화평균이다[9]. 임계값은 F1·Aff-F1에만 사용한다. 이상 구간 일부의 검출을 구간 전체로 확장하는 point adjustment는 적용하지 않았다. 지표는 각 조건에서 계산한 뒤 산술평균하며 점수를 앙상블하지 않는다.

전 지표 비악화는 각 조건에서 AUROC·AP·F1·Aff-F1의 원본 대비 하락폭이 모두 \(10^{-6}\) 이하인지 확인하는 수치 기준이다. 기준 충족 수와 감소율은 반올림 전 값으로 계산했다.

### 4.3 호출 비용과 탐지 품질

원본 CATCH의 두 복원 헤드는 전체 837,423,724개 파라미터의 99.91%를 차지했다. 별도의 128개 창 구성 요소별 GPU 계측에서 두 헤드의 시간 비중은 76.33%였다. 표 2는 이 후단을 대체한 전체 호출의 비용과 품질을 함께 비교한다.

**표 2. 복원 후단 대체의 호출 비용과 탐지 품질.** 기준 충족은 전 지표 비악화를 만족한 조건 수다.

**Table 2. Prediction-call cost and detection quality of reconstruction alternatives.**

| 비교군 | 시간(s) | GPU 메모리(MiB) | AUROC | AP | F1 | Aff-F1 | 기준 충족 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 원본 CATCH | 1.279 | 3333.2 | 0.762 | 0.097 | 0.153 | 0.826 | 3/3 |
| 행렬 합성 대조 | 1.032 | 2281.5 | 0.762 | 0.097 | 0.153 | 0.826 | 3/3 |
| 선형 대체 모델 | 0.501 | 132.9 | 0.762 | 0.097 | 0.156 | 0.844 | 1/3 |
| 비선형 대체 모델 | 0.519 | 133.5 | 0.762 | 0.097 | 0.153 | 0.835 | 1/3 |
| 입력 복원 대조 | 0.502 | 132.9 | 0.659 | 0.065 | 0.119 | 0.718 | 0/3 |

선형 대체 모델의 전체 파라미터는 54,220개로 줄었고, 호출 시간은 60.8%, 최대 GPU 할당 메모리는 96.0% 감소했다. 행렬 합성 대조의 시간 감소율은 19.3%였으며, 네 탐지 지표는 각 조건에서 원본과 같았다.

선형 대체 모델의 조건 평균은 원본에 근접했지만 전 지표 비악화 기준은 세 조건 중 한 조건에서만 충족했다. 조건 1에서는 AP가 약 0.017%p, F1이 약 1.05%p 하락했고, 조건 2에서도 AP가 약 0.017%p 하락했다. 오프라인 예측의 한 이상 구간에서는 최초 양성 위치도 원본보다 한 시점 뒤로 이동했다.

### 4.4 복원 목표와 추가 용량의 효과

같은 특징·선형 구조·릿지 조건에서 선형 대체 모델은 입력 복원 대조보다 네 탐지 지표가 세 조건 모두 높았고, 평균 AUROC 차이는 약 10.3%p였다. 반면 정규화 입력에 대한 전체 MSE는 입력 복원 대조가 0.380으로 선형 대체 모델의 0.759보다 낮았다. 표 3은 정상·이상 시점을 나누어 이 차이를 보여준다.

**표 3. 복원 목표별 정상·이상 입력 MSE.** RevIN 공간의 조건 평균이며, 낮을수록 입력에 가깝다.

**Table 3. Normal and anomalous input MSE by fitting target.**

| 비교군 | 정상 | 이상 |
|---|---:|---:|
| 선형 대체 모델 | 0.726 | 1.835 |
| 입력 복원 대조 | 0.371 | 0.667 |

입력에 더 가까운 복원이 탐지 지표의 향상으로 이어지지는 않았다. 정답의 연속 양성 구간 13개 중 한 시점 이상을 양성으로 예측한 구간도 세 조건 각각에서 선형 대체 모델 9개, 입력 복원 대조 6개였다. 이 비교는 원본 복원값을 학습 목표로 삼는 선택을 뒷받침한다.

비선형 대체 모델은 원본 복원값에 대한 MSE를 선형 대체 모델의 약 \(1.5\times10^{-3}\)에서 \(5.1\times10^{-4}\)로 약 3분의 1로 낮췄다. 그러나 표 2의 탐지 지표는 일관되게 개선되지 않았고 전 지표 비악화 기준도 같은 1/3조건에서 충족했다. 이 비용·품질 비교에 따른 선형 대체 모델의 선택은 시험 결과를 확인한 뒤의 탐색적 판단이다.

## Ⅴ. 결론 및 향후 과제

이 CATCH 구성에서 공유 선형 복원기는 전체 예측 호출 시간을 60.8%, 최대 GPU 할당 메모리를 96.0% 줄였다. 네 탐지 지표의 조건 평균은 원본에 근접했으나, 전 지표 비악화는 한 조건에서만 충족해 모든 조건의 품질 보존에는 이르지 못했다. 같은 크기의 입력 복원 대조보다 높은 탐지 지표와 추가 용량에서 일관된 탐지 개선이 없었던 결과는 원본 복원값을 학습하는 저비용 선형 대체를 뒷받침한다.

이 결과는 CalIt2와 한 번 학습한 원본 CATCH의 탐색적 비교다. 시험 점수는 무레이블 임계값 교정에, 시험 결과는 구성 선택과 사후 분석에 재사용했다. 후속 과제는 다른 자료와 독립 학습 모델을 미사용 시험 구간에서 평가해 선형 대체가 성립하는 조건을 확인하고, 처음부터 작은 복원기와 인코더를 함께 학습하는 방법과 총비용을 비교하는 것이다.

## 참고문헌

[1] X. Wu, X. Qiu, Z. Li, Y. Wang, J. Hu, C. Guo, H. Xiong, and B. Yang, “CATCH: Channel-Aware multivariate Time Series Anomaly Detection via Frequency Patching,” Proc. International Conference on Learning Representations, arXiv:2410.12261v3, 2025.

[2] J. Hutchins, “CalIt2 Building People Counts” [Dataset], UCI Machine Learning Repository, 2006.

[3] G. Hinton, O. Vinyals, and J. Dean, “Distilling the Knowledge in a Neural Network,” arXiv preprint arXiv:1503.02531, March 2015.

[4] A. Koratana, D. Kang, P. Bailis, and M. Zaharia, “LIT: Learned Intermediate Representation Training for Model Compression,” Proc. 36th International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 97, pp. 3509–3518, June 2019.

[5] C. Liu, S. He, Q. Zhou, S. Li, and W. Meng, “Large Language Model Guided Knowledge Distillation for Time Series Anomaly Detection,” Proc. Thirty-Third International Joint Conference on Artificial Intelligence, pp. 2162–2170, August 2024.

[6] F. Iandola, S. Pidhorskyi, I. Santesteban, D. Gupta, A. Pahuja, N. Bartolovic, F. Yu, E. Garbin, T. Simon, and S. Saito, “SqueezeMe: Mobile-Ready Distillation of Gaussian Full-Body Avatars,” arXiv preprint arXiv:2412.15171v4, June 2025.

[7] T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi, and J. Choo, “Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift,” Proc. International Conference on Learning Representations, 2022.

[8] A. E. Hoerl and R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” Technometrics, vol. 12, no. 1, pp. 55–67, February 1970.

[9] A. Huet, J. M. Navarro, and D. Rossi, “Local Evaluation of Time Series Anomaly Detection Algorithms,” Proc. 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp. 635–645, August 2022.
