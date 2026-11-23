# 공유 선형 복원기를 이용한 CATCH의 추론 비용 감소

## Reducing CATCH Inference Cost with a Shared Linear Reconstructor

### 초록

이 연구는 학습된 CATCH의 특징 추출부와 이상 점수 계산을 유지하면서 복원 후단을 공유 선형 복원기로 대체한다. 정규화 공간의 원본 복원값을 목표로 릿지 회귀로 계수를 구하고, CalIt2에서 원본 CATCH와 대체 모델의 추론 비용 및 탐지 성능을 비교한다. 분석한 구성에서 전체 예측 호출 시간은 60.8%, 최대 GPU 할당 메모리는 96.0% 감소했으며, 평균 탐지 성능은 원본과 유사한 수준을 유지했다.

**주제어:** 다변량 시계열, 이상 탐지, 추론 효율화, 복원 모델, 지식 증류, 릿지 회귀

### Abstract

This study replaces the reconstruction backend of a trained CATCH model with a shared linear reconstructor while retaining its feature extractor and anomaly scoring. The coefficients are fitted by ridge regression to the original reconstructions in normalized space, and the replacement model is compared with the original CATCH on CalIt2 in terms of full prediction-call time, peak allocated GPU memory, and detection metrics. In the evaluated configuration, full prediction-call time decreased by 60.8% and peak allocated GPU memory decreased by 96.0%, while mean detection performance remained at a level similar to that of the original model.

**Keywords:** multivariate time series, anomaly detection, inference efficiency, reconstruction, knowledge distillation, ridge regression

## Ⅰ. 서론

시계열 이상 탐지는 시간에 따른 데이터에서 정상과 다른 변화를 식별하는 기술로, 서버 자원 사용량이나 산업 설비 센서 데이터 등에 활용된다[1]. 다변량 시계열에서는 변수 간 관계와 반복적 변화의 주파수 특성을 함께 분석하는 방법이 연구되어 왔다[2]. 복원 기반 탐지는 학습한 특징으로 입력을 재구성하고, 관측값과 복원값의 차이로 이상을 판단한다[1]. 새로운 입력마다 특징 추출과 복원 연산이 반복되므로 탐지 성능뿐 아니라 추론 시간과 메모리 사용량도 함께 고려해야 한다.

CATCH는 주파수 특성과 채널(변수) 간 관계를 학습하는 복원 기반 모델이다[2]. 그러나 이 연구에서 분석한 구현에서는 전체 파라미터의 99.91%가 특징을 복원값으로 변환하는 두 복원 헤드에 집중되어 있었다. 별도 GPU 계측에서도 두 헤드가 모델 순전파와 이상 점수 계산 시간의 76.33%를 차지하였다. 이는 복원 후단의 높은 계산 비용을 보여주지만, 복잡한 복원 연산이 탐지 성능 유지에 반드시 필요한지는 명확하지 않다.

학습된 주파수·채널 특징을 활용하면 작은 선형 복원기로도 기존 복원값을 근사할 가능성이 있다. 이때 원본의 특징 추출부와 점수 계산을 유지하면 새 탐지기를 설계하는 대신 복원 후단의 변경에 따른 효과를 분리해 확인할 수 있다. 그러나 복원값은 이상 점수 계산에 사용되므로 구조를 단순화하면 탐지 성능이 달라질 수 있다. 이상 데이터까지 작은 오차로 복원하면 정상과 구분하기 어려울 수도 있다[1]. 따라서 복원 경로 단순화가 추론 비용과 탐지 성능에 미치는 영향을 평가해야 한다.

이 연구에서는 CATCH의 학습된 특징 추출부를 유지하고, 복원 후단을 여러 채널에 같은 변환을 적용하는 공유 선형 복원기로 대체한다. 정규화 공간의 CATCH 복원값을 목표로 릿지 회귀[3]로 계수를 구하고, 원본 CATCH와 비교해 복원 후단 대체의 효과를 평가한다. CalIt2 데이터셋[4]에서 추론 시간, GPU 메모리 사용량 및 탐지 성능을 측정해 비용 절감과 성능 유지 수준을 확인한다.

## Ⅱ. 관련 연구

### 2.1 복원 기반 시계열 이상 탐지

USAD는 특징 추출부인 인코더를 공유하는 두 오토인코더를 적대적으로 학습해 다변량 시계열의 이상을 탐지한다[1]. 복원 기반 탐지는 정상과 이상의 복원 오차 차이에 의존하므로, 이상까지 작은 오차로 복원하면 구분하기 어려울 수 있다[1].

CATCH는 주파수 축의 작은 구간을 묶은 주파수 패치별로 채널 관계를 학습하고, 시간·주파수 영역의 복원 오차로 이상 점수를 계산한다[2]. 복원 후단을 변경하면 점수도 달라질 수 있어 추론 비용과 탐지 성능을 함께 평가해야 한다.

### 2.2 교사 모델의 표현과 출력을 활용한 경량화

지식 증류는 큰 모델(교사)의 출력이나 중간 표현을 작은 모델(학생)의 학습에 활용한다. Hinton 등은 교사의 클래스 확률을 이용했고[5], LIT는 중간 표현으로 더 얕은 학생 모델을 학습했다[6]. 이 연구는 기존 CATCH를 교사 모델로 활용하고, 학습된 특징 추출부를 유지하면서 교사 모델의 복원값을 작은 복원기의 학습 목표로 사용한다.

SqueezeMe는 인체 아바타의 자세 보정값을 생성하는 신경망 디코더를 주성분분석(PCA)과 최소제곱 기반 선형 모델로 근사한다[7]. 이는 선형 디코더 대체 사례지만 이상 탐지 성능은 다루지 않는다. 이 연구는 CATCH의 복원 후단을 선형 모델로 대체해 추론 비용과 탐지 성능을 함께 평가한다.

### 2.3 지식 증류 기반 시계열 이상 탐지

AnomalyLLM은 대규모 언어 모델 기반 교사의 특징을 학생이 모방하도록 학습하고, 두 모델의 특징 차이를 이상 점수로 사용한다[8]. 반면 이 연구는 CATCH의 복원값을 학습 목표로 사용하되, 입력과 복원값의 시간·주파수 오차를 결합하는 기존 점수 계산을 유지한다. 이를 통해 복원 후단 대체에 따른 추론 비용과 탐지 성능의 변화를 평가한다.

## Ⅲ. 연구 방법

### 3.1 공유 선형 복원기 기반 복원 경로

원본 CATCH는 주파수·채널 특징을 추출한 뒤 복원 후단에서 시계열을 재구성한다. 이 연구는 특징의 차원을 늘리는 연산부터 역정규화 직전까지를 공유 선형 복원기로 대체한다(그림 1). 실수부·허수부 변환, 두 복원 헤드, 역 푸리에 변환과 시간 신호 결합 대신, 추출된 특징에서 시계열 복원값을 직접 생성한다. 이 복원기를 적용한 전체 모델을 대체 모델(Linear)이라 한다.

특징 추출부의 가중치는 고정하되 입력마다 특징을 계산한다. 주파수 패치 안에서 채널 간 정보 교환을 선택하는 확률적 채널 마스크도 유지한다. 따라서 변경되는 부분은 추출된 특징을 복원값으로 바꾸는 후단이다.

입력 스케일러는 학습 자료의 통계로 입력 크기를 조정한다. 이후 가역 인스턴스 정규화(RevIN)는 각 입력 창의 채널별 평균과 표준편차로 입력을 정규화하고, 복원 후 같은 통계로 역정규화한다[9]. 이 두 정규화 절차는 원본과 동일하게 유지한다. 선형 복원기는 RevIN 정규화 공간의 원본 복원값을 학습하며, 역정규화 후에는 스케일러가 적용된 입력과 복원값을 비교해 이상 점수를 계산한다.

![Fig. 1. Original and shared-linear reconstruction paths of CATCH](../../generated-images/ig_0b85227f83fd61eb016adf7767545087d0b4e902d3e34bddbf.png)

**그림 1. CATCH 복원 구조 비교**  
**Fig. 1. CATCH Reconstruction Architectures**

### 3.2 공유 선형 복원기의 적합 및 추론 절차

학습 자료의 각 입력 창에서 채널별 특징을 추출한다. 입력 창·채널·마스크 상태가 정해진 하나의 예제를 *j*로 표시하면, 특징 *h_j*로부터 대체 복원값 *y_S,j*를 다음과 같이 계산한다.

![Equation 1. Shared linear reconstruction: y_S,j = W h_j + b.](math/linear-reconstruction.png)

*W*는 92차원 특징을 192시점 복원값으로 변환하는 192 × 92 행렬이고, *b*는 192차원 편향이다. 원본 복원 헤드와 같이 모든 채널에 같은 *W*와 *b*를 적용한다.

학습 목표 *y_T,j*는 동일한 입력 창·채널·마스크 상태에서 원본 CATCH가 생성한 RevIN 정규화 공간의 복원값이다. 아래 첨자 *T*와 *S*는 각각 원본 CATCH와 대체 복원기를 뜻한다. *N*개의 특징·목표 쌍에 대해 다음 릿지 회귀[3]로 계수를 구한다.

![Equation 2. Minimize the sum of squared reconstruction errors plus alpha times the squared Frobenius norm of W; the bias is not penalized.](math/ridge-objective.png)

첫 항은 원본과 대체 복원값 사이의 제곱오차 합이며, 둘째 항은 *W* 원소의 제곱합에 대한 규제다. 편향 *b*는 규제하지 않는다. 규제 강도 *α*는 학습 특징에서 차원별 평균을 뺀 뒤 계산한 차원별 제곱합 평균(하한 10⁻¹²)에 고정 비율 10⁻⁴를 곱해 정했다. 계수 적합에는 학습 자료만 사용하고 이상 레이블은 사용하지 않았으며, 검증·시험 지표에 따른 규제값 탐색도 하지 않았다.

추론에서는 새 입력의 특징에 선형 계수를 적용하고 복원값을 역정규화한다. 이상 점수는 시간 영역의 제곱오차에 국소 주파수 오차의 0.05배를 더한 뒤 채널별로 평균해 구한다. 국소 주파수 오차는 짧은 시간 구간별로 입력과 복원값의 주파수 성분 차이를 집계한 값이며, 두 오차의 계산과 가중치는 원본과 동일하다.

## Ⅳ. 실험 및 평가

### 4.1 실험 설계

CalIt2는 UC Irvine 캠퍼스의 CalIt2 건물 정문에서 15주 동안 수집한 출입 인원수 자료로, 30분 단위의 입실·퇴실 인원을 각각 기록한다. 회의 등 행사에 따른 평소보다 높은 출입량을 식별하기 위해 제공된 자료다[4]. 본 실험에서는 CATCH의 공개 평가 자료에 포함된 CalIt2와 시점별 정상·이상 레이블을 사용했다.

입실·퇴실 두 흐름을 같은 시각에 정렬해 5,040시점의 2채널 시계열로 구성하고, 레이블은 입력 특징에서 제외했다. 시간순으로 학습 2,016시점, 검증 504시점, 시험 2,520시점으로 나눴으며, 입력 스케일러는 학습 자료에만 적합했다. 입력 창은 연속된 192시점으로 구성하고, 학습과 임계값 산출에서는 창을 1시점씩 이동시켰다.

원본 CATCH와 대체 모델은 같은 학습된 특징 추출부를 사용하고 복원 후단만 다르게 구성했다. 두 모델의 가중치를 고정한 채 채널 마스크의 난수 상태를 세 가지로 바꾸어 추론 변동을 비교했으며, 각 조건에서 두 모델에 동일한 난수 상태를 적용했다. 표 1의 환경에서 단일 GPU·배치 크기 128·단정밀도로 실행하고, OpenMP와 MKL 스레드 수는 각각 1로 설정했다.

**표 1. 실험 환경 구성**  
**Table 1. Experimental Environment Configuration**

| Component | Specification |
|---|---|
| Operating system | Ubuntu 22.04.5 LTS |
| Python runtime | Python 3.10.12 |
| Framework / CUDA | PyTorch 2.14.1+cu130; CUDA build 13.0 |
| CPU | 2 × Intel Xeon Silver 4210R @ 2.40 GHz |
| GPU used | 1 × NVIDIA RTX A6000; 47.99 GiB |
| Host RAM | 125.51 GiB |

*Note. GPU model/use and PyTorch: archived records; other values: current checks. GPU/RAM capacities are device-/OS-reported.*

선형 계수는 학습 자료만으로 구했지만, 공유 선형 복원기를 주요 비교 대상으로 선택한 판단에는 여러 복원 후보의 시험 성능과 추론 비용을 사용했다. 따라서 본 평가는 시험 자료를 구성 선택과 성능 평가에 함께 사용한 탐색적 비교다.

### 4.2 평가 지표 및 분석 기준

추론 비용은 전체 예측 호출 시간과 최대 GPU 할당 메모리로 평가한다. 전체 예측 호출은 전처리, 임계값 설정, 시험 점수·예측 생성과 출력 길이 정렬을 포함하며, 모델 적재·학습·평가 지표 계산은 제외한다. 각 모델을 한 차례 미리 실행한 뒤 세 추론 조건에서 각각 한 차례 측정했다. 호출 시간은 세 측정값의 중앙값으로, 메모리는 모델과 연산 중간 결과를 포함한 최대 GPU 할당량의 세 조건 중 최댓값으로 요약했다.

각 모델의 임계값은 학습·시험 점수를 합친 분포의 97백분위수로 설정하고, 이를 초과한 시점을 이상으로 판정했다. 시험 점수 분포는 사용하지만, 시험 레이블은 임계값 설정에 사용하지 않는다.

시험 구간의 최종 점수와 예측은 겹치지 않는 입력 창으로 생성했다. 완전한 입력 창에 포함되지 않는 마지막 24시점은 원본 절차에 따라 점수·예측을 0으로 채워 평가에 포함했다. 이상 구간의 일부 탐지를 전체 구간 탐지로 보정하는 point adjustment는 적용하지 않았다.

탐지 성능은 AUROC·AP·F1·Aff-F1으로 평가했다. AUROC는 이상 시점이 정상 시점보다 높은 점수를 받는 정도를 나타내고, AP는 재현율 증가량으로 가중평균한 정밀도다. F1은 시점별 정밀도와 재현율의 조화평균이며, Aff-F1은 정답·예측 이상 구간의 시간적 거리를 반영하는 affiliation 정밀도·재현율의 조화평균이다[10]. F1과 Aff-F1에는 임계값으로 얻은 판정을 사용하고, 각 지표는 세 추론 조건의 산술평균으로 제시했다.

### 4.3 실험 결과 분석

대체 모델은 전체 예측 호출 시간을 60.8%, 최대 GPU 할당 메모리를 96.0% 줄이면서 평균 탐지 성능을 원본과 유사한 수준으로 유지했다(그림 2, 표 2).

![Fig. 2. Prediction-call cost of CATCH and Linear](figures/cost-comparison-v5.png)

**그림 2. 전체 예측 호출 시간과 최대 GPU 할당 메모리 비교**  
**Fig. 2. Full Prediction-Call Time and Peak Allocated GPU Memory**

**표 2. 이상 탐지 성능**  
**Table 2. Detection Performance**

| Model | AUROC ↑ | AP ↑ | F1 ↑ | Aff-F1 ↑ |
|---|---:|---:|---:|---:|
| CATCH | 0.7615 | 0.0966 | 0.153 | 0.826 |
| **Linear** | 0.7621 | 0.0965 | 0.156 | 0.844 |

*Note. Means over three inference-randomization conditions.*

다만 일부 추론 조건에서 AP·F1이 원본보다 낮았고, 시험 자료의 한 이상 구간에서는 최초 이상 판정 위치가 원본보다 한 시점 뒤에 나타났다. 평균 탐지 성능이 유사하더라도 개별 조건의 지표와 판정 시점은 달라질 수 있음을 보여준다.

## Ⅴ. 결론 및 향후 과제

학습된 CATCH의 복원 후단을 공유 선형 복원기로 대체한 결과, CalIt2에서 원본 대비 전체 예측 호출 시간은 60.8%, 최대 GPU 할당 메모리는 96.0% 감소했으며, 평균 탐지 성능은 원본과 유사한 수준을 유지했다.

현재 결과는 CalIt2에서 학습한 하나의 CATCH 모델을 기준으로 한 탐색적 비교다. 향후에는 구성 선택에 사용하지 않은 시험 자료에서 다른 데이터셋과 독립적으로 학습한 모델을 평가할 필요가 있다. 처음부터 작은 복원기와 특징 추출부를 함께 학습하는 방법과의 학습·추론 비용 비교도 남은 과제다.

## 참고문헌

[1] J. Audibert, P. Michiardi, F. Guyard, S. Marti, and M. A. Zuluaga, “USAD: UnSupervised Anomaly Detection on Multivariate Time Series,” Proc. 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2020. DOI: 10.1145/3394486.3403392.

[2] X. Wu, X. Qiu, Z. Li, Y. Wang, J. Hu, C. Guo, H. Xiong, and B. Yang, “CATCH: Channel-Aware multivariate Time Series Anomaly Detection via Frequency Patching,” Proc. International Conference on Learning Representations, arXiv:2410.12261v3, 2025.

[3] A. E. Hoerl and R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” Technometrics, vol. 12, no. 1, pp. 55–67, 1970. DOI: 10.1080/00401706.1970.10488634.

[4] J. Hutchins, “CalIt2 Building People Counts” [Dataset], UCI Machine Learning Repository, 2006. DOI: 10.24432/C5NG78.

[5] G. Hinton, O. Vinyals, and J. Dean, “Distilling the Knowledge in a Neural Network,” arXiv:1503.02531, 2015.

[6] A. Koratana, D. Kang, P. Bailis, and M. Zaharia, “LIT: Learned Intermediate Representation Training for Model Compression,” Proc. 36th International Conference on Machine Learning, PMLR, vol. 97, pp. 3509–3518, 2019.

[7] F. Iandola, S. Pidhorskyi, I. Santesteban, D. Gupta, A. Pahuja, N. Bartolovic, F. Yu, E. Garbin, T. Simon, and S. Saito, “SqueezeMe: Mobile-Ready Distillation of Gaussian Full-Body Avatars,” arXiv:2412.15171v4, 2025.

[8] C. Liu, S. He, Q. Zhou, S. Li, and W. Meng, “Large Language Model Guided Knowledge Distillation for Time Series Anomaly Detection,” Proc. Thirty-Third International Joint Conference on Artificial Intelligence, pp. 2162–2170, 2024. DOI: 10.24963/ijcai.2024/239.

[9] T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi, and J. Choo, “Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift,” Proc. International Conference on Learning Representations, 2022.

[10] A. Huet, J. M. Navarro, and D. Rossi, “Local Evaluation of Time Series Anomaly Detection Algorithms,” Proc. 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp. 635–645, 2022.
