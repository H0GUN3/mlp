# CATCH의 복원 경로 분석과 선형 대체를 통한 추론 효율화

## Inference Efficiency through Reconstruction-Path Analysis and Linear Replacement in CATCH

### 요약

다변량 시계열 이상 탐지에서는 탐지 품질과 함께 추론 계산량을 고려해야 한다. 이 연구는 CATCH의 주파수·채널 특징에서 시간 신호를 복원하는 경로를 분석하고, 학습된 인코더 가중치와 이상 점수 계산을 보존하면서 복원 후단을 공유 선형 복원기로 대체했다. 건물 입실·퇴실 인원수 시계열에서 채널당 92개 특징을 192시점 정규화 시간 출력으로 사상하고, 원본 모델의 복원값을 목표로 중심화 릿지 회귀를 적용했다. 임계값 교정과 전체 시험 자료 처리를 포함한 전체 예측 호출 시간은 1.28초에서 0.50초로 60.8%, 최대 GPU 할당 메모리는 3,333.2 MiB에서 132.9 MiB로 96.0% 감소했다. 평균 AUROC는 원본과 선형 모델 모두 0.762로 유사했다. 같은 특징과 선형 구조에서 입력을 목표로 적합한 대조의 AUROC는 0.659였으며, 교사 목표는 같은 학습 가중치에서 마스크 난수만 달리한 세 추론 조건 모두에서 네 탐지 지표가 높았다. 비선형 용량을 추가하면 교사 복원 근사는 개선됐지만 모든 탐지 지표가 개선되지는 않았다. 원본 대비 엄격한 전 지표 비악화 기준은 세 조건 중 한 조건에서만 충족했다. 결과는 이 설정에서 학습된 특징과 점수 계산을 재사용하는 복원 후단 대체의 비용 절감 효과와 학습 목표 선택의 중요성을 보여준다.

**주제어:** 다변량 시계열, 이상 탐지, 추론 효율화, 복원 경로, 지식 증류, 릿지 회귀

### Abstract

Multivariate time-series anomaly detection requires both detection quality and computational efficiency. This study analyzes the reconstruction path of CATCH and replaces its reconstruction backend with a shared linear decoder while retaining the trained encoder weights and anomaly scoring procedure. On a building entrance/exit people-count time series, the decoder maps 92 features per channel to 192 normalized temporal outputs and is fitted by centered ridge regression to the original model's reconstructions. Runtime for the complete prediction call, including threshold calibration and full test-set processing, decreased by 60.8%, from 1.28 s to 0.50 s, and peak allocated GPU memory decreased by 96.0%, from 3,333.2 MiB to 132.9 MiB. Mean AUROC was 0.762 for both the original and linear models. An input-target control with the same features and linear architecture achieved an AUROC of 0.659; the teacher-target model outperformed it on all four detection metrics under each of three inference conditions that varied only the mask randomness while retaining the same trained weights. Additional nonlinear capacity improved teacher reconstruction fidelity but did not improve every detection metric. The strict all-metric non-degradation criterion relative to the original model held under only one of the three conditions. These results demonstrate the computational benefit of replacing the reconstruction backend in this configuration and the importance of choosing the reconstruction target.

**Keywords:** multivariate time series, anomaly detection, inference efficiency, reconstruction path, knowledge distillation, ridge regression

## Ⅰ. 서론

다변량 시계열 이상 탐지는 함께 측정한 변수의 시간 변화와 변수 사이 관계를 이용해 평소와 다른 상태를 찾는다. 여기서 채널은 측정 변수 하나를, 입력 창은 모델에 넣는 연속 관측 구간을 뜻한다. 여러 변수를 반복해서 감시하는 시스템에서는 탐지 품질뿐 아니라 예측을 수행하는 시간과 메모리도 중요하다. 입력과 복원값의 차이를 이용하는 복원 기반 탐지기는 특징을 추출하는 계산과 그 특징을 시간 신호로 되돌리는 계산으로 나누어 살펴볼 수 있다.

CATCH는 주파수 패치 안에서 채널 관계를 학습하고 시간 및 주파수 복원 오차를 결합하는 다변량 시계열 이상 탐지 모델이다[1]. 이 연구가 분석한 설정에서는 특징 추출부인 인코더가 채널당 92개 특징을 만들지만, 이후 복원 경로는 이를 큰 중간 표현으로 확장한다. 구조와 실행 기록을 확인한 결과, 두 복원 헤드에 전체 파라미터의 99.91%가 있었고 별도 128창 배치의 GPU 추론 시간 중 76.33%가 소요됐다. 따라서 학습된 특징을 추출하는 앞단과 비용이 집중된 복원 후단을 구분해 평가할 필요가 있다.

연구 질문은 학습된 특징을 더 저렴한 복원 후단에 연결하면서 원본에 가까운 탐지 품질을 유지할 수 있는가이다. 교사는 원본 절차로 학습한 CATCH 전체 모델을, 학생은 그 인코더와 새 복원부를 결합한 모델을 뜻한다. 인코더를 고정한다는 것은 학습된 가중치를 유지한다는 의미이며, 특징값 자체는 입력 창과 인코더가 참조할 채널 관계를 선택하는 채널 마스크에 따라 달라진다. 같은 특징과 복원 구조에서도 관측 입력을 맞추는 목표와 교사의 복원값을 맞추는 목표는 다르므로 두 목표를 직접 비교한다.

이 연구는 학습된 인코더와 원본 점수 계산을 유지하고 복원 후단 전체를 공유 선형 복원기로 대체했다. 기여는 비용 집중 지점을 실제 구조와 계측으로 확인하고, 전체 예측 호출에서 대체 효과를 측정하며, 같은 선형 구조의 목표 대조와 비선형 용량 대조로 결과를 해석한 데 있다. 교사 목표 선형 모델은 원본과 유사한 평균 탐지 지표를 보이면서 호출 비용을 줄였고, 입력 목표 대조보다 높은 탐지 품질을 보였다.

## Ⅱ. 관련 연구

### 2.1 복원 기반 탐지와 평가

CATCH는 주파수 패치를 구성하고 채널 마스크와 채널 간 주의 연산을 통해 패치별 관계를 학습한다. 실수부·허수부의 복원 경로와 역 푸리에 변환을 거쳐 시간 신호를 얻으며, 시간 및 주파수 오차를 탐지 점수에 함께 사용한다[1]. 이 연구는 그 경로에서 인코더 특징과 최종 시간 출력 사이를 대체 경계로 정했다. RevIN은 입력 사례의 채널별 시간 평균과 분산으로 정규화하고 같은 통계로 출력을 되돌리는 방법이다[2]. 이 연구에서도 이 정규화 공간과 복원 후 점수 공간을 구분해 대체 경계를 설정한다.

평가 사례인 건물 입실·퇴실 인원수 시계열은 UCI CalIt2 Building People Counts 자료로, 30분 단위 입실·퇴실 흐름을 포함한다[3]. 이 자료를 두 채널로 정렬해 실제 대체 효과를 비교한다. 복원 오차로 얻은 점수는 개별 시점의 판별과 이상 구간 주변의 탐지를 함께 평가할 필요가 있다. 평가에는 순위 판별력을 나타내는 AUROC, 정밀도(경보 중 실제 이상 비율)와 재현율(실제 이상 중 포착 비율)의 관계를 요약하는 AP, 두 값의 점 단위 조화평균 F1을 사용한다. 이와 함께 사용하는 affiliation 정밀도·재현율은 이상 구간별 영역에서 예측과 정답 사이의 방향성 시간 거리를 확률로 변환해 평가한다[4]. 이 연구는 두 값의 조화평균인 Aff-F1도 보고해 점 단위 분류와 구간 주변의 탐지 결과를 함께 확인한다.

### 2.2 교사 목표 전달과 경량 복원

지식 증류는 교사의 출력 정보를 학생의 학습 목표로 전달하는 접근이다. Hinton 등의 방법은 온도 조절로 클래스별 분포를 완만하게 한 교사 예측 확률을 전달한다[5]. LIT는 학습 중 학생 블록에 교사의 이전 블록 표현을 입력하고 중간 표현 및 출력 손실을 결합한다[6]. 이 연구는 교사 인코더의 학습된 가중치를 유지한 상태에서 시간 복원값에 후단 회귀 계수를 적합한다. AnomalyLLM은 추론 시 교사와 학생 특징의 차이를 이상 점수로 사용한다[7]. 반면 이 연구에서는 교사의 시간 복원값이 학습 목표이며, 추론 점수는 입력과 학생 복원값의 시간·주파수 오차로 계산한다.

SqueezeMe는 사전학습한 합성곱 신경망이 만드는 3차원 인체 아바타 보정값을 선형 최소제곱 사상으로 근사한다[8]. 따라서 학습된 복원 경로를 선형 사상으로 대체하는 접근에는 선행 사례가 있다. 이 연구의 차이는 CATCH의 주파수·채널 인코더를 재사용하는 대체 경계, 시간·주파수 점수 계산의 보존, 같은 선형 구조에서의 목표 대조다. 계수 적합에는 상관된 설명 변수의 계수 추정을 규제하는 릿지 회귀를 사용한다[9]. 중심화, 다중 출력, 규제 강도와 수치 정밀도는 이 연구의 구현 조건으로 정했다.

## Ⅲ. 연구 구조 및 적용 방법

### 3.1 전체 구조

그림 1은 원본의 복잡한 복원 후단과 이를 대체한 선형 복원기를 비교하고, 유지되는 인코더와 점수 계산을 함께 보여준다.

![그림 1. CATCH의 복원 후단 대체 구조](../../generated-images/ig_0b85227f83fd61eb016ae0d90368f887d091348d6c5d30a6f3.png)

**그림 1. CATCH의 복원 후단 대체 구조.** 원본 경로에서는 학습된 인코더 뒤의 확장·복원 후단을 실행하고, 학생 경로에서는 이를 공유 선형 복원기로 대체한다. 인코더 가중치와 역 RevIN 및 점수 계산은 유지하며, 계수 적합 때만 교사 복원값을 사용한다. \(h\)는 채널당 92개 인코더 특징, \(y_T,y_S\)는 교사와 학생의 역 RevIN 전 정규화 시간 출력, \(W,b\)는 새로 적합한 선형 계수다. 같은 \(W,b\)를 두 채널에 적용하며 창 길이는 \(L=192\), 채널 수는 \(C=2\)다. 파형은 도식용 아이콘이며 실제 관측 파형이 아니다.

원자료에 학습 분할에서 적합한 스케일러를 적용한 값을 \(X\)라 한다. 창 \(i\), 채널 \(c\)의 평균과 수치 안정화 상수를 반영한 표준편차를 이용해 RevIN 정규화 입력 \(\widetilde X\)를 얻는다. 교사 목표 \(y_T\)는 이 정규화 공간의 시간 복원값이며 이상 점수가 아니다. 입력 목표 대조는 같은 공간의 \(\widetilde X\)를 사용한다. 학생 출력에 역 RevIN을 적용하면 스케일러 적용 공간의 복원값 \(\widehat X\)가 되며, 원래 인원수 단위로 바로 돌아가는 것은 아니다.

인코더는 길이 16, 이동 간격 8의 패치 23개를 처리한다. 패치당 4차원 출력을 연결한 \(h\)는 채널당 92차원이다. 원본 후단은 각 패치 표현을 512차원으로 확장해 채널당 11,776차원 표현을 만든 뒤 복원한다. 학생은 이 확장 및 복원 후단을 제거하고 \(h\)에서 길이 192의 시간 출력으로 직접 연결한다.

### 3.2 핵심 대체 설계와 계수 적합

채널 마스크 상태를 \(r\)라 할 때 공유 선형 복원기는 다음과 같다.

\[
y_{S,i,r,c}=Wh_{i,r,c}+b,\qquad
W\in\mathbb R^{192\times92},\quad b\in\mathbb R^{192}.
\]

같은 모델 안에서는 두 채널이 계수를 공유한다. 교사 목표 모델과 입력 목표 모델은 동일한 특징, 구조 및 규제 강도를 사용하되 각 목표에 대해 계수를 별도로 적합한다. 따라서 목표 대조가 두 모델의 회귀 계수까지 같다는 뜻은 아니다.

창·채널·마스크별 특징을 행으로 쌓은 \(H\in\mathbb R^{N\times92}\)와 교사 목표 \(Y\in\mathbb R^{N\times192}\)에 중심화 릿지 회귀를 적용한다.

\[
\min_{W,b}\ \|HW^\top+\mathbf1b^\top-Y\|_F^2+\alpha\|W\|_F^2 .
\]

\(\mathbf1\)은 길이 \(N\)의 모든 원소가 1인 벡터이며 \(\|\cdot\|_F^2\)는 행렬 원소 제곱의 합이다. \(H,Y\)에서 열평균을 뺀 \(H_0,Y_0\)를 만들고, \(G=H_0^\top H_0\)에 대해 \((G+\alpha I)W^\top=H_0^\top Y_0\)를 푼다. 절편은 \(b=\bar y-W\bar h\)로 복원하며 규제하지 않는다. 규제 강도는 \(\alpha=10^{-4}\max(\operatorname{trace}(G)/92,10^{-12})\)로 정했고 실제 값은 29.576이었다. 적합은 float64, 추론은 float32로 수행했다. 선형 복원기의 파라미터는 17,856개이며 유지한 인코더 36,364개와 합해 54,220개다.

### 3.3 학습 및 추론 절차

학습 창 1,825개, 두 채널, 세 마스크 조건에서 \(N=10,950\)개의 적합 쌍을 구성했다. 검증 창 313개와 두 채널에서는 626개 예제를 만들었다. 특징은 계수 적합을 위해 저장했으며, 실제 추론에서는 매번 인코더를 실행한다. 교사 목표와 입력 목표 선형 모델은 이 특징을 공통으로 사용했다.

추가 용량 대조는 선형 출력에 잔차 다층퍼셉트론을 더한 교사 목표 비선형 모델이다. 적합된 선형 계수를 고정하고, 특징별 표준편차의 하한을 \(10^{-3}\)으로 둔 \((h-\bar h)/s\)를 잔차 입력으로 사용했다. 잔차 구조는 \(92\rightarrow256\rightarrow256\rightarrow192\)이고 두 은닉층에 ReLU를 적용했다. 마지막 층은 0으로 초기화했다. 잔차부만 Adam, 학습률 \(10^{-3}\), 전체 배치로 최대 1,000 epoch 학습했다. 10 epoch마다 검증 평균제곱오차(MSE)를 확인하고, \(10^{-8}\)을 넘는 개선이 150 epoch 동안 없거나 600초가 지나면 종료하도록 했다. 실제로는 1,000 epoch를 수행했고 980 epoch의 상태를 선택했다.

역 RevIN 후 원본과 같은 시간·주파수 점수를 계산한다. \(f_{i,t,c}\)는 길이 32, 이동 간격 1의 겹치는 패치에서 계산한 입력과 복원값의 복소 고속 푸리에 변환(FFT) 평균절대오차를 시점별로 모은 값이다. 각 시점에 기여한 패치 손실의 합을 0이 아닌 기여 개수로 나눈다. 인코더의 패치 설정과 이 점수 패치 설정은 서로 다르다. 최종 점수는 다음과 같다.

\[
e_{i,t,c}=(X_{i,t,c}-\widehat X_{i,t,c})^2,\qquad
s_{i,t}=\frac1C\sum_{c=1}^{C}\bigl(e_{i,t,c}+0.05f_{i,t,c}\bigr).
\]

## Ⅳ. 실험 및 결과 분석

### 4.1 자료, 실행 환경 및 비교군

입실 흐름 식별자 9와 퇴실 흐름 식별자 7을 정렬해 5,040시점의 두 채널을 구성했다. 시간 순서대로 학습 2,016점, 검증 504점, 시험 2,520점으로 나누고 스케일러는 학습 분할에만 적합했다. 길이 192, 이동 간격 1의 완전한 학습·검증 창은 각각 1,825개와 313개다. 교사는 저자 제공 사전학습 가중치가 아니라 원본 학습 절차에 따라 직접 학습한 CATCH다.

원본 CATCH는 품질과 비용의 기준이며, 행렬 합성은 연속 선형층을 합친 학습 없는 계산 최적화 대조다. 교사 목표 선형은 중심 방법, 입력 목표 선형은 목표 선택 대조, 교사 목표 비선형은 추가 용량 대조다. 학생은 모두 같은 학습 인코더 가중치를 사용했다. RTX A6000, float32, 배치 128에서 실행했고, 1회 워밍업 후 각 모델을 세 추론 조건에서 평가했다. 이 조건은 같은 학습 가중치에서 채널 마스크 난수 상태를 바꾼 것으로, 독립적인 세 번의 학습이 아니다.

### 4.2 지표, 임계값 교정 및 비용 측정

탐지 품질은 AUROC, AP, F1과 Aff-F1으로 평가하고, 각 추론 조건에서 지표를 계산한 뒤 산술평균했다. 원본 `detect_label` 절차는 점수가 임계값을 넘는지 비교해 정상 또는 이상 결정을 반환한다. 임계값은 학습 창 점수와 이동 간격 1의 시험 창 2,329개에서 얻은 무레이블 점수를 합친 분포의 97백분위수다. 시험 레이블은 교정에 넣지 않지만 시험 점수 분포는 사용한다.

최종 평가는 별도의 비중첩 창 13개로 실제 시험 2,496점을 처리하고, 공식 시험 길이 2,520점에 맞춰 마지막 24개 점수와 예측을 0으로 패딩한다. 탐지 지표는 이 공식 길이로 계산하고 복원 MSE는 패딩을 제외한 실제 2,496점에서 계산한다. 사전에 정한 엄격한 품질 기준은 각 추론 조건에서 네 지표 모두 원본보다 \(10^{-6}\)을 넘게 하락하지 않는 것이다. 이는 통계적 비열등성 검정이 아니다.

비용은 이미 적재된 모델의 전체 예측 호출에서 측정했다. 전처리, 학습 및 겹치는 시험 창의 교정 점수 산출, 임계값 설정, 최종 시험 처리와 패딩을 포함해 4,167개 창을 처리한다. 모델 적재·학습·워밍업과 일회성 행렬 합성은 제외했다. 모든 비교군에 같은 GPU 주파수 집계를 적용했다. 각 호출 전에 GPU 동기화와 최대 메모리 통계 초기화를 수행하고 호출 뒤 다시 동기화했다. 시간은 세 조건의 중앙값, 메모리는 세 조건의 최대 GPU 할당 메모리다. 이는 단일 창 처리 시간이나 실제 경보 지연이 아니며 CPU 및 시스템 전체 메모리는 측정하지 않았다.

### 4.3 실험 결과 및 비교 분석

전체 복원 후단 대체와 행렬 합성이 호출 비용을 얼마나 줄이는지 비교한 결과는 표 1과 같다.

**표 1. 전체 예측 호출 비용과 모델 크기.**

| 비교군 | 전체 파라미터 | 시간(초) | 최대 GPU 할당 메모리(MiB) |
|---|---:|---:|---:|
| 원본 CATCH | 837,423,724 | 1.28 | 3,333.2 |
| 행렬 합성 | 562,242,156 | 1.03 | 2,281.5 |
| 교사 목표 선형 | 54,220 | 0.50 | 132.9 |
| 교사 목표 비선형 | 193,164 | 0.52 | 133.5 |

주: 입력 목표 선형은 54,220개 파라미터와 132.9 MiB의 최대 할당 메모리를 보였고, 별도로 측정한 시간 중앙값은 0.50초였다. 표시 자릿수가 같아도 두 선형 모델의 측정 시간이 동일하다는 뜻은 아니다.

표 1에서 교사 목표 선형은 원본 대비 전체 호출 시간을 60.8%, 최대 GPU 할당 메모리를 96.0% 줄였다. 원본 두 복원 헤드는 전체 837,423,724개 중 836,638,080개 파라미터를 차지했다. 두 헤드 외에도 확장·투영 및 제거 가능한 나머지 모듈 749,280개를 제거해 유지부는 36,364개가 됐다. 별도 128창 배치에서 측정한 두 헤드의 GPU 추론 시간 비중 76.33%는 이 설정의 비용 집중을 뒷받침한다. 이 비중은 학습 시간이나 전체 호출 시간의 비중이 아니다. 행렬 합성도 비용을 줄였지만, 전체 복원 후단을 작은 사상으로 바꾼 경우 절감 폭이 더 컸다.

복원 후단과 학습 목표를 바꿨을 때 탐지 품질이 어떻게 달라지는지 표 2에서 비교한다.

**표 2. 세 추론 조건의 탐지 지표 평균. 모든 지표는 높을수록 좋다.**

| 비교군 | AUROC | AP | F1 | Aff-F1 |
|---|---:|---:|---:|---:|
| 원본 CATCH | 0.762 | 0.097 | 0.153 | 0.826 |
| 교사 목표 선형 | 0.762 | 0.097 | 0.156 | 0.844 |
| 교사 목표 비선형 | 0.762 | 0.097 | 0.153 | 0.835 |
| 입력 목표 선형 | 0.659 | 0.065 | 0.119 | 0.718 |

주: 행렬 합성의 AUROC, AP, F1, Aff-F1은 세 추론 조건 각각에서 원본과 정확히 같았다. 이는 모든 중간 출력이 동일하다는 주장이 아니다. 비악화 기준 판정과 차이 계산에는 반올림 전 값을 사용했다.

표 2의 교사 목표 선형은 원본과 유사한 평균 탐지 지표를 보였다. 엄격한 전 지표 비악화 기준을 만족한 조건 수는 행렬 합성 3/3, 교사 목표 선형과 비선형 각각 1/3, 입력 목표 선형 0/3이었다. 따라서 비용 절감과 엄격한 품질 보존 성공은 구분해야 한다. 한 이상 구간에서는 교사 목표 선형의 최초 양성 위치가 원본보다 한 시점 늦었다.

목표 대조의 차이는 더 뚜렷했다. 같은 특징과 선형 구조에서 교사 목표는 입력 목표보다 세 조건 모두 네 탐지 지표가 높았고, 평균 AUROC 차이는 10.3퍼센트포인트였다. 두 모델은 같은 크기와 규제 설정을 사용하므로 이 비교는 후단을 작게 만드는 것뿐 아니라 어떤 출력을 학습 목표로 선택하는지도 중요함을 보여준다.

학습 목표에 따라 정상·이상 시점의 입력 복원 오차가 어떻게 달라지는지 표 3에서 비교한다.

**표 3. 실제 시험 2,496시점의 RevIN 정규화 입력 공간에서 계산한 복원 MSE. 세 추론 조건의 평균이다.**

| 비교군 | 정상 시점 | 이상 시점 |
|---|---:|---:|
| 교사 목표 선형 | 0.726 | 1.835 |
| 입력 목표 선형 | 0.371 | 0.667 |

표 3에서 입력 목표는 정상 시점뿐 아니라 이상 시점도 입력에 더 가깝게 복원했다. 그러나 최종 점수의 정상·이상 중앙값 간격을 정상 점수 사분위 범위로 나눈 비율의 세 조건 평균은 교사 목표 2.16, 입력 목표 0.55였다. 입력 복원 오차를 줄이는 방향이 이상 잔차까지 줄여 탐지 분리를 약화할 수 있음을 뒷받침한다. 임계값에 의존하지 않는 AUROC와 AP도 낮아졌으므로 결과를 절대 임계값의 차이만으로 설명할 수는 없다.

비선형 용량 대조는 교사 복원값 MSE를 \(1.51\times10^{-3}\)에서 \(5.15\times10^{-4}\)로 낮추고 원본 점수와의 Spearman 상관을 0.996에서 0.999로 높였다. 반면 AP 평균은 비선형이 조금 높고 AUROC, F1, Aff-F1 평균은 선형이 높았다. 교사 함수와 원본 순위를 더 충실히 근사하는 것과 정답 기준의 탐지 분리를 높이는 것은 같은 목표가 아니었다. 낮은 MSE와 높은 상관은 이 설정에서 선형 근사가 작동한다는 근거지만, 복원 경로가 선형화되는 원인까지 밝힌 결과는 아니다.

## Ⅴ. 결론 및 향후 과제

이 연구는 CATCH의 확장 복원 경로에 비용이 집중된다는 분석에서 출발해, 학습된 인코더와 점수 계산을 보존하면서 후단 전체를 공유 선형 시간 복원기로 대체했다. 건물 입실·퇴실 시계열의 전체 예측 호출에서 시간은 60.8%, 최대 GPU 할당 메모리는 96.0% 줄었고 평균 탐지 지표는 원본과 유사했다. 같은 특징과 선형 구조의 목표 대조에서는 교사 복원값을 학습한 경우가 입력을 학습한 경우보다 네 탐지 지표 모두 높았다. 비선형 용량을 추가하면 교사 근사는 개선됐지만 탐지 지표 전체의 개선으로 이어지지는 않았다. 이는 이 설정에서 학습된 특징을 더 저렴한 후단으로 재사용할 수 있으며, 후단 크기와 함께 전달할 목표를 평가해야 함을 보여준다.

평가는 단일 두 채널 자료와 하나의 학습 교사에 한정되며 세 추론 조건은 독립 학습이 아니다. 후보 비교와 사후 분석에 같은 시험 구간을 반복 사용했고, 무레이블 시험 점수도 임계값 교정에 포함했다. 엄격한 전 지표 비악화 기준도 세 조건 모두에서 충족하지 못했다. 후속 과제는 사전 정의한 품질 기준과 독립 평가 구간에서 다른 자료·학습 교사에 대한 재현성을 확인하고, 인코더와 작은 복원기를 처음부터 함께 학습한 비교군을 포함해 품질과 학습·추론 총비용을 비교하는 것이다.

## 참고문헌

[1] X. Wu, X. Qiu, Z. Li, Y. Wang, J. Hu, C. Guo, H. Xiong and B. Yang, “CATCH: Channel-Aware multivariate Time Series Anomaly Detection via Frequency Patching,” Proc. International Conference on Learning Representations, arXiv:2410.12261v3, 2025.

[2] T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi and J. Choo, “Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift,” Proc. International Conference on Learning Representations, 2022.

[3] J. Hutchins, “CalIt2 Building People Counts,” Dataset, UCI Machine Learning Repository, 2006.

[4] A. Huet, J. M. Navarro and D. Rossi, “Local Evaluation of Time Series Anomaly Detection Algorithms,” Proc. 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp. 635–645, August 2022.

[5] G. Hinton, O. Vinyals and J. Dean, “Distilling the Knowledge in a Neural Network,” arXiv preprint arXiv:1503.02531v1, March 2015.

[6] A. Koratana, D. Kang, P. Bailis and M. Zaharia, “LIT: Learned Intermediate Representation Training for Model Compression,” Proc. 36th International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 97, pp. 3509–3518, June 2019.

[7] C. Liu, S. He, Q. Zhou, S. Li and W. Meng, “Large Language Model Guided Knowledge Distillation for Time Series Anomaly Detection,” Proc. Thirty-Third International Joint Conference on Artificial Intelligence, pp. 2162–2170, August 2024.

[8] F. Iandola, S. Pidhorskyi, I. Santesteban, D. Gupta, A. Pahuja, N. Bartolovic, F. Yu, E. Garbin, T. Simon and S. Saito, “SqueezeMe: Mobile-Ready Distillation of Gaussian Full-Body Avatars,” arXiv preprint arXiv:2412.15171v4, June 2025.

[9] A. E. Hoerl and R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” Technometrics, vol. 12, no. 1, pp. 55–67, February 1970.
