### 5-출처. 쓴 방식과 그 근거 (원문 확인, 2026-11-24)

**결론.** 이번 INT8 참고선은 Krishnamoorthi(2018) 백서가 사후 양자화의 출발점으로 권한 방식(가중치 채널별 대칭 INT8 + 활성값 텐서별 8비트, min/max 범위)이고, Nagel et al.(2021) 백서의 표준 PTQ 파이프라인이 권하는 양자화기 선택(가중치 대칭·채널별, 활성값 비대칭)과도 같아요. 구현은 PyTorch의 두 관측기와 수치로 똑같이 맞춰요. 다만 PyTorch의 "기본 qconfig"와는 다르니 이름을 그렇게 부르면 안 돼요.

**라이브러리 [기록].** torch 2.14.1+cu130(`catch_efficiency_20261020/environment`).
- 실행 함수: `torch.fake_quantize_per_channel_affine`(가중치, 축 0, 범위 −128…127, 영점 0), `torch.fake_quantize_per_tensor_affine`(활성값, 범위 0…255).
- 관측기와 같은 식: 가중치 = `torch.ao.quantization.observer.default_per_channel_weight_observer`
  = `PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric)`(observer.py L2095),
  활성값 = `MinMaxObserver()` 기본 인자(dtype `quint8`, qscheme `per_tensor_affine`, 범위 0…255, reduce_range False).
  같은 무작위 텐서에서 두 관측기의 `calculate_qparams()`와 우리 식의 scale 차이 0.0, 영점 동일(117 = 117), 가짜 양자화 출력 차이 0.0
  (`analysis/slr_measure/_obs_check.py`).
- 이름 주의: 관측기 클래스로 매긴 qconfig 이름에 정확히 해당하는 것은 없어요. `default_per_channel_qconfig`(qconfig.py L165)는 활성값에
  `default_observer = MinMaxObserver.with_args(quant_min=0, quant_max=127)`(observer.py L2057, 7비트 범위)를 쓰고,
  `get_default_qconfig("fbgemm"/"x86")`는 활성값에 `HistogramObserver`를 써요(qconfig.py L279–299). 따라서 우리 방식은
  "QConfig(activation=MinMaxObserver, weight=default_per_channel_weight_observer)"로 적어야 정확해요.
- 보정 범위: `MinMaxObserver`처럼 보정 창 1,000개 전체의 최솟값·최댓값을 쓰고, 이동 평균(`MovingAverageMinMaxObserver`)은 쓰지 않았어요.

**근거 논문 (원문 위치와 문장) [기록].**

| 논문 | 위치 | 원문 | 우리 방식에서 맡는 부분 |
|---|---|---|---|
| Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper", arXiv:1806.08342v1 (2018) | 초록 1항 | "Per-channel quantization of weights and per-layer quantization of activations to 8-bits of precision post-training produces classification accuracies within 2% of floating point networks for a wide variety of CNN architectures (section 3.1)." | 전체 구성(사후, 가중치 채널별 + 활성값 텐서별, 8비트) |
| 〃 | 2.1절 식 (1)–(3) | "Consider a floating point variable with range (xmin, xmax) that needs to be quantized to the range (0, Nlevels − 1) where Nlevels = 256 for 8-bits of precision." / "For one sided distributions, therefore, the range (xmin, xmax) is relaxed to include zero." | 활성값 비대칭 UINT8, 범위에 0 포함 |
| 〃 | 2.2절 식 (7)–(9) | "A simplified version of the affine quantizer is the symmetric quantizer, which restricts zero-point to 0." | 가중치 대칭(영점 0) |
| 〃 | 2.5절 | "For weights, we use the actual minimum and maximum values to determine the quantizer parameters. For activations, we use the moving average of the minimum and maximum values across batches" | 가중치 min/max는 같음. 활성값은 이동 평균이 아니라 전체 min/max(차이로 적음) |
| 〃 | 2.6절 | "per-channel quantization has a different scale and offset for each convolutional kernel. We do not consider per-channel quantization for activations" | 가중치 채널별, 활성값 텐서별 |
| 〃 | 8절(결론) | "Use symmetric-per-channel quantization of weights with post training quantization as a starting point." | 가중치 채널별 대칭 + 사후 양자화를 기준선으로 쓰는 근거 |
| 〃 | 2.2절 식 (4)–(7) | 식 (7) 뒤: "Through the de-quantization step, we can also define the quantization grid limits (qmin, qmax) where qmin = −sz and qmax = s(2^b − 1 − z)." | 활성값 비대칭(영점 z) 양자화 식 |
| 〃 | 2.4.1절 식 (13) 뒤 | "For this reason, it is a common approach to use asymmetric activation quantization and symmetric weight quantization that avoids the additional data-dependent term." | 가중치 대칭·활성값 비대칭 조합 |
| 〃 | 3.1절 식 (14)–(15) | "Min-max To cover the whole dynamic range of the tensor, we can define the quantization parameters as follows qmin = min V, qmax = max V" / "Weights can usually be quantized without any need for calibration data. However, determining parameters for activation quantization often requires a few batches of calibration data." | min/max 범위 설정, 활성값만 보정 자료 사용 |
| 〃 | 3.5절 "Standard PTQ pipeline", 그림 8 | "for common AI accelerators we recommend using symmetric quantizers for the weights and asymmetric quantizers for the activations. If supported by the HW/SW stack then it is favorable to use per-channel quantization for weights." | 우리 양자화기 선택과 같음. 같은 파이프라인의 CLE·AdaRound·편향 보정·MSE 범위는 쓰지 않음(min/max만) |
| Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018 (arXiv:1712.05877v1) | 2.1절 식 (1) | "r = S(q − Z) (1)" / "Our quantization scheme uses a single set of quantization parameters for all values within each activations array and within each weights array" | 아핀 식(활성값)의 원 정의만. 가중치 채널별 대칭과 사후 양자화의 근거로는 쓰지 않음 |

**빼거나 한정한 것 [논증].**
- Jacob et al.(2018)은 근거에서 한정해요. 가중치도 배열당 한 쌍의 매개변수(채널별이 아님)를 쓰고, 양자화 인지 학습과 정수 전용 추론이 주제라 우리 사후 양자화의 권고 근거가 아니에요. 아핀 식 (1)의 원 정의로만 인용해요.
- Nagel et al.(2021)의 표준 파이프라인 전체는 쓰지 않았어요. 양자화기 선택만 같고, CLE·편향 흡수·AdaRound·MSE 범위 설정은 빠져 있어서 "Nagel 파이프라인 적용"이라고 쓰면 과장이에요.
