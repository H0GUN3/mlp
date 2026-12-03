## 5. CATCH INT8 사후 양자화 참고선

**결론.** 저장 CATCH를 다시 학습하지 않고 표준 정적 사후 양자화(W8A8: `nn.Linear` 가중치 채널별 대칭 INT8, `nn.Linear` 입력 텐서별 비대칭 UINT8, min/max 보정)를 적용하면 **5개 자료 × 3시드 모두 품질이 유지돼요**(사전 기준 |ΔAUROC|·|ΔAP| ≤ .01, |ΔAff-F1| ≤ .02; 가장 큰 변화는 MSL ΔAUROC −.0043) [기록]. 바이트는 FP32의 0.250–0.253, BOPs는 0.063–0.158로 줄어요 [기록 + 유도]. 점수 순위도 FP32 CATCH와 거의 같아요(D3 .990–.99999) [기록]. 시간은 재지 않았어요: **INT8 미지원**(가짜 양자화는 FP32 커널로 실행).

- 실행: `analysis/slr_measure/int8_catch.py`, GPU 1, 하네스 `detect_label` 1회(난수 1000+시드, 집계 `device`). 보정은 적합 구간(학습 앞 80%) 고르게 뽑은 창 1,000개, 마스크 난수 17100, 레이블 미사용.
- 파이프라인 확인: 같은 스크립트를 양자화 없이 돌린 CalIt2 시드 0은 저장 CATCH 출력과 정확히 같고 D3 = 1.0 [기록: `INT8_CalIt2_s0_fp32check.json`]. 훅으로 센 선형 MAC는 FlopCounter의 addmm+mm와 5개 자료 모두 같아요 [기록].
- FP32 기준은 같은 시드의 `slr_exec/MEASURE_original_harness.json`이에요.

| 자료 | 시드 수 | FP32 AUROC / AP / Aff-F1 (평균) | INT8 AUROC / AP / Aff-F1 (평균) | Δ AUROC / AP / Aff-F1 | INT8 D3 (시드별) | 유지 |
|---|---|---|---|---|---|---|
| CalIt2 | 3 | 0.7704 / 0.1127 / 0.7357 | 0.7707 / 0.1112 / 0.7397 | +0.0003 / -0.0015 / +0.0040 | 0.99990 / 0.99994 / 0.99991 | 예 |
| GECCO | 3 | 0.9648 / 0.4039 / 0.9077 | 0.9648 / 0.4040 / 0.9073 | -0.0000 / +0.0000 / -0.0004 | 0.99999 / 0.99999 / 0.99999 | 예 |
| PSM | 3 | 0.6090 / 0.3961 / 0.8373 | 0.6108 / 0.3977 / 0.8370 | +0.0019 / +0.0016 / -0.0003 | 0.99880 / 0.99003 / 0.99990 | 예 |
| MSL | 3 | 0.6745 / 0.1763 / 0.7339 | 0.6702 / 0.1738 / 0.7320 | -0.0043 / -0.0024 / -0.0018 | 0.99779 / 0.99659 / 0.99645 | 예 |
| SMD | 3 | 0.8014 / 0.1768 / 0.8438 | 0.8014 / 0.1768 / 0.8443 | -0.0000 / -0.0000 / +0.0004 | 0.99999 / 0.99999 / 0.99999 | 예 |

**양자화 범위와 비율 (자료별, 세 시드 공통 구조).** 파라미터 비율 = 양자화 가중치 수 / 전체 파라미터. 바이트 = INT8 가중치 1 B + 출력 채널별 FP32 스케일 4 B + 나머지 FP32. MACs 비율 = 양자화 선형층 MAC / (FlopCounter MAC + 모델 FFT MAC). BOPs = Σ MAC × b_w × b_a(양자화 선형층 8 × 8, FP32로 남은 어텐션 einsum·모델 FFT 32 × 32; 누산기 항 제외 = Bayesian Bits 식; 점수 계산 제외) [유도].

| 자료 | 양자화 Linear 수 | 파라미터 비율 | 바이트 FP32 → INT8 (비) | MACs 비율(FFT 포함) | BOPs FP32 → INT8 (비) | FP32로 남은 파라미터 |
|---|---|---|---|---|---|---|
| CalIt2 | 34 | 99.99% | 3.35GB → 838MB (0.250) | 99.98% | 1.74T → 109G (0.0627) | 78,636 (40개 모듈) |
| GECCO | 22 | 99.98% | 843MB → 211MB (0.250) | 99.90% | 1.99T → 126G (0.0635) | 38,976 (24개 모듈) |
| PSM | 22 | 99.81% | 15.3MB → 3.88MB (0.253) | 89.80% | 150G → 23.7G (0.1581) | 7,280 (24개 모듈) |
| MSL | 34 | 99.99% | 3.35GB → 838MB (0.250) | 99.97% | 47.9T → 3.01T (0.0628) | 74,848 (40개 모듈) |
| SMD | 28 | 99.98% | 843MB → 211MB (0.250) | 99.18% | 8.51T → 598G (0.0702) | 40,832 (32개 모듈) |

- PSM만 MACs 비율이 89.8%로 낮은 이유: PSM CATCH는 d_model 16·d_ff 16으로 선형층이 작아 FP32로 남는 어텐션 einsum(14.7M, 4절)의 몫이 10%예요. 그래서 BOPs 비도 0.158로 가장 커요 [기록 + 유도].

**양자화한 모듈과 FP32로 남긴 것 [기록: `INT8_*_s0.json`의 `quantized_modules`·`fp32_parameters_by_module`].**
- CalIt2: 양자화 34개 = `mask_generator.generator.0`, `frequency_transformer.to_patch_embedding.0`, `frequency_transformer.transformer.layers.0.0.fn.to_q`, `frequency_transformer.transformer.layers.0.0.fn.to_k`, `frequency_transformer.transformer.layers.0.0.fn.to_v`, `frequency_transformer.transformer.layers.0.0.fn.to_out.0`, `frequency_transformer.transformer.layers.0.1.fn.net.0`, `frequency_transformer.transformer.layers.0.1.fn.net.3`, `frequency_transformer.transformer.layers.1.0.fn.to_q`, `frequency_transformer.transformer.layers.1.0.fn.to_k`, `frequency_transformer.transformer.layers.1.0.fn.to_v`, `frequency_transformer.transformer.layers.1.0.fn.to_out.0`, `frequency_transformer.transformer.layers.1.1.fn.net.0`, `frequency_transformer.transformer.layers.1.1.fn.net.3`, `frequency_transformer.transformer.layers.2.0.fn.to_q`, `frequency_transformer.transformer.layers.2.0.fn.to_k`, `frequency_transformer.transformer.layers.2.0.fn.to_v`, `frequency_transformer.transformer.layers.2.0.fn.to_out.0`, `frequency_transformer.transformer.layers.2.1.fn.net.0`, `frequency_transformer.transformer.layers.2.1.fn.net.3`, `frequency_transformer.mlp_head`, `head_f1.linear1`, `head_f1.linear2`, `head_f1.linear3`, `head_f1.linear4`, `head_f2.linear1`, `head_f2.linear2`, `head_f2.linear3`, `head_f2.linear4`, `ircom`, `rfftlayer`, `final`, `get_r`, `get_i`. FP32로 남은 파라미터 = 양자화 Linear의 바이어스 33개 + LayerNorm `frequency_transformer.transformer.layers.0.0.norm`, `frequency_transformer.transformer.layers.0.1.norm`, `frequency_transformer.transformer.layers.1.0.norm`, `frequency_transformer.transformer.layers.1.1.norm`, `frequency_transformer.transformer.layers.2.0.norm`, `frequency_transformer.transformer.layers.2.1.norm`, `norm`.
- GECCO: 양자화 22개 = `mask_generator.generator.0`, `frequency_transformer.to_patch_embedding.0`, `frequency_transformer.transformer.layers.0.0.fn.to_q`, `frequency_transformer.transformer.layers.0.0.fn.to_k`, `frequency_transformer.transformer.layers.0.0.fn.to_v`, `frequency_transformer.transformer.layers.0.0.fn.to_out.0`, `frequency_transformer.transformer.layers.0.1.fn.net.0`, `frequency_transformer.transformer.layers.0.1.fn.net.3`, `frequency_transformer.mlp_head`, `head_f1.linear1`, `head_f1.linear2`, `head_f1.linear3`, `head_f1.linear4`, `head_f2.linear1`, `head_f2.linear2`, `head_f2.linear3`, `head_f2.linear4`, `ircom`, `rfftlayer`, `final`, `get_r`, `get_i`. FP32로 남은 파라미터 = 양자화 Linear의 바이어스 21개 + LayerNorm `frequency_transformer.transformer.layers.0.0.norm`, `frequency_transformer.transformer.layers.0.1.norm`, `norm`.
- PSM: 양자화 22개 = `mask_generator.generator.0`, `frequency_transformer.to_patch_embedding.0`, `frequency_transformer.transformer.layers.0.0.fn.to_q`, `frequency_transformer.transformer.layers.0.0.fn.to_k`, `frequency_transformer.transformer.layers.0.0.fn.to_v`, `frequency_transformer.transformer.layers.0.0.fn.to_out.0`, `frequency_transformer.transformer.layers.0.1.fn.net.0`, `frequency_transformer.transformer.layers.0.1.fn.net.3`, `frequency_transformer.mlp_head`, `head_f1.linear1`, `head_f1.linear2`, `head_f1.linear3`, `head_f1.linear4`, `head_f2.linear1`, `head_f2.linear2`, `head_f2.linear3`, `head_f2.linear4`, `ircom`, `rfftlayer`, `final`, `get_r`, `get_i`. FP32로 남은 파라미터 = 양자화 Linear의 바이어스 21개 + LayerNorm `frequency_transformer.transformer.layers.0.0.norm`, `frequency_transformer.transformer.layers.0.1.norm`, `norm`.
- MSL: 양자화 34개 = `mask_generator.generator.0`, `frequency_transformer.to_patch_embedding.0`, `frequency_transformer.transformer.layers.0.0.fn.to_q`, `frequency_transformer.transformer.layers.0.0.fn.to_k`, `frequency_transformer.transformer.layers.0.0.fn.to_v`, `frequency_transformer.transformer.layers.0.0.fn.to_out.0`, `frequency_transformer.transformer.layers.0.1.fn.net.0`, `frequency_transformer.transformer.layers.0.1.fn.net.3`, `frequency_transformer.transformer.layers.1.0.fn.to_q`, `frequency_transformer.transformer.layers.1.0.fn.to_k`, `frequency_transformer.transformer.layers.1.0.fn.to_v`, `frequency_transformer.transformer.layers.1.0.fn.to_out.0`, `frequency_transformer.transformer.layers.1.1.fn.net.0`, `frequency_transformer.transformer.layers.1.1.fn.net.3`, `frequency_transformer.transformer.layers.2.0.fn.to_q`, `frequency_transformer.transformer.layers.2.0.fn.to_k`, `frequency_transformer.transformer.layers.2.0.fn.to_v`, `frequency_transformer.transformer.layers.2.0.fn.to_out.0`, `frequency_transformer.transformer.layers.2.1.fn.net.0`, `frequency_transformer.transformer.layers.2.1.fn.net.3`, `frequency_transformer.mlp_head`, `head_f1.linear1`, `head_f1.linear2`, `head_f1.linear3`, `head_f1.linear4`, `head_f2.linear1`, `head_f2.linear2`, `head_f2.linear3`, `head_f2.linear4`, `ircom`, `rfftlayer`, `final`, `get_r`, `get_i`. FP32로 남은 파라미터 = 양자화 Linear의 바이어스 33개 + LayerNorm `frequency_transformer.transformer.layers.0.0.norm`, `frequency_transformer.transformer.layers.0.1.norm`, `frequency_transformer.transformer.layers.1.0.norm`, `frequency_transformer.transformer.layers.1.1.norm`, `frequency_transformer.transformer.layers.2.0.norm`, `frequency_transformer.transformer.layers.2.1.norm`, `norm`.
- SMD: 양자화 28개 = `mask_generator.generator.0`, `frequency_transformer.to_patch_embedding.0`, `frequency_transformer.transformer.layers.0.0.fn.to_q`, `frequency_transformer.transformer.layers.0.0.fn.to_k`, `frequency_transformer.transformer.layers.0.0.fn.to_v`, `frequency_transformer.transformer.layers.0.0.fn.to_out.0`, `frequency_transformer.transformer.layers.0.1.fn.net.0`, `frequency_transformer.transformer.layers.0.1.fn.net.3`, `frequency_transformer.transformer.layers.1.0.fn.to_q`, `frequency_transformer.transformer.layers.1.0.fn.to_k`, `frequency_transformer.transformer.layers.1.0.fn.to_v`, `frequency_transformer.transformer.layers.1.0.fn.to_out.0`, `frequency_transformer.transformer.layers.1.1.fn.net.0`, `frequency_transformer.transformer.layers.1.1.fn.net.3`, `frequency_transformer.mlp_head`, `head_f1.linear1`, `head_f1.linear2`, `head_f1.linear3`, `head_f1.linear4`, `head_f2.linear1`, `head_f2.linear2`, `head_f2.linear3`, `head_f2.linear4`, `ircom`, `rfftlayer`, `final`, `get_r`, `get_i`. FP32로 남은 파라미터 = 양자화 Linear의 바이어스 27개 + LayerNorm `frequency_transformer.transformer.layers.0.0.norm`, `frequency_transformer.transformer.layers.0.1.norm`, `frequency_transformer.transformer.layers.1.0.norm`, `frequency_transformer.transformer.layers.1.1.norm`, `norm`.
- FP32로 남긴 연산: `torch.fft.fft`(입력), `torch.fft.ifft`(헤드), 어텐션 einsum(q·kᵀ, attn·v, 정규화 q·k), softmax, LayerNorm, RevIN, 채널 마스크 생성 뒤 처리, 모든 바이어스, 점수 계산 전체(시간 MSE + 주파수 점수 FFT).
- `rfftlayer`·`final`은 forward에서 쓰이지 않아 MAC은 0이지만 가중치가 있어 양자화·바이트에는 들어가요 [기록].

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

