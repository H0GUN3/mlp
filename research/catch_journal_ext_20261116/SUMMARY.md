# CATCH 경량화 연구 정리 (SLR)

학회 논문 단계(2026-10)부터 저널 확장 검토(2026-11-16 ~ 11-25)까지의 문제, 방법, 실험 설정, 결과, 판단, 부작용과 한계를 한 곳에 모은 문서예요.
세부 근거는 각 절에 적은 원본 파일에 있고, 이 문서는 새로 계산한 수치 없이 원본 값을 그대로 옮겼어요.

## 한눈에 보기

- **문제**: 이상 탐지 모델 CATCH는 공식 설정에서 파라미터가 최대 8억 개(CalIt2·MSL 837M)이고, CalIt2에서는 그중 99.91%가 출력을 다시 만드는 복원 헤드에 있어요. 학습이 끝난 CATCH를 품질 손실 없이 얼마나 작게 만들 수 있는지가 질문이에요.
- **방법(SLR-I)**: 학습된 CATCH의 출력을 목표로, 입력 창에서 출력으로 가는 채널 공유 선형 모델(파라미터 37,056개, 148 KB)을 닫힌 해 릿지 회귀로 한 번에 적합해요. 추가 학습이나 레이블은 쓰지 않아요.
- **결과**: 다섯 공개 자료 × 세 시드에서 사후 선택 없이 평가했어요. 다섯 자료 중 네 곳에서 CATCH와 같은 품질을 재현했어요. 예를 들어 SMD에서는 크기가 843 MB에서 148 KB로, 시간이 1827.9 s에서 274.1 s로 줄었어요. 같은 위치의 기존 방법(Quo Vadis 선형 증류, QV-LD)은 크기가 채널 수의 제곱으로 커지고 자료에 따라 원본에서 벗어났어요.
- **한계**: 채널 성질이 섞인 MSL에서는 AUROC가 0.040 낮아요. 처음 시도한 "특징 위 선형 헤드(CATCH+SLR)"는 더 단순한 기존 방법보다 나은 점이 없어 주 방법에서 뺐어요.

### 용어

- **arm**: 같은 조건에서 비교하는 방법 하나(예: CATCH, SLR-I, QV-LD).
- **허용 폭(게이트)**: 원본과 "같은 품질"로 볼 지표 차이의 범위예요. 결과를 보기 전에 [PROTOCOL.md](PROTOCOL.md)에 정했어요.
- **하네스**: 공식 CATCH 코드에서 쓰이지 않는 메모리 누적 한 줄만 뺀 측정용 래퍼예요. 출력은 공식 코드와 비트 단위로 같아요(3절).
- **교사**: 증류 대상인 학습된 CATCH예요. "교사 출력"은 CATCH가 내는 복원값이에요.
- **D3**: 정상 검증 창에서 CATCH와 SLR-I 점수 순위가 얼마나 같은지(Spearman)를 본 값이에요(4.6절).

근거 표시는 세 가지로 구분해요.

- [기록] 실험 결과 파일·로그·보고서에 남은 값이에요.
- [측정] 이번 연구에서 직접 잰 비용(시간·메모리·연산량)이에요. 출처는 [기록]과 같은 결과 파일이에요.
- [유도] 기록에서 계산하거나 논리로 이끈 해석이에요. 따로 검증하지 않은 해석은 "가설" 또는 "미확인"으로 적었어요.

출처 경로는 이 폴더(`research/catch_journal_ext_20261116/`) 기준이에요. 최종 결과 파일 `results/*.json`은 저장소에 포함돼 있어요. 시드별 산출물 `runs/`, 분석 중간 결과 `analysis/**/*.json`, `logs/`는 용량 때문에 공개하지 않았어요. 같은 수치는 저장소에 포함된 [위키 페이지](../catch_wiki/catch-journal-ext.md)와 [REPORT.md](REPORT.md)에서도 확인할 수 있어요.

## 1. 문제

CATCH(ICLR 2025)는 채널 마스크와 주파수 패치를 쓰는 다변량 시계열 이상 탐지 모델이에요. 공식 CalIt2 `detect_label` 설정의 모델은 파라미터가 837.4M인데, 그중 99.91%가 출력을 다시 만드는 두 복원 헤드에 몰려 있어요 [기록: [학회 논문 위키](../catch_wiki/catch-paper-final.md)]. 헤드 크기는 `2·(3·nf² + nf·seq_len)`, `nf = 2·d_model·patch_num`이라 채널 수와 무관하고, 공식 설정 계산값은 CalIt2·MSL 836.6M, GECCO·SMD 210.3M, PSM 3.5M이에요 [유도: [DATASETS.md](DATASETS.md)].

연구 질문은 두 단계로 이어졌어요.

1. 학회 단계: 학습된 CATCH의 특징 추출부와 이상 점수 계산은 그대로 두고, 복원 헤드만 작은 선형 복원기로 바꾸면 탐지 품질을 유지하면서 추론 비용을 줄일 수 있는가.
2. 저널 확장 단계: 그 결과가 사후 조건 선택 없이, 재학습한 여러 시드와 다른 자료에서도 유지되는가. 그리고 선행 연구(특히 Quo Vadis의 선형 증류) 대비 남는 기여가 있는가.

## 2. 방법론과 이름 규칙

이름 규칙은 2026-11-20에 정했어요. 이전 문서와 결과 파일에 남은 옛 이름도 함께 적었어요.

| 이름 | 옛 이름(문서·결과 키) | 내용 |
|---|---|---|
| SLR | 공유 선형 복원기 | 우리 방법. 원본 출력을 목표로 닫힌 해 릿지로 적합하는 채널 공유 선형 복원기 |
| CATCH+SLR | Linear (`linear`) | 학습된 CATCH의 특징 추출부는 그대로 두고 복원 헤드만 SLR로 바꾼 모델. 특징 92차원 → 192시점, `ŷ = W z + b` |
| SLR-I | QV 변형, QV-LD* (`qv`) | 특징 경로 없이 RevIN 정규화 입력 창(192점) → CATCH 정규화 출력으로 바로 가는 채널 공유 192×192 닫힌 해 릿지. 파라미터 37,056개 |
| SLR-Δ, SLR-C | Linear-delta, Linear-perch | CATCH+SLR의 변형(채널별 헤드) |
| F, A1 | `slrf`, `slra1` | SLR-I 보완 후보. F는 채널 가중 공유 릿지, A1은 연속 채널 전용 릿지 |
| QV-LD | QV-원문 (`qvpaper`) | 비교군. Quo Vadis(Sarfraz et al., ICML 2024) 4.3절 원문 절차 그대로: 입력 창 192×C → 출력 192×C 전체 연결 1층, MSE·Adam |
| CATCH-small | `small` | 처음부터 작게 학습한 CATCH. 보조 참고선 |
| TF-MR, TF-AR, mean0, PCA-Error | 같은 이름 | 교사(원본 출력) 없이 맞춘 선형·단순 기준선 |
| CATCH INT8 | 같은 이름 | 정적 사후 양자화 W8A8 참고선(Krishnamoorthi 2018 방식) |

공통 사항 [기록: [PROTOCOL.md](PROTOCOL.md), [위키](../catch_wiki/catch-journal-ext.md)]:

- 적합에는 학습 구간과 같은 입력·채널·마스크 상태에서 얻은 (입력 또는 특징, 원본 정규화 출력) 쌍만 써요. 이상 레이블과 검증·시험 지표는 쓰지 않아요.
- 규제 강도는 고정 규칙(중심화한 설명변수의 차원별 제곱합 평균 × 10⁻⁴)이고 편향은 규제하지 않아요.
- 점수 계산(시간 제곱오차 + 0.05 × 국소 주파수 오차), 임계값, RevIN은 CATCH 원본 코드 그대로예요.
- QV-LD는 비교의 공정성을 위해 원문 절차 안에서만 구현했어요(2026-11-19). 우리 선택이 들어간 SLR-I를 "원문 방식"이라 부르지 않아요. 원문과의 차이는 위키 "원문과의 차이" 절에 정리돼 있어요.

## 3. 실험 설정

자료 [기록: [DATASETS.md](DATASETS.md), [위키 datasets](../catch_wiki/datasets.md)]: CATCH 저자가 안내한 TAB 공개 묶음의 다섯 자료를 썼어요.

| 자료 | 분야 | 채널 | 학습 / 시험 시점 | 시험 이상 비율 | 공식 설정 헤드 파라미터(계산) |
|---|---|---:|---|---:|---:|
| CalIt2 | 건물 출입 계수 | 2 | 2,520 / 2,520 | 2.94% | 836.6M |
| GECCO | 수질 센서 | 9 | 69,260 / 69,261 | 1.05% | 210.3M |
| PSM | 서버 지표 | 25 | 132,481 / 87,841 | 27.76% | 3.5M |
| MSL | 우주선 텔레메트리 | 55 | 58,317 / 73,729 | 10.53% | 836.6M |
| SMD | 서버 지표 | 38 | 708,405 / 708,420 | 4.16% | 210.3M |

- 원본은 자료별 CATCH 공식 `detect_label` 설정을 시드 0–2로 새로 학습했어요. 추론 난수는 사전에 고정했고 사후 조건 선택은 하지 않았어요.
- 지표는 AUROC, AP, F1, Aff-F1이에요. 임계값은 공식 `detect_label` 경로(점수 분포 백분위수, 시험 레이블 미사용)이고 point adjustment는 쓰지 않아요.
- 참고 지표로 무작위 점수 기준선과 VUS-PR(TSB-AD 공식 코드)을 계산했어요 [기록: [위키 datasets](../catch_wiki/datasets.md) "무작위 기준선" 절].
- 하네스: 공식 구현 `CATCH.py` 397행의 `test_labels.append(batch_y)`는 쓰이지 않는 입력 창 복사본을 계속 쌓아 SMD에서 호스트 메모리가 약 20.7 GB까지 늘어요. 이 목록만 뺀 하위 클래스 [`code/harness.py`](code/harness.py)(vendor 코드는 수정하지 않음)로 모든 arm을 쟀고, CalIt2 4개·MSL 6개 arm에서 경보·점수·임계값·네 지표·GPU 최대 메모리가 공식 구현과 비트 단위로 같았어요 [기록: `runs/{CalIt2,MSL}/seed0/slr_exec/IDENTITY.json`].
- 환경: RTX A6000 1장, 배치 128, 단정밀도. CATCH는 GPU로만 재요.
- 시간: 공식 `detect_label` 호출 전체(예열 후 3회 중앙값)를 학습과 분리한 새 프로세스에서 쟀어요. 같은 프로세스에서 재면 학습 잔여 메모리 때문에 두 arm이 같게 나와서 이렇게 바꿨어요.
- MACs 정의 [기록: [위키 slr-measure 절](../catch_wiki/catch-journal-ext.md)]: 창 1개 forward에서 `FlopCounterMode` FLOP ÷ 2. 행렬곱 계열과 어텐션 einsum은 포함하고, FFT·원소별 연산·점수 계산은 빼요(MAC = 곱-덧셈 1회). 점수 계산의 FFT(창당 128,800·C MAC)는 SLR-I 모델(36,864·C)의 3.49배라, SLR-I의 MACs 값은 창당 연산의 22%만 보여 줘요. 그래서 SLR-I는 MACs와 함께 원소별 연산·메모리 바이트·실측 시간을 같이 적어요.
- 바이트는 state_dict 전체 텐서 크기예요. INT8 모델은 MACs가 같으므로 바이트와 BOPs(= MAC × 가중치 비트 × 활성값 비트)를 적고, 정수 커널이 없어 시간은 "INT8 미지원"으로 표시해요.

## 4. 결과

### 4.1 학회 단계 (CalIt2, 단일 학습 모델)

[기록: [학회 논문 위키](../catch_wiki/catch-paper-final.md), [논문 폴더](../catch_paper_draft_20261026/README.md)]

| 항목 | 원본 CATCH | CATCH+SLR |
|---|---:|---:|
| 전체 파라미터 | 837.4M | 54.2K |
| 전체 예측 호출 시간 | 1.275 s | 0.501 s (−60.7%) |
| 최대 GPU 할당 메모리 | 3,333.2 MiB | 132.9 MiB (−96.0%) |
| 이상 점수 Spearman | — | 0.9962 |

논문 최종본은 [CATCH_PAPER_FINAL.pdf](../catch_paper_draft_20261026/CATCH_PAPER_FINAL.pdf)이고, 본문 그림은 [구조도](../catch_paper_draft_20261026/archive/architecture.png), [비용 비교](../catch_paper_draft_20261026/archive/figures/cost-selected-condition3-v5.png), [탐지 성능·모델 크기](../catch_paper_draft_20261026/archive/figures/performance-size-selected-condition3-v5.png)예요. 위 표의 조건별 측정 원본은 [BENCHMARK.log](../catch_decoder_target_audit_20261024/BENCHMARK.log)에 있어요.

이 값은 추론 난수 세 조건 중 네 지표 모두 원본 대비 하락폭 10⁻⁶ 이하인 유일한 조건을 사후 선택한 결과예요. 나머지 두 조건은 기준을 만족하지 못했어요.

### 4.2 재학습 3시드 재현 게이트 (2026-11-17)

[기록: [REPORT.md](REPORT.md), [위키 게이트 절](../catch_wiki/catch-journal-ext.md), `results/GATE_SUMMARY.json`]

| 자료 | ΔAUROC | ΔAP | ΔF1 | ΔAff-F1 | 시간 | 최대 GPU 메모리 |
|---|---:|---:|---:|---:|---|---|
| CalIt2 | −0.0015 | −0.0024 | −0.0032 | −0.0051 | 1.300→0.511 s (−60.7%) | 3,333.2→132.9 MiB (−96.0%) |
| GECCO | −0.0004 | +0.0012 | −0.0021 | −0.0008 | 44.03→18.63 s (−57.7%) | 1,372.5→569.3 MiB (−58.5%) |

Δ는 CATCH+SLR − 원본의 세 시드 평균이에요. 사전 기준은 통과했지만 차이가 대부분 음수라 "원본 시드 변동 안의 작은 하락"으로 읽어요(원본 시드 간 표준편차 CalIt2 AUROC 0.0063·Aff-F1 0.0345).

### 4.3 선행 연구 대비 비교: 특징 없는 선형 증류 (2026-11-17, 11-19)

[기록: [REPORT.md](REPORT.md), [위키 Stage 2·원문과의 차이 절](../catch_wiki/catch-journal-ext.md), `results/STAGE2_CORE.json`, `results/QV_PAPER.json`]

- 특징 경로 없이 입력에서 원본 출력으로 바로 가는 SLR-I가 CalIt2·GECCO에서 CATCH+SLR과 같은 품질을 0.78배 시간에 냈어요(CalIt2 AUROC .7707 대 .7689, GECCO .9643 대 .9645).
- 원문 절차 그대로인 QV-LD도 두 자료 모두 원본 품질을 재현했고 CATCH+SLR보다 시간에서 앞섰어요(0.72·0.75배).
- 따라서 "고정 특징 위 공유 선형 헤드(CATCH+SLR)"는 저널 신규성 근거가 되지 못했어요 [유도]. 연구의 중심은 이후 SLR-I로 옮겨 갔어요.

### 4.4 다섯 자료 비용·품질 (하네스, 3시드 평균, 2026-11-21)

[기록: `results/SLR_EXEC.json` `tables`, 판정 코드 [`code/judge_slr_exec.py`](code/judge_slr_exec.py), 사전 기준은 [PROTOCOL.md](PROTOCOL.md) "slr-exec" 절]

| 자료 | arm | AUROC | AP | F1 | Aff-F1 | 시간 s | GPU MiB | 파라미터 | 바이트 | MACs/창 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CalIt2 | CATCH | .7704 | .1127 | .1072 | .7357 | 1.288 | 3333.2 | 837.4M | 3.35 GB | 1.70G |
| CalIt2 | CATCH+SLR | .7689 | .1103 | .1040 | .7306 | 0.523 | 132.9 | 54,220 | 217 KB | 1.74M |
| CalIt2 | SLR-I | .7707 | .1123 | .1043 | .7320 | 0.390 | 132.9 | 37,056 | 148 KB | 73.7K |
| CalIt2 | QV-LD | .7707 | .1114 | .0971 | .7243 | 0.392 | 133.3 | 147,840 | 591 KB | 147K |
| GECCO | CATCH | .9648 | .4039 | .5110 | .9077 | 44.13 | 1372.5 | 210.7M | 843 MB | 1.94G |
| GECCO | CATCH+SLR | .9645 | .4051 | .5090 | .9069 | 18.38 | 569.3 | 218,432 | 874 KB | 18.7M |
| GECCO | SLR-I | .9643 | .4058 | .5095 | .9068 | 14.26 | 569.3 | 37,056 | 148 KB | 332K |
| GECCO | QV-LD | .9627 | .3979 | .5083 | .9075 | 14.45 | 581.2 | 2.99M | 12.0 MB | 2.99M |
| PSM | CATCH | .6090 | .3961 | .1106 | .8373 | 64.05 | 1579.3 | 3.83M | 15.3 MB | 146M |
| PSM | CATCH+SLR | .6082 | .3962 | .1110 | .8393 | 55.03 | 1564.9 | 211,664 | 847 KB | 57.6M |
| PSM | SLR-I | .6079 | .3966 | .1125 | .8417 | 33.64 | 1564.4 | 37,056 | 148 KB | 922K |
| PSM | QV-LD | .6602 | .4433 | .1226 | .8431 | 33.18 | 1652.3 | 23.0M | 92.2 MB | 23.0M |
| MSL | CATCH | .6745 | .1763 | .1403 | .7339 | 749.9 | 6629.8 | 837.5M | 3.35 GB | 46.8G |
| MSL | CATCH+SLR | .6520 | .1674 | .1368 | .7334 | 53.98 | 3429.9 | 207,392 | 830 KB | 102M |
| MSL | SLR-I | .6350 | .1594 | .1299 | .7305 | 32.99 | 3429.3 | 37,056 | 148 KB | 2.03M |
| MSL | QV-LD | .5870 | .1347 | .1267 | .4862 | 33.93 | 3855.1 | 111.5M | 446 MB | 112M |
| SMD | CATCH | .8014 | .1768 | .2390 | .8438 | 1827.9 | 5539.4 | 210.8M | 843 MB | 8.31G |
| SMD | CATCH+SLR | .8004 | .1752 | .2377 | .8462 | 530.5 | 4737.2 | 294,944 | 1.18 MB | 204M |
| SMD | SLR-I | .8003 | .1750 | .2376 | .8462 | 274.1 | 4737.8 | 37,056 | 148 KB | 1.40M |
| SMD | QV-LD | .8002 | .1708 | .2566 | .8194 | 277.7 | 4941.6 | 53.2M | 213 MB | 53.2M |

핵심 관찰:

- SLR-I는 MSL을 뺀 네 자료에서 CATCH와 AUROC·AP·F1·Aff-F1 모두 게이트 허용 폭 안이에요(최대 |Δ| .0044, PSM Aff-F1) [기록: [위키 slr-teacherfree 절](../catch_wiki/catch-journal-ext.md)]. MSL에서는 AUROC −.040·AP −.017이에요.
- SMD에서 SLR-I는 QV-LD와 같은 시간(274 대 278 s)에 크기 1/1,437(148 KB 대 213 MB)로 CATCH 품질을 재현했고, QV-LD는 Aff-F1 −.0244로 재현하지 못했어요. 이 비교는 사전 판정 규칙이 없던 항목이라 관찰로만 적어요.
- SMD에서 CATCH+SLR은 QV-LD보다 시간이 1.91배 길어 비용 이점이 없어요(사전 규칙 판정).
- 시간은 파라미터·MACs를 따르지 않아요. MSL에서 CATCH는 MACs가 SLR-I의 약 23,000배인데 시간은 약 23배예요. 공통 창 생성·이동과 점수 계산이 호출 시간의 대부분이기 때문이에요 [유도].

### 4.5 비용 분해, QV-LD 진단, INT8 참고선 (2026-11-24)

[기록: [위키 slr-measure 절](../catch_wiki/catch-journal-ext.md), 스크립트 `analysis/slr_measure/*.py`, 결과 `analysis/slr_measure/*.json`]

- SLR-I의 GPU 호출 시간 중 96.7–99.0%는 모델 밖 공통 처리(데이터 로더·점수 계산·임계값)예요. SMD 호출 274 s 중 모델은 2.8 s예요.
- 배치 1 지연(보조 자료): SLR-I 창당 합계 1.06–1.09 ms 중 모델 0.25 ms예요. CATCH/SLR-I 합계 시간 비는 3.5–12.1배, MACs 비는 36–5,136배예요.
- SLR-I 적합 시간은 교사 forward가 89–99%이고 닫힌 해 풀기는 약 0.1 s예요. SMD에서 SLR-I 적합(74 s)이 QV-LD(888 s)보다 짧은 것은 교사에 넣는 창 수 상한(60,000 대 566,533) 때문이고, MSL에서는 반대로 SLR-I 교사 시간이 더 길어요(357 대 270 s).
- CATCH INT8 참고선은 5자료 × 3시드 모두 품질을 유지했어요(최대 MSL ΔAUROC −.0043). 바이트 0.250–0.253배, BOPs 0.063–0.158배이고 시간은 "INT8 미지원"이에요.
- MACs 대표성: 큰 모델(CATCH·QV-LD)의 모델 연산은 MACs로 대표할 수 있지만, SLR-I 탐지 1창(모델+점수)은 MAC 비율이 .146–.147이라 MACs만으로는 부족해요.

### 4.6 SLR-I 손상 자료를 레이블 없이 가려낼 수 있는가 (2026-11-23)

[기록: [위키 slr-r2-check 절](../catch_wiki/catch-journal-ext.md), [`analysis/slr_check/slr_check.py`](analysis/slr_check/slr_check.py), `analysis/slr_check/SLR_CHECK_SUMMARY.json`]

- 정상 검증 창 5,000개에서 CATCH와 SLR-I 창 점수의 Spearman(D3)만 분리력이 있었어요. MSL .898–.905 대 나머지 ≥ .9966이에요. 공유 R²(D1)와 채널별 R² 최솟값(D2)은 분리력이 없었어요.
- 사전 규칙(D3 < .95 또는 D2 < .80)의 사후 일관성은 5/5였어요.
- QV-LD에 같은 D3를 적용하면 PSM 향상(ΔAUROC +.051, D3 .811)과 MSL 붕괴(ΔAff-F1 −.248, D3 .849)가 모두 낮은 D3로 나타나요. D3는 교사 이탈은 보지만 방향(향상·손상)은 구별하지 못해요. SMD는 불일치였어요(ΔAff-F1 −.0244인데 D3 .976).

### 4.7 교사 출력이 필요한가 (2026-11-23)

[기록: [위키 slr-teacherfree 절](../catch_wiki/catch-journal-ext.md), [`code/teacherfree.py`](code/teacherfree.py), [`code/judge_teacherfree.py`](code/judge_teacherfree.py), `results/SLR_TEACHERFREE.json`]

- 같은 크기·입력·점수 경로·λ 규칙에서 목표만 바꿔 비교했어요. 사전 규칙 판정은 "자료 의존"이에요. GECCO·MSL은 SLR-I가 낫고(GECCO AP +.245, MSL AUROC +.020), SMD는 교사 없는 쪽이 낫고(AUROC −.016, AP −.044), PSM은 같고, CalIt2는 혼재예요.
- 네 지표 모두 CATCH 허용 폭 안인 교사 없는 arm은 GECCO mean0, PSM TF-MR, SMD TF-AR로 자료마다 달라요. 어느 arm이 맞을지 미리 알 수 없어요 [유도].
- 해석: 증류의 남는 가치는 "조건부 품질 이득"보다 "CATCH 품질을 자료와 무관하게(MSL 제외) 재현한다"는 예측 가능성 쪽이에요 [유도].

### 4.8 참고 지표 (2026-11-25)

[기록: [위키 datasets](../catch_wiki/datasets.md) "무작위 기준선" 절]

- Aff-F1은 무작위 점수로도 .60–.68이 나와요. CATCH의 Aff-F1은 무작위보다 MSL +.057, PSM +.170 높고, MSL QV-LD(.486)는 무작위(.677)보다 낮아요.
- CalIt2 무작위 VUS-PR은 창 125 때문에 .257로 부풀어요. VUS-PR은 같은 자료 안 arm 비교에만 써요.

## 5. 연구 흐름과 판단

| 날짜 | 판단 | 근거 |
|---|---|---|
| 2026-11-17 | 재학습 3시드에서 학회 수치는 재현됐지만, 고정 특징 위 헤드(CATCH+SLR)는 더 단순한 입력→출력 선형 증류보다 나은 점이 없어 신규성 근거가 되지 못했어요. 나머지 비교군·MSL·PSM은 사전 중단 기준에 따라 실행하지 않았어요. | 4.2·4.3절, [REPORT.md](REPORT.md) |
| 2026-11-17 | 교사 없는 닫힌 해 선형(F1)은 신호가 없었고, 채널 관계 가설(F2)은 MSL에서만 격차가 있었지만 CATCH+SLR이 사전 허용치 안으로 줄이지 못했어요(F2b). | [`results/F1_RESULT.json`](results/F1_RESULT.json), [`results/F2b_MSL_LINEAR.json`](results/F2b_MSL_LINEAR.json) |
| 2026-11-19 | 비교군을 원문 절차(QV-LD)로 다시 구현하고 우리 변형(SLR-I)과 구분했어요. 원문 절차로도 CATCH+SLR의 차별점은 사라졌어요. | [`results/QV_PAPER.json`](results/QV_PAPER.json), 위키 "원문과의 차이" 절 |
| 2026-11-20 | 연구의 위치를 "학습된 시계열 이상 탐지 모델의 사후 압축"으로 정하고, 모델 크기를 주 비용 축으로, SLR-I를 주 방법으로 삼았어요. 비교 대상은 QV-LD와 사후 압축 기법(양자화·가지치기·지식 증류)이고, 처음부터 작게 학습한 모델은 참고선이에요. 장치 실측이 없어 엣지 장치 적합성은 주장하지 않아요. | 4.3·4.4절 |
| 2026-11-21 | SMD에서 CATCH+SLR의 시간 이점이 없고 SLR-I는 크기·품질에서 앞서서, 고채널 자료의 주장은 SLR-I 중심으로 하되 자료가 하나라 강하게 주장하지 않기로 했어요. | 4.4절 |
| 2026-11-22 | A1은 제안 기법에 넣지 않고 실패 조건 분석으로만 써요. | 6절 A1 항목 |
| 2026-11-23 | 연산량(MACs)을 핵심 비용 지표로 두고 시간을 함께 적기로 했어요. CATCH-small은 보조 실험으로만, KAN-AD·PatchAD·FITS는 인용만 하고, QV-LD가 불안정한 원인은 가설로 두었어요. | 3·4.5절 |
| 2026-11-24 | 자료별 시험 이상 비율을 정정했어요. INT8 양자화는 CATCH 참고선으로만 두고 SLR-I INT8은 보류했어요. 배치 1 지연은 보조 자료이고, QV-LD가 원본과 다르게 행동하는 것은 결함으로 봐요. | 4.5절, [DATASETS.md](DATASETS.md) 정정 문단 |
| 2026-11-25 | 무작위 기준선과 VUS-PR을 참고 지표로 더했어요. | 4.8절 |
| 이후 | SMAP은 쓰지 않고 창 길이에 따른 분석은 범위에서 뺐어요. | — |

정리하면 현재 근거가 허용하는 주장은 다음 범위예요 [유도].

- SLR-I는 학습된 CATCH의 출력을 채널 수와 무관한 148 KB 선형 모델로 증류해, 다섯 자료 중 네 자료에서 사후 선택 없이 CATCH 품질을 재현해요.
- 같은 위치의 원문 기준선 QV-LD는 크기가 채널 수의 제곱으로 커지고(SMD 213 MB, MSL 446 MB), 자료에 따라 원본에서 이탈해요(PSM 향상, SMD·MSL 하락).
- 시간 이득은 큰 CATCH 대비로는 크지만(SMD 1827.9→274.1 s), 작은 모델끼리는 공통 처리가 지배해서 차이가 거의 없어요.


## 6. 부작용, 한계, 실패

- SMD 메모리 문제: 공식 `CATCH.py` 397행이 쓰이지 않는 입력 창 복사본을 쌓아 SMD에서 약 20.7 GB를 써서 계정 상한을 넘었어요. 하네스로 고친 뒤 CATCH 프로세스 RSS는 6.3–6.4 GiB였어요. 공식 구현으로는 SMD를 재지 않았어요. 하네스 동등성은 CalIt2·MSL에서만 비트 단위로 확인했어요 [기록].
- QV-LD 미재현: MSL Aff-F1 .4862(무작위 .677보다 낮음), SMD Aff-F1 −.0244, PSM은 원본보다 AUROC +.051 높아요. 원본과 다르게 행동하므로 결함으로 봐요(11-24 결정). 원인은 가설로만 두었고 확인하지 않았어요.
- CPU에서 느림: SLR-I CPU 8스레드 시간은 GPU의 4.4(CalIt2)·13.5(GECCO)·19.8(PSM)배였어요. 사전 규칙(≤ 2배)이 성립하지 않아 SLR-I 시간은 GPU로 보고하고 CPU는 참고 행으로만 둬요. MSL·SMD CPU 값은 측정이 아니라 창·채널당 시간으로 늘린 예상값이에요.
- F 탈락: 채널 가중 공유 릿지는 MSL에서 SLR-I보다 AUROC −.0126 악화돼 채택하지 않았어요 [기록: `results/SLR_EXEC.json` `variants`].
- A1 탈락: 연속 채널 전용 릿지는 MSL 격차를 .040→.018로 줄였지만 규칙을 MSL을 보고 정했고, 독립 확인 자료 SMD에서 이득이 없었어요(ΔAUROC +.0004). 연속 채널이 많은 자료에서는 크기만 3–38배 커져요.
- SLR-I 실패 조건: 채널 성질이 섞인 MSL(55채널 중 54개 이진·상수)에서 원본보다 AUROC 0.040 낮아요. 손상 사례가 MSL 하나뿐이라 D3 진단의 민감도·특이도는 말할 수 없고, D3는 SLR-I를 적합한 뒤 계산하므로 "압축 전"이 아니라 "배포 전" 점검이에요.
- 학회 단계 한계: CalIt2 단일 학습 모델에서 같은 시험 자료로 구성 검토와 평가를 했고, 보고 수치는 사후 선택한 한 조건의 값이에요.
- 자료 한계: CalIt2는 쉬운 자료이고(교사 없는 TF-AR AUROC .803 > CATCH .770) 시험 이상이 74시점뿐이에요. MSL·SMD는 Wu & Keogh 등이 결함 가능 자료로 본 자료예요. CalIt2·GECCO 학습 구간에는 레이블 오염(5.24%·1.44%)이 있어요. 우리 원본은 `detect_label` 설정이라 원논문의 `detect_score` 설정 수치(CalIt2 AUROC .838)와 직접 비교할 수 없어요.
- 측정 과정에서 바로잡은 오류: 학습 프로세스 안에서 잰 메모리(두 arm이 같게 나옴), `inference_mode`에서 MACs가 0으로 잡힌 첫 계측, SMD mean0의 0/0 NaN(보호값을 부호 교대 1e-4로 정정)은 폐기하거나 정정했어요.
- 연구 중 바로잡은 가정 두 가지:
  1. "MSL은 채널 관계가 강하다"고 봤지만, 실제로는 55채널 중 54개가 이진·상수이고 평균 |채널 간 상관|은 0.0014였어요.
  2. "CATCH 특징은 비선형 병목"이라고 봤지만, 입력→특징 검증 R²가 0.987 이상으로 거의 선형이었어요.
- 실행하지 않은 것: 양자화·가지치기·KD 비교군(INT8 참고선 제외), 엣지 장치 실측, SLR-I INT8, 새 자료에서의 D3 전향 검증, 다수 개체 총메모리 측정은 하지 않았어요.

## 7. 남은 과제

1. 주 평가 지표를 사전에 하나로 고정하는 것(후보는 AUROC 또는 VUS-PR)이에요.
2. 두 번째 원본 모델에서도 SLR-I가 성립하는지 확인하는 것이에요. 지금은 CATCH 하나만 봤어요.
3. 채널 성질이 섞인 다른 자료에서 실패 조건을 다시 확인하는 것이에요. 지금은 MSL 하나뿐이에요.
4. D3 임계값을 새 자료·새 원본 설정에서 사전 등록한 뒤 전향 검증하는 것이에요. 설계안만 있고 실행하지 않았어요.
5. 양자화·가지치기·지식 증류 비교군을 같은 조건에서 실행하는 것이에요(현재는 CATCH INT8 참고선만 있어요).

## 8. 재현 방법

시드별 학습 산출물(체크포인트 등 약 27 GB)은 올리지 않았으므로, 아래 순서로 다시 만들어야 해요. 평가한 환경은 Python 3.10.12, PyTorch 2.14.1(CUDA 13.0), NumPy 1.26.4, RTX A6000이에요.

1. CATCH 공식 구현을 `research/catch_efficiency_20261020/vendor/CATCH`에 받아요. 상류 저장소는 <https://github.com/decisionintelligence/CATCH>이고 사용한 커밋은 `3647c69`예요. 의존 패키지는 상류 저장소의 안내를 따라요. 우리 코드는 이 경로를 `sys.path`에 넣어 써요([`code/gate.py`](code/gate.py)).
2. 자료를 받아요. [`code/fetch_data.py`](code/fetch_data.py)가 TAB 공개 묶음에서 필요한 CSV와 `DETECT_META.csv`만 받아 `data/`에 둬요.
3. 원본 학습과 CATCH+SLR 적합: `python code/gate.py <자료> <시드>`. 결과는 `runs/<자료>/seed<시드>/`에 쌓여요.
4. SLR-I 적합: `python code/stage2.py qv <자료> <시드>`. QV-LD는 [`code/qv_paper.py`](code/qv_paper.py)의 `fit`·`measure`, F·A1은 [`code/slr_variants.py`](code/slr_variants.py)예요.
5. 비용·품질 측정: `python code/measure_h.py <자료> <시드> <arm> harness`를 새 프로세스에서 실행하고, `python code/judge_slr_exec.py`로 `results/SLR_EXEC.json`을 만들어요.
6. 보조 분석은 [`code/teacherfree.py`](code/teacherfree.py)(교사 없는 비교), [`analysis/slr_check/slr_check.py`](analysis/slr_check/slr_check.py)(D3), `analysis/slr_measure/`(시간 분해·MACs·INT8), `analysis/slr_refmetrics/`(무작위 기준선·VUS-PR)에 있어요.

각 스크립트 첫 주석에 사용법이 있고, 판정 기준과 실행 순서는 [PROTOCOL.md](PROTOCOL.md)의 해당 절을 따라요. 결과 파일은 덮어쓰지 않게 만들어져 있어서, 다시 실행하려면 기존 출력을 옮겨 두어야 해요.

## 9. 관련 문서

- [학회 논문 최종본 PDF](../catch_paper_draft_20261026/CATCH_PAPER_FINAL.pdf)

- [REPORT.md](REPORT.md): 저널 확장 Stage 1·2 최종 보고서(11-17)
- [PROTOCOL.md](PROTOCOL.md): 모든 실험의 사전 판정 기준
- [WHY_WEAK.md](WHY_WEAK.md), [WHY_WEAK_MSL.md](WHY_WEAK_MSL.md): CATCH+SLR이 SLR-I보다 약했던 이유와 MSL 예외
- [DIRECTIONS.md](DIRECTIONS.md), [LITERATURE.md](LITERATURE.md), [LITERATURE_A.md](LITERATURE_A.md): 방향 검토와 선행 연구
- [위키: CATCH 저널 확장](../catch_wiki/catch-journal-ext.md), [위키: 실험 자료](../catch_wiki/datasets.md), [위키: 학회 논문](../catch_wiki/catch-paper-final.md)
- [학회 논문 폴더](../catch_paper_draft_20261026/README.md)
