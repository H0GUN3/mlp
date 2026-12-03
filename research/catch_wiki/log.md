# 위키 변경 기록

## [2026-11-02] setup | CATCH 위키 초기화

- 운영 규칙과 색인을 생성하고 프로젝트 지침 및 `llm-wiki` 스킬에 연결했다.
- 연구 원자료 수집, 외부 전송, 연구 주장 작성은 수행하지 않았다.

## [2026-11-02] config | 관련 연구 작업의 기본 사용으로 전환

- 연구 질의·분석에서는 색인을 먼저 확인하고, 요청된 연구 정리 작업의 새 근거를 반영하도록 운영 규칙을 변경했다.
- 단순 질의는 읽기만 하며, 기존 연구 자료의 일괄 수집은 실행하지 않았다.

## [2026-11-02] config | 연구·개발 공통 활용으로 확장

- 연구 결과뿐 아니라 코드 구조·설계 이유·확인된 오류 원인·검증 결과도 해당 작업 범위에서 축적하도록 변경했다.
- 기존 CATCH 위키 경로를 유지하며 별도 `.omo/wiki/`는 만들지 않았다. 실제 지식 수집은 아직 실행하지 않았다.

## [2026-11-16] ingest | CATCH 논문 V4 정리

- `catch_paper_draft_20261026/CATCH_PAPER_V4.pdf`, `REFERENCE_CHECKS.md`, `README.md`를 읽고 CATCH 논문 V4 페이지를 추가했다(같은 날 최종본 페이지로 대체).
- 비용 감소율과 AUROC 차이는 표 값으로 재계산해 확인했다. PDF 추출에서 빠진 수식·일부 MSE 값은 미확인으로 남겼다. 새 실험은 없다.
- 보류했던 선행 후보(Medellin 지하철 MDPI 논문)를 게재본 PDF 사본으로 확인해 차이를 추가했다. 그 밖의 문헌 조사는 하지 않았다.

## [2026-11-16] ingest | CATCH 논문 최종본으로 교체

- 사용자가 최종본으로 지정한 `.ovis/추론_비용_절감을_위한_..._CATCH_경량화-20261116-032111-783ddfbc.pdf`를 읽고 [CATCH 논문 최종본](catch-paper-final.md)을 작성했다.
- V4 페이지는 삭제하고, V4 대비 변경점과 Medellin 논문 대조를 최종본 페이지에 옮겼다. 원자료 파일은 옮기거나 지우지 않았다.
- 이후 사용자 승인으로 `catch_paper_draft_20261026/`의 이전 파일 전부와 `.ovis`의 이전 CATCH PDF 4개를 그 폴더의 `archive/`로 옮기고,
  최종본 사본 `CATCH_PAPER_FINAL.pdf`와 새 README를 두었다. 최종본 페이지의 출처 경로를 그에 맞게 고쳤다.

## [2026-11-16] query | CATCH 실험·해석 점검

- `catch_decoder_target_audit_20261024/BENCHMARK.log`와 근거 문서를 읽어 조건별 시간·지표, 파라미터 분해, 메모리 구성,
  보조 손실 생략의 몫을 확인하고 [CATCH 논문 최종본](catch-paper-final.md)에 "실험·해석 점검" 절을 추가했다. 새 실험은 없다.

## [2026-11-16] ingest | 저널 확장 Stage 1 게이트

- `catch_journal_ext_20261116/`의 게이트 결과(CalIt2·GECCO 각 3시드, 새 프로세스 비용 측정)와 문헌 조사를 읽고
  [CATCH 저널 확장 Stage 1 게이트](catch-journal-ext.md)를 추가했다. 기존 페이지와 원자료는 수정하지 않았다.

## [2026-11-17] ingest | 저널 확장 Stage 2 핵심 비교

- `results/STAGE2_CORE.json`(CalIt2·GECCO, QV-distill·CATCH-small, 3시드)을 읽고 [CATCH 저널 확장](catch-journal-ext.md)에
  핵심 비교 절을 추가했다. 사전 중단 기준(차별점 소멸) 충족으로 나머지 비교는 하지 않았다.

## [2026-11-17] ingest | 방법 논문 방향 F1·F2 확인

- `results/F1_*.json`, `results/F2_RESULT.json`을 읽고 [CATCH 저널 확장](catch-journal-ext.md)에 두 방향의 신호 유무를 추가했다.
- `results/F2b_MSL_LINEAR.json`을 읽고 같은 페이지에 MSL Linear 결과를 추가했다.

## [2026-11-17] ingest | 저널 확장 최종 정리

- 최종 `REPORT.md`와 `results/`를 대조해 [CATCH 저널 확장](catch-journal-ext.md)에 "최종 결론"을 추가하고,
  [CATCH 논문 최종본](catch-paper-final.md)의 선행 대조 절에서 연결했다. 실험 자료는 옮기거나 지우지 않았다.

## [2026-11-17] ingest | 방법 방향 검토의 확인된 사실

- `analysis/`의 레이블 없는 계산(QUADFORM, DATA_PROPS, FACTOR_CHECK, PROFILE)을 읽고 [CATCH 저널 확장](catch-journal-ext.md)에
  "확인된 구조적 사실"을 추가했다. 시험 레이블 기반 사후 단서와 방향 제안은 위키에 넣지 않았다.

## [2026-11-17] ingest | 방향 A 중단과 MSL 격차 원인

- `analysis/FABLE_CHECKS.json`, `analysis/A_VARIANTS_DEV.json`, `runs/*/A_RESULT.json`을 읽고 [CATCH 저널 확장](catch-journal-ext.md)에
  MSL 격차 원인(채널 공유 적합 부산물)과 A의 개발 자료 실패를 추가했다. Fable 자문 가설 중 확인되지 않은 것은 넣지 않았다.

## [2026-11-17] ingest | Linear가 QV보다 약했던 이유

- `WHY_WEAK.md`와 `analysis/why/`(저장 원본 위 닫힌 해 릿지, 프로파일)를 읽고 [CATCH 저널 확장](catch-journal-ext.md)에
  확인된 판정(H1 확인, H2 전제 반박·CalIt2만 근사 열세, H3 확인, H4 확인)과 MSL 상충 기록을 추가했다. 원자료는 수정하지 않았다.

## [2026-11-17] ingest | MSL에서 Linear가 QV보다 나았던 이유

- `WHY_WEAK_MSL.md`와 `analysis/why/`(MSL 시드 0–2, 저장 원본 위 닫힌 해 릿지, 채널별 QV 변형, 시험 격차 분해)를 읽고
  [CATCH 저널 확장](catch-journal-ext.md)에 MSL 절을 추가했다. 원자료는 수정하지 않았다.

## [2026-11-19] update | QV 비교의 원문 일치 여부 정정

- Quo Vadis 4.3절 원문을 다시 확인하고 [CATCH 저널 확장](catch-journal-ext.md)의 "QV-distill"을 "QV 변형"으로 고쳤다.
  원문과 다른 우리 선택(정규화 공간, 채널 공유, 닫힌 해 릿지, 마스크 난수 교사 쌍)을 "원문과의 차이"로 정리했다.
- 원문 절차 그대로의 적용(QV-원문)은 결과 전에 `PROTOCOL.md` 2026-11-19 절에 기준을 고정했다. 결과는 아직 없다.

## [2026-11-19] ingest | QV-원문 결과

- `results/QV_PAPER.json`과 `logs/QVPAPER_JUDGE.log`를 읽고 [CATCH 저널 확장](catch-journal-ext.md)의 "원문과의 차이"에 결과와 해석을 추가했다.

## [2026-11-19] ingest | QV-원문 에포크 상한 100

- `results/QV_PAPER100.json`과 `logs/QVPAPER100_JUDGE.log`를 읽고 [CATCH 저널 확장](catch-journal-ext.md)에 민감도 결과를 추가했다.

## [2026-11-22] ingest | F·A1 판정과 A1 실패 조건 분석

- `results/SLR_EXEC.json`과 slr-exec 보고서를 읽고 [CATCH 저널 확장](catch-journal-ext.md)에 F 기각, A1을 실패 조건 분석으로 둔다는 판단을 추가했다. 원자료는 수정하지 않았다.

## [2026-11-23] ingest | slr-r2-check 레이블 없는 SLR-I 적용 진단

- `analysis/slr_check/` 결과와 `~/.dori/reports/2026-11-23-slr-r2-check.md`를 읽고 [CATCH 저널 확장](catch-journal-ext.md)에 사후 일관 5/5, 분리력은 D3만, 항등 R²는 조건 아님, 한계(사후·손상 1건·배포 전 진단·이상 창 차이 미검출)를 추가했다. 원자료는 수정하지 않았다.

## [2026-11-23] ingest | slr-teacherfree 교사 출력 목표 대 교사 없는 같은 크기 선형

- `results/SLR_TEACHERFREE.json`, 측정 JSON, `analysis/slr_teacherfree/NAN_PROBE.log`, PROTOCOL `slr-teacherfree` 절, `~/.dori/reports/2026-11-23-slr-teacherfree.md`를 읽고 [CATCH 저널 확장](catch-journal-ext.md)에 `slr-teacherfree (2026-11-23)` 절을 추가했다: 주 비교 판정 '자료 의존', 최댓값 조합 비교의 편향과 SMD 단일 arm 비교, 교사 없는 arm의 지표 붕괴 사례, SLR-I의 CATCH 재현(MSL 제외), CATCH 대비 단일 arm 검산(전 지표 이상인 arm 없음, 허용 폭 안 3개), 원문형 OLS-AR, mean0 보호값 v3 경위. 원자료는 수정하지 않았다.


## [2026-11-24] ingest | 실험 자료의 이상 비율·형태와 해석 주의점

- `research/catch_journal_ext_20261116/data/`(TAB 묶음, `DETECT_META.csv`), lane slr-bench-check 집계 `~/.dori/scratch/slr-bench-check/tab_stats.json`과 보고서를 읽고 [실험 자료의 이상 비율·형태](datasets.md)를 만들었다: 5개 자료의 학습/시험 이상 비율·구간, TAB 긴 형식, 지표별 해석 주의점(PSM은 AUROC 중심 등), CATCH 설정 차이. CalIt2 이상 수는 원자료로 다시 세어 일치를 확인했다. `DATASETS.md`의 "시험 이상 비율" 오기는 기록만 하고 수정하지 않았다. 원자료는 수정하지 않았다.

## [2026-11-24] update | DATASETS.md 이상 비율 열 정정 반영

- 형 승인으로 `catch_journal_ext_20261116/DATASETS.md`의 "시험 이상 비율(META)" 열 이름을 "전체 이상 비율(META)"로 고치고 시험 구간 비율 열과 정정 메모를 더했다. [실험 자료의 이상 비율·형태](datasets.md)의 미수정 표시를 갱신했다.


## [2026-11-25] update | slr-measure 결과 반영

- lead 요청으로 [CATCH 저널 확장](catch-journal-ext.md)에 "slr-measure (2026-11-24)" 절을 더했다: 측정 7가지 결론(SLR-I CPU·GPU 시간, 적합 시간 분리, QV-LD D3, MACs 범위, CATCH INT8 참고선, 배치 1 지연, MACs 대표성), 비용 보고 원칙, INT8 방식·출처. 근거는 `catch_journal_ext_20261116/PROTOCOL.md` slr-measure 절과 `analysis/slr_measure/` 결과, `~/.dori/reports/2026-11-24-slr-measure.md`. `datasets.md`는 다른 lane 작업 중이라 건드리지 않았다. 원자료는 수정하지 않았다.

## [2026-11-25] update | 무작위 기준선·VUS-PR 해석 주의 반영

- lead 요청으로 [실험 자료의 이상 비율·형태](datasets.md) 해석 주의점에 "무작위 기준선 (slr-refmetrics)" 절을 더했다: 자료별 무작위 AUROC·AP·F1·Aff-F1·VUS-PR(창 길이 포함) 표, Aff-F1 무작위 바닥 .60–.68, CalIt2 무작위 VUS-PR .257 부풀림으로 자료 간 비교 금지, acf numpy 대체의 원문 소스 대조(차이 ≤ 1.6e-15, 창 길이 동일, 설치 패키지와 직접 대조는 못 함). 근거는 `catch_journal_ext_20261116/PROTOCOL.md` slr-refmetrics 절, `analysis/slr_refmetrics/`(REFMETRICS_SUMMARY.json, ACF_CHECK.json), `~/.dori/reports/2026-11-24-slr-refmetrics.md`. 원자료는 수정하지 않았다.
