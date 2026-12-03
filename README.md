# CATCH 경량화 연구 (SLR)

학습이 끝난 시계열 이상 탐지 모델 CATCH를 작은 선형 모델로 사후 압축하는 연구예요.
학회 단계에서는 CATCH의 복원 헤드를 공유 선형 복원기(CATCH+SLR)로 바꿨고,
이후 입력 창에서 CATCH 출력으로 바로 증류하는 148 KB 선형 모델(SLR-I)로 중심을 옮겨
다섯 공개 자료에서 검증했어요. 결과와 한계는 아래 정리 문서에 있어요.
기본 자료 범위는 CATCH 연구와 직접 연결된 자료로 제한했어요.

## 먼저 읽을 자료

- [CATCH 경량화 연구 정리(SLR): 문제·방법·결과·판단·한계](research/catch_journal_ext_20261116/SUMMARY.md)
- [논문 원고·그림 안내](research/catch_paper_draft_20261026/README.md)
- [전체 연구 보고서](research/catch_paper_draft_20261026/FULL_RESEARCH_REPORT.md)
- [경량 복원기 실험](research/catch_lightweight_decoder_20261023/)
- [교사 목표와 입력 목표의 대조](research/catch_decoder_target_audit_20261024/)

## CATCH 연구 자료

| 위치 | 내용 |
|---|---|
| [catch_efficiency_20261020](research/catch_efficiency_20261020/) | 초기 추론 효율 분석, 원본 코드·데이터·실행환경 |
| [catch_inference_design_20261020](research/catch_inference_design_20261020/) | 추론 경로 설계와 단계별 비용 분석 |
| [catch_affine_fusion_20261020](research/catch_affine_fusion_20261020/) | 학습 없는 연속 선형층 합성 대조 |
| [catch_baseline_reproduction_20261021](research/catch_baseline_reproduction_20261021/) | 공개 기준선 재현과 체크포인트 |
| [catch_calit2_transfer_20261022](research/catch_calit2_transfer_20261022/) | CalIt2 체크포인트에서의 변환 검증 |
| [catch_architecture_cause_20261022](research/catch_architecture_cause_20261022/) | 복원 경로 구조와 비용 집중 원인 분석 |
| [catch_lightweight_decoder_20261023](research/catch_lightweight_decoder_20261023/) | 경량 복원기 적합·평가 |
| [catch_decoder_target_audit_20261024](research/catch_decoder_target_audit_20261024/) | 목표 선택 대조와 전체 예측 비용 측정 |
| [catch_paper_draft_20261026](research/catch_paper_draft_20261026/) | 원고, 연구 보고서, 인용 근거와 그림 |
| [catch_journal_ext_20261116](research/catch_journal_ext_20261116/) | 저널 확장 검토: 재학습 다중 시드·다섯 자료 재현, SLR-I·QV-LD 비교, 비용 측정 |

[generated-images/](generated-images/)의 그림과 CATCH 실행환경은 기존 위치를
유지했어요. 개별 실험의 실행 방법과 검증 결과는 해당 폴더의 문서를 참고하세요.

## 자료 접근 범위

사용자의 명시적인 요청 없이는 CATCH 외 연구 자료를 읽거나 검색하지 않아요.
관련 없는 과거 세션·메모리도 찾아 읽거나 연구 근거로 사용하지 않아요.
세부 규칙은 [AGENTS.md](AGENTS.md)에 정리했어요.

이전 연구 보관 폴더 `archive/legacy_rca_20261028/`는 2026-10-28의
명시적인 삭제 요청에 따라 제거했어요. 사용 중인 TORAI 재현 폴더와
도구 운영 기록·공통 실행환경은 유지하지만 CATCH 연구의 열람 대상에서는 제외해요.

CATCH 타입 검사는 각 `research/catch_*/pyrightconfig.json`을 사용해요.
