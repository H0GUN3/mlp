# CATCH 논문 초안

- [PAPER_DRAFT_V1.md](PAPER_DRAFT_V1.md): 최신 r3 규칙과 기존 CATCH 근거로 새로 작성한 한국어 논문 초안. 최종 아이콘 구조 그림과 비용·품질·목표 대조 표를 포함하며 실제 2단 5쪽 조판은 확인하지 않았다.
- [PAPER_DRAFT_V1_REVIEW.md](PAPER_DRAFT_V1_REVIEW.md): 인용 발생 위치별 원문 대조, 핵심 수치 근거, 피드백 반영과 미확정 편집 사항.
- [CATCH_PAPER_V4.pdf](CATCH_PAPER_V4.pdf): 참고 논문의 전개·표현·지면 구성을 반영한 V4 출력본. 실제 A4 5쪽을 확인했다.
- [CATCH_PAPER_V4.odt](CATCH_PAPER_V4.odt): 본문과 표를 편집할 수 있는 V4 문서.
- [PAPER_FIVE_PAGE_DRAFT_V4.md](PAPER_FIVE_PAGE_DRAFT_V4.md): V4 원고 소스. 비용·탐지 품질 통합표와 한영 캡션을 포함하며, 기존 V3는 보존했다.
- [REPRODUCIBILITY_V4.md](REPRODUCIBILITY_V4.md): V4와 관련된 작업용 재현 기록. 논문 본문에는 포함하지 않는다.
- `PAPER_DRAFT.md`: 초록과 서론–배경 및 방법의 위치–데이터와 실험 방법–결과–논의–한계와 결론의6개 절.
- `FULL_RESEARCH_REPORT.md`: 2026-10-26 기준의 완전한 연구 보고서. 데이터 도메인, 코드 대조 계산 절차, 실험 통제, 최신 결과, 한계와 재현 근거를 포함한다.
- `architecture.png`: 본문에 연결된 **3760×2000** 최종 그림.
- `architecture.svg`: 확대·편집 가능한 벡터 원본.
- `FIGURE_QA.md`: 그림의 구조·차원·연결 검수 기록.
- `REFERENCE_CHECKS.md`: 실험 근거, 문헌 확인 범위, 공개 원고의 지위.
- `PAPER_FIVE_PAGE_DRAFT.md`: 요청된 5장 구성의 새 논문 원고. 기존 초안과 별도 파일이다.
- [PAPER_FIVE_PAGE_DRAFT_V2.md](PAPER_FIVE_PAGE_DRAFT_V2.md): 탐지의 필요성과 품질·실행 비용에서 출발하도록 국영문 초록과 서론을 다듬고, “이 연구”로 표현을 통일한 V2.
- [PAPER_FIVE_PAGE_DRAFT_V3.md](PAPER_FIVE_PAGE_DRAFT_V3.md): 학습 후 복원 후단 대체라는 중심 질문에 맞춰 개정한 V3. 전체 예측 호출 비용 감소와 평균 품질, 전 지표 비악화 1/3조건을 함께 보고하고 목표·용량 대조를 설계 근거로 연결한다.
- [REPRODUCIBILITY_V3.md](REPRODUCIBILITY_V3.md): V3 본문에서 분리한 구현 대응, 난수·캐시 순서, 중심화 릿지 해와 잔차 학습 세부 사항.
- `PAPER_FIVE_PAGE_NOTES.md`: 저자·소속, 조판 분량, 그림 배치와 서지 확인을 위한 편집 메모.

수치와 결론은 기존 실험을 사용했다. 이번 작업에서 새 학습·추론 실험은 없다.
기존 `PAPER_DRAFT.md`는 이 폴더의 검수된 `architecture.png`를 사용한다. 새 `PAPER_FIVE_PAGE_DRAFT.md`는 `../../generated-images/ig_0b85227f83fd61eb016adf7767545087d0b4e902d3e34bddbf.png`의 검수된 비교 구조 그림을 사용한다.

## V4 문서 생성

`build_formatted_paper.py`는 설치된 `.venv-eadro`의 문서 처리 패키지로 ODT를 생성하며, LibreOffice가 PDF로 변환한다. 전역 패키지는 변경하지 않았다.

```sh
/home/gnho1236/r2/.venv-eadro/bin/python build_formatted_paper.py
libreoffice -env:UserInstallation=file:///tmp/catch-paper-lo-20261027 --headless --convert-to pdf --outdir . CATCH_PAPER_V4.odt
```

참고 PDF에서는 장·절의 전개, 첫 쪽 요약, 두 단 본문, 표·그림 배치를 참고했다. 참고 논문의 연구 내용·저자·소속·지원 사업·학회 표시는 옮기지 않았으며, CATCH 원고의 저자 정보는 제공되지 않아 기입하지 않았다.

지면은 A4이며, 국영문 요약을 첫 쪽에 두고 본문은 두 단으로 구성했다. 구조 그림과 비용·품질 통합표는 두 단을 가로지르는 너비로 배치한다. 참고 PDF의 재단 크기를 복제하는 대신 전체 구성과 표현 방식을 적용했다.
