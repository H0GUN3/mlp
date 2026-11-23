# 초안 근거와 확인 범위

작성일: 2026-10-26. 새 실험은 수행하지 않았다.

## 실험 근거

- `../catch_decoder_target_audit_20261024/REPORT.md`
- `../catch_decoder_target_audit_20261024/ANALYSIS.json`
- `../catch_decoder_target_audit_20261024/VERIFY.json`
- `../catch_decoder_target_audit_20261024/PARAMETERS.json`
- `../catch_decoder_target_audit_20261024/PROTOCOL.md`

비용은 기존 indexed 점수 루프 시간이 아니라 최신 전체 예측 API 측정값이다.
품질은 세 추론 난수의 지표 평균이다. 실험 수·입력 창 수·독립 학습 수를
혼동하지 않았다. 추가 데이터나 신경망 재학습은 없다.

## 문헌별 원문과 확인

1. 데이터 도메인: UCI 공식 설명
   `https://archive.ics.uci.edu/ml/datasets/CalIt2+Building+People+Counts`
   (현재 데이터셋 ID156, DOI10.24432/C5NG78).
   30분 단위15주, 입실9/퇴실7 흐름, 회의·행사 등 출입량 증가의 탐지 목적을
   확인했다. 로컬 `catch_baseline_reproduction_20261021/data/CalIt2.csv`의
   두 흐름 ID와30분 간격도 대조했다. 입력 두 채널을 묶으면5040시점이며,
   별도 label 계열은 입력 특징으로 사용하지 않는다. 원자료 전체를 새로
   다운로드하거나 값 단위 재현을 다시 수행한 것은 아니다.
2. CATCH: `https://arxiv.org/abs/2410.12261v3`,
   `https://arxiv.org/html/2410.12261v3`.
   저자·제목·ICLR2025 수록 정보와 기존 연구에서 사용한 v3를 확인했다.
   최신 v5가 존재하지만, 이를 실험한 것으로 표기하지 않았다.
3. RevIN: 저자 공식 저장소
   `https://raw.githubusercontent.com/ts-kim/RevIN/master/README.md`.
   창별·변수별 통계와 정규화/역정규화 구조를 확인했다.
   공식 페이지는 ICLR2022로 표기하며 README의 BibTeX 연도2021과 다르다.
   초안은 학회 연도2022를 사용했다.
4. Hinton et al.: `https://arxiv.org/abs/1503.02531`.
   교사–학생 증류의 배경으로 인용했으며 우리의 세부 구조와 동일하다고
   주장하지 않는다.
5. AnomalyLLM:
   `https://www.ijcai.org/proceedings/2024/239`,
   `https://www.ijcai.org/proceedings/2024/0239.pdf`.
   저자·제목·쪽수·DOI와 특징 불일치 기반 탐지를 확인했다.
6. AnoMix: `https://arxiv.org/abs/2610.29063`,
   `https://arxiv.org/html/2610.29063v1`.
   2026-10-21 공개, 여러 교사의 점수 순위 감독과 별도 학생 구성을 확인했다.
   원고의 NeurIPS2026 채택 표기와 별개로 참고문헌은 arXiv 버전을 가리킨다.
7. TSFM 증류 공개 원고:
   `https://raw.githubusercontent.com/moonzymoon/tsfm-distillation-artifacts/main/paper/main.tex`.
   제목, 교신저자 Yao Zhang과 공동저자 Yanling Li/Yichen Wang,
   점수·순위·예측값 전달 인터페이스를 본문에서 확인했다.
   `https://zenodo.org/records/23623799`는 연관 아티팩트다.
   동료심사를 마친 게재 논문으로 취급하지 않았고, 저자 보고 실험을 재현하지 않았다.
8. Ridge 회귀: Crossref의 출판사 기탁 서지정보
   `https://api.crossref.org/works/10.1080/00401706.1970.10488634`.
   제목·저자·연도·권호·쪽수·DOI를 확인했다.
   초안의 실제 목적함수와 규제 강도는 실행한 실험 코드에 근거한다.
9. Affiliation 지표: `https://arxiv.org/abs/2206.13113`,
   DOI 10.1145/3534678.3539339. 저자·KDD2022·쪽수를 확인했다.
   지표를 단순 정답률이나 point-adjusted F1과 혼동하지 않았다.

## 보류한 선행 후보

MDPI *A Multimodal Learning Approach for Protecting the Metro System of Medellin
Colombia Against Corrupted User Traffic Data*는 검색 발췌에 고정 인코더와
복원기 대체가 나타나지만 본문/PDF 접근이 차단됐다.
정확한 학습 목표와 우리 방법의 차이를 충분히 확인하지 못해 본문에
확정적인 비교를 넣지 않았다. 따라서 동일 조합의 선행 부재나 세계 최초를
확정한 초안이 아니다.

## 그림과 편집 상태

- 본문에 연결한 최종 그림은 `architecture.png`와 `architecture.svg`다.
- 초기 생성 이미지 두 개는 구조/차원 오류가 있어 초안에 사용하지 않았다.
- 최종 벡터 그림과 렌더링을 별도로 검수했다. 상세 기록은 `FIGURE_QA.md`.
- 저자·소속·투고처 양식은 지정되지 않아 임의로 넣지 않았다.
- 실제 제출 전 문헌 판본과 제출처의 형식 요건에 맞춘 편집은 별도다.

## 이야기 흐름을 보강하면서 지킨 구분

- 연구 분야는 시계열 이상 탐지의 추론 효율화, 검증 사례는 건물 출입량이다.
  데이터 이름만으로 산업 설비 고장·사이버 침입·서버 장애 연구로 꾸미지 않았다.
  건물 출입량은 평가 사례이며, 도메인을 좁혀 그 분야 최초라고 주장하지 않는다.
- 측정한 문제는 이 설정의 큰 복원 비용이다. 현장 배포 실패나 장비 부족이
  실제로 관측됐다고 쓰지 않았다.
- 인코더 고정은 원본 활용과 변경 효과 분리를 위한 선택이며 필요성 증명은 아니다.
- 선형을 처음부터 최선으로 확신했다고 쓰지 않았다. 후보는 고정해 비교했고,
  결과를 보고 간단한 선형을 주요 사례로 정리한 흐름을 드러냈다.
- ‘시험 자료로 모델 선택을 하지 않았다’는 넓은 표현을 고쳤다.
  계수 적합·학습 상태 선택에는 사용하지 않았으나 후보 비교·해석에는
  시험 결과를 사용했음을 구분했다.
- 예측 API 계산시간과 실제 행사 시작 후 경보까지의 시간은 다르다.
  온라인 조기 경보 개선을 주장하지 않고, 한 사건의 최초 양성 위치
  지연과 엄격 비악화 기준 미통과도 남겼다.
- 기존 수치·원시 결과·그림은 변경하지 않았다.
