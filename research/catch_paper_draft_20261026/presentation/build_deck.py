"""Build the CATCH presentation from the lab template (python-pptx).

Usage: python render_equations.py && python build_deck.py
Content follows the final paper (../CATCH_PAPER_FINAL.pdf) section by section.
"""
import copy
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.pptx"
OUT = HERE / "CATCH_PRESENTATION.pptx"
FIG = HERE / "fig"

BOLD_FONT = "프리젠테이션 7 Bold"
REG_FONT = "프리젠테이션 4 Regular"
NAVY = RGBColor(0x1E, 0x3A, 0x8A)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
LIGHT_LINE = RGBColor(0xD9, 0xE0, 0xEB)
DARK = RGBColor(0x33, 0x33, 0x33)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0x66, 0x66, 0x66)
CENTER = 13.333 / 2

MARKUP = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\})")


def add_runs(p_el, text, font, size=None, color=None, bold=None):
    for part in MARKUP.split(text):
        if not part:
            continue
        baseline = None
        if part.startswith("_{"):
            part, baseline = part[2:-1], "-25000"
        elif part.startswith("^{"):
            part, baseline = part[2:-1], "30000"
        r = etree.SubElement(p_el, qn("a:r"))
        rpr = etree.SubElement(r, qn("a:rPr"), lang="ko-KR", altLang="en-US", dirty="0")
        if size:
            rpr.set("sz", str(int(size * 100)))
        if baseline:
            rpr.set("baseline", baseline)
        if bold is not None:
            rpr.set("b", "1" if bold else "0")
        if color is not None:
            fill = etree.SubElement(rpr, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr"), val=str(color))
        for tag in ("a:latin", "a:ea"):
            etree.SubElement(rpr, qn(tag), typeface=font, charset="-127")
        etree.SubElement(r, qn("a:t")).text = part


def fill_body(shape, items):
    tb = shape.text_frame._txBody
    for p in tb.findall(qn("a:p")):
        tb.remove(p)
    for level, text in items:
        p = etree.SubElement(tb, qn("a:p"))
        if level == 0:
            add_runs(p, text, BOLD_FONT)
        else:
            etree.SubElement(p, qn("a:pPr"), lvl="1")
            if text:
                add_runs(p, text, REG_FONT, 20)
            else:
                etree.SubElement(p, qn("a:endParaRPr"), lang="ko-KR", sz="1000")


def set_plain_text(shape, text):
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)


def find(slide, pred):
    for shp in slide.shapes:
        if pred(shp):
            return shp
    raise LookupError


class Deck:
    def __init__(self):
        self.prs = Presentation(str(TEMPLATE))
        s = list(self.prs.slides)
        self.title, self.toc, self.text_proto = s[0], s[1], s[2]
        self.cmp_table, self.env_slide, self.refs, self.qa = s[5], s[9], s[15], s[16]
        tbl = find(self.cmp_table, lambda x: x.has_table).table
        self.head_tcpr = tbl.cell(0, 0)._tc.find(qn("a:tcPr"))
        self.body_tcpr = tbl.cell(1, 2)._tc.find(qn("a:tcPr"))
        self.caption_proto = find(self.env_slide, lambda x: x.shape_type == 17)
        self.new_slides = []

    def slide(self, section, items):
        src = self.text_proto
        s = self.prs.slides.add_slide(src.slide_layout)
        for shp in list(s.shapes):
            shp._element.getparent().remove(shp._element)
        for shp in src.shapes:
            s.shapes._spTree.append(copy.deepcopy(shp._element))
        sec = find(s, lambda x: x.has_text_frame and x.text_frame.text.strip() == "서론")
        set_plain_text(sec, section)
        sec.width = Inches(4.0)
        body = find(s, lambda x: x.has_text_frame and "필요성" in x.text_frame.text)
        fill_body(body, items)
        self.new_slides.append(s)
        return s, body

    def body_at(self, s, items, top, height, width=None):
        el = copy.deepcopy(find(self.text_proto, lambda x: x.has_text_frame and "필요성" in x.text_frame.text)._element)
        s.shapes._spTree.append(el)
        body = s.shapes[-1]
        fill_body(body, items)
        body.top, body.height = Inches(top), Inches(height)
        if width is not None:
            body.width = Inches(width)
        return body

    def env_table(self, s, rows):
        el = copy.deepcopy(find(self.env_slide, lambda x: x.has_table)._element)
        s.shapes._spTree.append(el)
        tbl = s.shapes[-1].table
        for r, (key, val) in enumerate(rows):
            for c, text in enumerate((key, val)):
                p = tbl.cell(r, c).text_frame.paragraphs[0]
                p.runs[0].text = text
                for extra in p.runs[1:]:
                    extra._r.getparent().remove(extra._r)
        return s.shapes[-1]

    def text(self, s, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Inches(0.03))
        txb = tf._txBody
        for p in txb.findall(qn("a:p")):
            txb.remove(p)
        for line in lines:
            text, size = line[0], line[1]
            bold = line[2] if len(line) > 2 else False
            color = line[3] if len(line) > 3 else DARK
            p = etree.SubElement(txb, qn("a:p"))
            ppr = etree.SubElement(p, qn("a:pPr"))
            ppr.set("algn", {PP_ALIGN.LEFT: "l", PP_ALIGN.CENTER: "ctr"}[align])
            add_runs(p, text, BOLD_FONT if bold else REG_FONT, size, color)
        return tb

    def box(self, s, x, y, w, h, lines, kind="keep"):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.adjustments[0] = 0.12
        fill, line, color = {
            "keep": (LIGHT, LIGHT_LINE, DARK),
            "new": (NAVY, NAVY, WHITE),
            "note": (WHITE, LIGHT_LINE, DARK),
        }[kind]
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
        shp.shadow.inherit = False
        tf = shp.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for m in ("margin_left", "margin_right"):
            setattr(tf, m, Inches(0.04))
        txb = tf._txBody
        for p in txb.findall(qn("a:p")):
            txb.remove(p)
        for text, size, bold in lines:
            for part in text.split("\n"):
                p = etree.SubElement(txb, qn("a:p"))
                etree.SubElement(p, qn("a:pPr"), algn="ctr")
                add_runs(p, part, BOLD_FONT if bold else REG_FONT, size, color)
        return shp

    def arrow(self, s, x1, y1, x2, y2, dashed=False):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = RGBColor(0x55, 0x55, 0x55)
        c.line.width = Pt(1.5)
        ln = c.line._get_or_add_ln()
        if dashed:
            etree.SubElement(ln, qn("a:prstDash"), val="dash")
        etree.SubElement(ln, qn("a:tailEnd"), type="triangle")
        return c

    def picture(self, s, name, top, height, left=None):
        shape = s.shapes.add_picture(str(FIG / name), 0, Inches(top), height=Inches(height))
        shape.left = Inches(left) if left is not None else int((self.prs.slide_width - shape.width) / 2)
        return shape

    def caption(self, s, bold, rest, center_x, top, width=5.0):
        center_x = CENTER if center_x is None else center_x
        el = copy.deepcopy(self.caption_proto._element)
        s.shapes._spTree.append(el)
        cap = s.shapes[-1]
        runs = cap.text_frame.paragraphs[0].runs
        runs[0].text = bold
        runs[1].text = rest
        for r in runs[2:]:
            r._r.getparent().remove(r._r)
        cap.width = Inches(width)
        cap.left = int(Inches(center_x) - cap.width / 2)
        cap.top = Inches(top)
        cap.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    def table(self, s, rows, widths, left, top, row_h=0.42, size=14, bold_first_col=False, merge_first_col=()):
        shape = s.shapes.add_table(len(rows), len(widths), Inches(left), Inches(top),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
        tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
        for child in list(tbl_pr):
            tbl_pr.remove(child)
        for attr in list(tbl_pr.attrib):
            del tbl_pr.attrib[attr]
        tbl = shape.table
        for i, w in enumerate(widths):
            tbl.columns[i].width = Inches(w)
        for r in range(len(rows)):
            tbl.rows[r].height = Inches(row_h)
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cell = tbl.cell(r, c)
                tc = cell._tc
                old = tc.find(qn("a:tcPr"))
                if old is not None:
                    tc.remove(old)
                tc.append(copy.deepcopy(self.head_tcpr if r == 0 else self.body_tcpr))
                txb = tc.find(qn("a:txBody"))
                for p in txb.findall(qn("a:p")):
                    txb.remove(p)
                p = etree.SubElement(txb, qn("a:p"))
                head_or_key = r == 0 or (bold_first_col and c == 0)
                etree.SubElement(p, qn("a:pPr"), algn="ctr" if (r == 0 or c == 0) else "l")
                add_runs(p, val, BOLD_FONT if head_or_key else REG_FONT, size, None, head_or_key)
                cell.margin_left = cell.margin_right = Inches(0.08)
        for start, end in merge_first_col:
            tbl.cell(start, 0).merge(tbl.cell(end, 0))
        return shape


def build_title_and_toc(d):
    authors = find(d.title, lambda s: s.has_text_frame and "윤건호" in s.text_frame.text)
    for p in authors.text_frame.paragraphs:
        if "정동원" in p.text:
            p.runs[0].text = p.text.replace("정동원, 이석훈", "이석훈, 정동원")
            for r in p.runs[1:]:
                r._r.getparent().remove(r._r)
    toc_body = find(d.toc, lambda s: s.has_text_frame and "서론" in s.text_frame.text)
    for p in toc_body.text_frame.paragraphs:
        if "SDN" in p.text:
            p.runs[0].text = "시스템 설계"
            for r in p.runs[1:]:
                r._r.getparent().remove(r._r)


def intro(d):
    d.slide("서론", [
        (0, "복원 기반 시계열 이상 탐지"),
        (1, "시간에 따라 기록된 데이터에서 정상과 다른 변화를 식별[1]"),
        (1, "다변량 시계열에서는 변수 간 관계와 주파수 특성을 함께 분석[2]"),
        (1, "복원 기반 탐지는 입력을 재구성해, 관측값과의 차이로 이상을 판단[1]"),
        (1, "입력마다 특징 추출과 복원이 반복되므로, 추론 시간·메모리도 중요"),
        (None, ""),
        (0, "CATCH의 비용은 복원 후단에 집중"),
        (1, "CATCH는 주파수·채널 관계를 학습하고, 두 복원 헤드로 특징을 복원값으로 변환[2]"),
        (1, "실험에 사용한 CATCH 모델에서 두 복원 헤드가 전체 파라미터의 99.91% 차지"),
        (1, "같은 두 헤드가 순전파와 이상 점수 계산 시간의 76.33%도 차지"),
    ])
    d.slide("서론", [
        (0, "복원 후단 단순화의 가능성과 검증 필요성"),
        (1, "학습된 주파수·채널 특징을 쓰면 작은 선형 복원기로도 복원값을 근사할 가능성"),
        (1, "다만 복원값은 이상 점수에 직접 쓰여, 단순화하면 탐지 성능이 달라질 수 있음"),
        (1, "이상까지 작은 오차로 복원하면 정상과 구분하기 어려워짐[1]"),
        (1, "따라서 비용 절감과 탐지 성능 유지를 함께 검증해야 함"),
        (None, ""),
        (0, "연구 내용"),
        (1, "특징 추출부와 이상 점수 계산은 두고, 복원 후단만 공유 선형 복원기로 대체"),
        (1, "원본의 점수 동작을 따르도록, 원본 CATCH의 복원값을 목표로 릿지 회귀[3]로 적합"),
        (1, "CalIt2[4]에서 추론 시간·GPU 메모리·탐지 성능을 원본 CATCH와 비교"),
    ])


def related(d):
    d.slide("관련 연구", [
        (0, "복원 기반 시계열 이상 탐지"),
        (1, "USAD는 인코더를 공유하는 두 오토인코더를 적대적으로 학습해 이상을 탐지[1]"),
        (1, "CATCH는 주파수 패치별 채널 관계를 학습하고, 시간·주파수 복원 오차로 점수 계산[2]"),
        (1, "복원 오차 차이에 의존하므로, 이상까지 작게 복원하면 정상과 구분이 어려움[1]"),
        (0, "교사 모델의 출력과 표현을 활용한 경량화"),
        (1, "Hinton 등은 교사의 클래스 확률[5], LIT는 중간 표현으로 작은 학생 모델을 학습[6]"),
        (1, "SqueezeMe는 신경망 디코더를 PCA·최소제곱 기반 선형 모델로 근사[7]"),
        (0, "지식 증류 기반 시계열 이상 탐지"),
        (1, "AnomalyLLM은 LLM 교사 특징을 학생이 모방, 두 특징의 차이를 이상 점수로 사용[8]"),
    ])


def design(d):
    s, _ = d.slide("시스템 설계", [
        (0, "공유 선형 복원기 기반 복원 경로"),
        (1, "복원 후단: 특징 확장부터 역정규화 직전까지 (두 복원 헤드 포함, 그림의 Decoder)"),
        (1, "모든 채널이 같은 계수를 쓰는 공유 선형 복원기로 대체, 이 전체 모델을 Linear로 지칭"),
        (1, "기존 경량화와 달리 탐지 성능을 함께 검증, 증류 기반 탐지와 달리 기존 점수 계산 유지"),
    ])
    d.picture(s, "img-000.png", top=3.4, height=2.75)
    d.caption(s, "Fig 1", ". CATCH Reconstruction Architectures", None, 6.2)

    s, _ = d.slide("시스템 설계", [(0, "대체 복원값 계산")])
    _.height = Inches(0.5)
    d.picture(s, "eq1.png", top=1.9, height=0.5)
    d.body_at(s, [
        (1, "i번째 입력 창·채널의 92차원 특징 z_{i}를 가중합해 192시점 복원값을 바로 계산"),
        (1, "W(192×92), b(192)는 모든 채널이 공유, 위첨자 S는 대체 복원기, T는 원본 CATCH"),
    ], 2.5, 1.0)
    d.body_at(s, [(0, "릿지 회귀를 이용한 계수 적합")], 3.55, 0.5)
    d.picture(s, "eq2.png", top=4.05, height=0.75)
    d.body_at(s, [
        (1, "원본 복원값 ŷ^{T}_{i}에 가장 가깝도록 W, b를 구하되, α로 W가 지나치게 커지는 것을 억제"),
        (1, "ŷ^{T}_{i}: 같은 입력·채널·마스크에서 원본 CATCH가 낸 정규화 복원값, N: 학습 자료의 쌍 수"),
        (1, "학습 자료만 사용하며, 이상 레이블은 사용하지 않음"),
    ], 4.85, 1.3)

    s, _ = d.slide("시스템 설계", [(0, "공유 선형 복원기의 적합 및 추론 절차")])
    _.height = Inches(0.5)
    w, gap, x0 = 1.7, 0.33, 2.45
    xs = [x0 + i * (w + gap) for i in range(5)]
    y1, y2, h = 2.0, 3.3, 0.9
    d.box(s, 0.85, y1, 1.35, h, [("계수 적합", 15, True), ("학습 자료, 한 번", 12, False)], kind="note")
    d.box(s, 0.85, y2, 1.35, h, [("추론", 15, True), ("새 입력마다", 12, False)], kind="note")
    fit = [("학습 입력 창", "keep"), ("원본 CATCH 순전파\nz, ŷ^{T} 수집", "keep"), ("릿지 회귀\n→ W, b", "new")]
    inf = [("새 입력 창", "keep"), ("정규화·특징 추출\n(원본과 동일)", "keep"), ("공유 선형 복원기\nŷ = Wz + b", "new"),
           ("역정규화·\n이상 점수", "keep"), ("임계값으로\n이상 판정", "keep")]
    for row, y in ((fit, y1), (inf, y2)):
        for i, (t, kind) in enumerate(row):
            d.box(s, xs[i], y, w, h, [(t, 14, kind == "new")], kind=kind)
            if i:
                d.arrow(s, xs[i] - gap + 0.03, y + h / 2, xs[i] - 0.03, y + h / 2)
    cx = xs[2] + w / 2
    d.arrow(s, cx, y1 + h + 0.02, cx, y2 - 0.02, dashed=True)
    d.text(s, cx + 0.1, y1 + h + 0.08, 1.2, 0.35, [("W, b 전달", 12, False, GRAY)])
    d.body_at(s, [
        (1, "적합: 학습 자료에서 원본 CATCH의 복원값을 정답으로 삼아 W, b를 한 번 계산"),
        (1, "추론: 두 복원 헤드 대신 W, b로 복원값을 바로 계산 (남색: 바뀐 부분)"),
        (1, "이상 점수: 입력과 복원값의 시간 오차와 주파수 오차가 클수록 높음 (원본과 동일)"),
    ], 4.45, 1.6)


def experiments(d):
    s, _ = d.slide("실험 및 평가", [
        (0, "실험 설계"),
        (1, "CalIt2[4]: 건물 입실·퇴실 인원, 30분 단위 2채널 5,040시점"),
        (1, "시간순 4:1:5 분할, 시험 2,520시점 중 이상 74개 (2.94%)"),
        (1, "원본 CATCH는 공식 공개 구현·설정 사용, 같은 학습 모델로 Linear와 비교"),
    ])
    d.env_table(s, [
        ("Operating System", "Ubuntu 22.04.5 LTS"), ("Runtime", "Python 3.10.12"), ("Framework", "PyTorch 2.14.1"),
        ("CUDA", "13.0"), ("CPU", "Xeon(R) Silver 4210R"), ("GPU", "NVIDIA RTX A6000"), ("Memory", "128 GB"),
    ]).top = Inches(3.35)
    d.caption(s, "Table 1", ". Experimental Environment Configuration", None, 6.22)

    s, _ = d.slide("실험 및 평가", [
        (0, "평가 지표 및 분석 기준"),
        (1, "원본 CATCH와 같은 조건에서 추론 비용 절감, 탐지 성능 유지, 원본 근사 정도를 비교"),
        (1, "세 난수 조건(각 1회 측정) 중 네 탐지 지표가 모두 원본 이상인 유일 조건을 사후 선택"),
    ])
    rows = [
        ("지표", "의미"),
        ("전체 예측 호출 시간", "시험 구간 전체를 예측하는 한 번의 호출 시간 (전처리·점수 계산·임계값·경보 포함, 모델 적재·학습 제외)"),
        ("최대 GPU 할당 메모리", "예측 호출 중 GPU에 할당된 메모리의 최댓값 (모델 가중치 포함)"),
        ("AUROC", "무작위로 고른 이상 시점의 점수가 정상 시점의 점수보다 높을 확률"),
        ("AP", "점수가 높은 순으로 경보할 때의 정밀도를 재현율 증가분으로 가중해 합한 값"),
        ("F1", "97백분위수 임계값으로 판정한 시점 단위 정밀도·재현율의 조화평균 (point adjustment 미적용)"),
        ("Aff-F1[10]", "경보와 실제 이상 구간 사이의 시간 거리로 계산한 정밀도·재현율의 조화평균"),
        ("정규화 MSE", "RevIN 정규화 공간에서 원본과 대체 복원값 차이의 제곱 평균"),
        ("Spearman", "원본과 Linear의 시점별 이상 점수 순위 사이의 상관계수"),
    ]
    d.table(s, rows, [2.7, 8.7], 0.95, 3.05, row_h=0.36, size=13, bold_first_col=True)

    s, _ = d.slide("실험 및 평가", [
        (0, "실험 결과 분석: 예측 호출 비용"),
        (1, "전체 예측 호출 시간 1.275초 → 0.501초 (60.7% 감소)"),
        (1, "최대 GPU 할당 메모리 3,333.2 MiB → 132.9 MiB (96.0% 감소)"),
        (1, "특징 추출과 점수 계산을 포함한 전체 호출 기준으로도 비용이 크게 감소"),
    ])
    d.picture(s, "img-001.png", top=3.25, height=3.2)
    d.caption(s, "Fig 2", ". Prediction-call Cost Comparison", None, 6.47)

    s, body = d.slide("실험 및 평가", [
        (0, "실험 결과 분석: 탐지 성능과 모델 규모"),
        (1, "전체 파라미터 837.4M → 54.2K"),
        (1, "AUROC·AP·F1·Aff-F1 모두 원본과 유사"),
        (1, "원본과의 복원값 차이(정규화 MSE) 1.51×10^{−3}, 이상 점수 순위 일치도(Spearman) 0.9962"),
    ])
    body.width = Inches(6.6)
    pic = d.picture(s, "img-002.png", top=1.3, height=5.1, left=7.75)
    d.caption(s, "Fig 3", ". Detection Performance and Model Size", Emu(pic.left + pic.width / 2).inches, 6.42, 4.8)


def conclusion(d):
    d.slide("결론 및 향후 과제", [
        (0, "결론"),
        (1, "비용이 집중된 CATCH의 복원 후단을 공유 선형 복원기로 대체"),
        (1, "파라미터 837.4M → 54.2K, 예측 호출 시간 60.7%·최대 GPU 메모리 96.0% 감소"),
        (1, "이상 점수 순위가 원본과 거의 같아(Spearman 0.9962) 탐지 지표도 원본과 유사"),
        (1, "특징 추출과 점수 계산을 새로 설계하지 않고도, 복원 후단 단순화로 추론 비용을 크게 줄일 수 있음을 확인"),
        (None, ""),
        (0, "향후 과제"),
        (1, "현재 결과는 CalIt2의 단일 학습 모델·사후 선택 조건에서의 탐색적 비교"),
        (1, "독립된 시험 자료·다른 데이터셋·재학습 모델에서 검증"),
        (1, "작은 복원기와 특징 추출부를 처음부터 함께 학습하는 방식과 총비용 비교"),
    ])


REFERENCES = [
    '[1] J. Audibert, P. Michiardi, F. Guyard, S. Marti, and M. A. Zuluaga, "USAD: UnSupervised anomaly detection on multivariate time series", Proc. 26th ACM SIGKDD Conf. Knowl. Discovery Data Mining (KDD), pp. 3395-3404, August 2020.',
    '[2] X. Wu, X. Qiu, Z. Li, Y. Wang, J. Hu, C. Guo, H. Xiong, and B. Yang, "CATCH: Channel-aware multivariate time series anomaly detection via frequency patching", Proc. Int. Conf. Learn. Represent. (ICLR), 2025.',
    '[3] A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems", Technometrics, vol. 12, no. 1, pp. 55-67, February 1970.',
    '[4] J. Hutchins, "CalIt2 Building People Counts", UCI Machine Learning Repository, 2006.',
    '[5] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network", arXiv preprint arXiv:1503.02531, 2015.',
    '[6] A. Koratana, D. Kang, P. Bailis, and M. Zaharia, "LIT: Learned intermediate representation training for model compression", Proc. 36th Int. Conf. Mach. Learn. (ICML), PMLR, vol. 97, pp. 3509-3518, June 2019.',
    '[7] F. Iandola, S. Pidhorskyi, I. Santesteban, D. Gupta, A. Pahuja, N. Bartolovic, F. Yu, E. Garbin, T. Simon, and S. Saito, "SqueezeMe: Mobile-ready distillation of Gaussian full-body avatars", Proc. ACM SIGGRAPH Conf. Papers, August 2025.',
    '[8] C. Liu, S. He, Q. Zhou, S. Li, and W. Meng, "Large language model guided knowledge distillation for time series anomaly detection", Proc. 33rd Int. Joint Conf. Artif. Intell. (IJCAI), pp. 2162-2170, August 2024.',
    '[9] T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi, and J. Choo, "Reversible instance normalization for accurate time-series forecasting against distribution shift", Proc. Int. Conf. Learn. Represent. (ICLR), 2022.',
    '[10] A. Huet, J. M. Navarro, and D. Rossi, "Local evaluation of time series anomaly detection algorithms", Proc. 28th ACM SIGKDD Conf. Knowl. Discovery Data Mining (KDD), pp. 635-645, August 2022.',
]


def references(d):
    find(d.refs, lambda s: s.has_text_frame and s.text_frame.text.strip() == "참고 문헌").width = Inches(4.0)
    ref_body = find(d.refs, lambda s: s.has_text_frame and s.text_frame.text.startswith("[1]"))
    tb = ref_body.text_frame._txBody
    paras = tb.findall(qn("a:p"))
    proto_p = copy.deepcopy(paras[0])
    for p in paras:
        tb.remove(p)
    for ref in REFERENCES:
        p = copy.deepcopy(proto_p)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn("a:rPr")).set("sz", "1100")
        runs[0].find(qn("a:t")).text = ref
        tb.append(p)


def reorder(d):
    prs = d.prs
    sld_id_lst = prs.slides._sldIdLst
    ids = {id(sl): el for sl, el in zip(prs.slides, list(sld_id_lst))}
    keep = [d.title, d.toc, *d.new_slides, d.refs, d.qa]
    keep_ids = {id(k) for k in keep}
    for sl, el in zip(list(prs.slides), list(sld_id_lst)):
        if id(sl) not in keep_ids:
            prs.part.drop_rel(el.get(qn("r:id")))
            sld_id_lst.remove(el)
    for k in keep:
        el = ids[id(k)]
        sld_id_lst.remove(el)
        sld_id_lst.append(el)


def main():
    d = Deck()
    build_title_and_toc(d)
    intro(d)
    related(d)
    design(d)
    experiments(d)
    conclusion(d)
    references(d)
    reorder(d)
    d.prs.save(str(OUT))
    print("saved", OUT, "slides:", len(d.prs.slides))


if __name__ == "__main__":
    main()
