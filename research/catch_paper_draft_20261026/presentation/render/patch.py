import sys, copy
from pptx import Presentation
from pptx.oxml.ns import qn
from PIL import Image
src, out, fig = sys.argv[1], sys.argv[2], sys.argv[3]
p = Presentation(src)
s7, s8 = p.slides[6], p.slides[7]

def set_para(para, segs):
    runs = para.runs
    base = runs[0]._r
    rpr = base.find(qn('a:rPr'))
    for r in runs: r._r.getparent().remove(r._r)
    end = para._p.find(qn('a:endParaRPr'))
    for text, sub in segs:
        r = copy.deepcopy(base)
        rp = r.find(qn('a:rPr'))
        if rp is None:
            rp = copy.deepcopy(rpr); r.insert(0, rp)
        if sub: rp.set('baseline', '-25000')
        elif 'baseline' in rp.attrib: del rp.attrib['baseline']
        r.find(qn('a:t')).text = text
        if end is not None: end.addprevious(r)
        else: para._p.append(r)

def find_tf(slide, start):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(start): return sh.text_frame
    raise LookupError(start)

tf = find_tf(s7, 'i번째')
set_para(tf.paragraphs[0], [('예제 j: 한 입력 창·채널의 특징·목표 쌍, h', 0), ('j', 1), (': 원본 특징 추출부가 만든 92차원 특징', 0)])
set_para(tf.paragraphs[1], [('W(192×92): 92차원 특징 → 192시점 복원값, b(192): 편향, 모든 채널 공유', 0)])
tf = find_tf(s7, '원본 복원값')
set_para(tf.paragraphs[0], [('y', 0), ('T,j', 1), (': 같은 입력·채널·마스크에서 원본 CATCH(T)가 낸 정규화 복원값', 0)])
set_para(tf.paragraphs[1], [('원본 복원값에 가장 가깝도록 W, b를 구하되, α로 W의 크기를 억제 (b 제외)', 0)])

pics = sorted([sh for sh in s7.shapes if sh.shape_type == 13], key=lambda x: x.top)
for sh, name in zip(pics, ['eq1_paper.png', 'eq2_paper.png']):
    path = f'{fig}/{name}'
    img_part, rId = sh.part.get_or_add_image_part(path)
    sh._element.blipFill.find(qn('a:blip')).set(qn('r:embed'), rId)
    w, h = Image.open(path).size
    cx = sh.left + sh.width // 2
    sh.width = int(sh.height * w / h)
    sh.left = int(cx - sh.width // 2)

for sh in s8.shapes:
    if sh.has_text_frame:
        t = sh.text_frame.text
        if t.startswith('원본 CATCH 순전파'):
            set_para(sh.text_frame.paragraphs[1], [('h, y', 0), ('T', 1), (' 수집', 0)])
        if t.startswith('공유 선형 복원기') and 'Wz' in t:
            set_para(sh.text_frame.paragraphs[1], [('y = Wh + b', 0)])
p.save(out)
print('saved')
