from pathlib import Path
PRESENTATION = Path(__file__).resolve().parent.parent
from pptx import Presentation
p=Presentation(str(PRESENTATION / 'template.pptx'))
print(p.slide_width/914400, p.slide_height/914400)
s=list(p.slides)
for i in (2,9):
    for sh in s[i].shapes:
        print(i, sh.shape_type, sh.name, round(sh.left/914400,2), round(sh.top/914400,2), round(sh.width/914400,2), round(sh.height/914400,2), (sh.text_frame.text[:30] if sh.has_text_frame else ''))
t=[x for x in s[9].shapes if x.has_table][0].table
print([round(c.width/914400,2) for c in t.columns], [round(r.height/914400,2) for r in t.rows])
print(t.cell(0,0).text, '|', t.cell(0,1).text)
