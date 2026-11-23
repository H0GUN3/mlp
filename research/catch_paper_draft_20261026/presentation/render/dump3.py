import sys
from pptx import Presentation
p = Presentation(sys.argv[1])
for i, s in enumerate(p.slides, 1):
    for sh in s.shapes:
        if sh.shape_type == 13 and i == 7:
            print(i, 'PIC', sh.name, round(sh.left/914400,2), round(sh.top/914400,2), round(sh.width/914400,2), round(sh.height/914400,2))
        if sh.has_text_frame:
            t = sh.text_frame.text
            if i in (7, 8) or any(k in t for k in ('ŷ', ' z', 'zi', 'Wz')):
                print(i, repr(t[:300]))
