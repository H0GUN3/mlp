
import sys
from pptx import Presentation
from lxml import etree
p=Presentation(sys.argv[1]+'/template.pptx')
s=p.slides[5]
for sh in s.shapes:
  if sh.has_table:
    x=etree.tostring(sh._element,encoding='unicode')
    import re
    tcs=re.findall(r'<a:tc>.*?</a:tc>',x,re.S)
    print(tcs[0][:2500]); print('----'); print(tcs[6][:2000])
s=p.slides[6]
for sh in s.shapes:
  if sh.name in ('사각형: 둥근 모서리 58','사각형: 둥근 모서리 101','사각형: 둥근 모서리 53','직선 화살표 연결선 120'):
    x=etree.tostring(sh._element,encoding='unicode'); i=x.find('<p:spPr'); print(sh.name, x[i:i+1500]); print('====')
