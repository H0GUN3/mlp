from pptx import Presentation
import os, time
p = Presentation('/home/gnho1236/r2/research/catch_paper_draft_20261026/presentation/CATCH_PRESENTATION.pptx')
print('mtime', time.ctime(os.path.getmtime('/home/gnho1236/r2/research/catch_paper_draft_20261026/presentation/CATCH_PRESENTATION.pptx')))
for i, s in enumerate(p.slides, 1):
    print(f'=== {i}')
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            t = sh.text_frame.text.strip().replace('\n', ' / ')
            if len(t) > 3 and not t.isdigit():
                print('-', t[:400])
        if sh.has_table:
            print('- [table]', ' | '.join(c.text for r in sh.table.rows for c in r.cells)[:300])
        if sh.shape_type == 13:
            print('- [picture]')
