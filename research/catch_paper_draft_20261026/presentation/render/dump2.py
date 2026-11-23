import sys
from pptx import Presentation
p = Presentation(sys.argv[1])
for i, s in enumerate(p.slides, 1):
    print(f'=== {i}')
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            t = sh.text_frame.text.strip().replace('\n', ' / ')
            if not t.isdigit(): print('-', t[:600])
        if sh.has_table:
            print('- [table]', ' | '.join(c.text for r in sh.table.rows for c in r.cells)[:700])
        if sh.shape_type == 13: print('- [picture]')
        if sh.shape_type == 6:
            for g in sh.shapes:
                if g.has_text_frame and g.text_frame.text.strip(): print('  g:', g.text_frame.text.strip().replace('\n',' / ')[:120])
