
import sys,glob
from PIL import Image
fs=sorted(glob.glob(sys.argv[1]+'/render/d-*.png'))
ims=[Image.open(f) for f in fs]; w,h=ims[0].size; cols=3; rows=(len(ims)+cols-1)//cols
sh=Image.new('RGB',(cols*w,rows*h),'white')
for i,im in enumerate(ims): sh.paste(im,((i%cols)*w,(i//cols)*h))
sh.save(sys.argv[1]+'/render/deck_sheet.png'); print(len(ims), sh.size)
