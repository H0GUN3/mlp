from pathlib import Path
RENDER = Path(__file__).resolve().parent
from PIL import Image
im = Image.open(str(RENDER / 'p3-3.png'))
w, h = im.size
im.crop((w//2, int(h*0.40), w, int(h*0.66))).save(str(RENDER / 'p3_eq2.png'))