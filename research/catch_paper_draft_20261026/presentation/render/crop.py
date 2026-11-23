from PIL import Image
im = Image.open('/home/gnho1236/r2/research/catch_paper_draft_20261026/presentation/render/p3-3.png')
w, h = im.size
im.crop((w//2, int(h*0.07), w, int(h*0.42))).save('/home/gnho1236/r2/research/catch_paper_draft_20261026/presentation/render/p3_eq.png')
print(im.size)