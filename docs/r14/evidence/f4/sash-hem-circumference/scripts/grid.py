import sys
from PIL import Image, ImageDraw
im=Image.open('assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg').convert('RGB')
x0,y0,x1,y1,sc,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
c=im.crop((x0,y0,x1,y1)).resize(((x1-x0)*sc,(y1-y0)*sc),Image.LANCZOS)
d=ImageDraw.Draw(c)
for x in range((x0//20+1)*20,x1,20):
    d.line([( (x-x0)*sc,0),((x-x0)*sc,c.size[1])],fill=(255,255,0) if x%100==0 else (120,120,0),width=1)
    if x%40==0: d.text(((x-x0)*sc+2,2),str(x),fill=(255,255,255))
for y in range((y0//20+1)*20,y1,20):
    d.line([(0,(y-y0)*sc),(c.size[0],(y-y0)*sc)],fill=(0,255,255) if y%100==0 else (0,120,120),width=1)
    d.text((2,(y-y0)*sc+2),str(y),fill=(255,255,255))
c.save(out)
