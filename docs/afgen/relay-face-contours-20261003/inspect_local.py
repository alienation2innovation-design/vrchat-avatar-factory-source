from pathlib import Path
import sys, io, json, hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('C:/Projects/vrchat-avatar-factory')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from factory.dcc.gltfcheck import load_document,read_accessor
SOURCE=ROOT/'builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb'
SHA='6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140'
MEASURE=ROOT/'docs/afgen/relay-face-measurements-20261003/measurement.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sample(image,uv):
    xy=np.clip(uv,0,1)*[image.shape[1]-1,image.shape[0]-1]
    ij=np.floor(xy).astype(int); frac=xy-ij; ij1=np.minimum(ij+1,[image.shape[1]-1,image.shape[0]-1])
    x,y=ij.T; xx,yy=ij1.T; fx,fy=frac.T
    return (image[y,x]*(1-fx)[:,None]*(1-fy)[:,None]+image[y,xx]*fx[:,None]*(1-fy)[:,None]
            +image[yy,x]*(1-fx)[:,None]*fy[:,None]+image[yy,xx]*fx[:,None]*fy[:,None])/255.
def load():
    assert sha(SOURCE)==SHA
    d,b=load_document(SOURCE); primitive=d['meshes'][0]['primitives'][0]
    p=read_accessor(d,b,primitive['attributes']['POSITION'],'POSITION')
    uv=read_accessor(d,b,primitive['attributes']['TEXCOORD_0'],'TEXCOORD_0')
    n=read_accessor(d,b,primitive['attributes']['NORMAL'],'NORMAL')
    f=read_accessor(d,b,primitive['indices'],'indices').astype(np.int64).reshape(-1,3)
    view=d['bufferViews'][d['images'][0]['bufferView']]
    raw=b[view['buffer']][view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']]
    image=np.array(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=float)
    m=json.loads(MEASURE.read_text()); points={r['label']:np.array(r['picked_raw_gltf_xyz']) for r in m['surface_attribution']}
    return p,uv,n,f,image,m,points
if __name__=='__main__':
    p,uv,n,f,image,m,points=load(); rgb=sample(image,uv)
    mask=(abs(p[:,0])<.075)&(p[:,1]>.695)&(p[:,1]<.81)&(p[:,2]>.019)
    canvas=Image.new('RGB',(1400,1150),'#ccd0d5');draw=ImageDraw.Draw(canvas)
    def pixel(q):return (int((q[0]+.075)*9000)+20,int((.813-q[1])*9000)+40)
    for i in np.flatnonzero(mask)[np.argsort(p[mask,2])]:
        x,y=pixel(p[i]);draw.ellipse((x-2,y-2,x+2,y+2),fill=tuple((rgb[i]*255).astype(int)))
    for k,q in points.items():
        x,y=pixel(q);draw.ellipse((x-3,y-3,x+3,y+3),fill='red')
        draw.text((x+4,y),k.replace('_surface','').replace('_midpoint',''),fill='red')
    draw.text((15,10),'Original vertex samples / embedded base-color map / glTF XY front projection (not a live render)',fill='black')
    canvas.save(OUT/'source-face-data.png')
    print(json.dumps({'vertex_colors_at_support':[{'label':r['label'],'rgb':sample(image,np.array([r['viewer_uv']]))[0].tolist()} for r in m['surface_attribution']], 'roi_vertices':int(mask.sum()),'base_image_dimensions':image.shape[:2]},indent=2))
