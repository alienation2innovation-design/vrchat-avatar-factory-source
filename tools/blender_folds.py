import bpy,bmesh,math,numpy as np,collections
b=bpy.data.objects["Beeruz_Body"];bm=bmesh.new();bm.from_mesh(b.data);bm.normal_update()
rows=[]
for e in bm.edges:
    if len(e.link_faces)!=2: continue
    a=math.degrees(e.link_faces[0].normal.angle(e.link_faces[1].normal))
    if a>60:
        m=(np.array(e.verts[0].co)+np.array(e.verts[1].co))/2;rows.append((a,m))
print("FOLDS total>60",len(rows))
zones={"shoulderL":(0.15,0.45,1.05,1.4),"shoulderR":(-0.45,-0.15,1.05,1.4),"neck":(-0.15,0.15,1.4,1.56),"ankle":(-0.3,0.3,0.0,0.2),"hips":(-0.3,0.3,0.6,1.1),"tail":(-0.12,0.12,0.8,1.0),"ears":(-0.4,0.4,1.56,2.0)}
for n,(x0,x1,z0,z1) in zones.items():
    sel=[a for a,m in rows if x0<=m[0]<=x1 and z0<=m[2]<=z1]
    print("FOLD",n,len(sel),round(max(sel),1) if sel else 0)
print("POS shoulderL >120")
for a,m in rows:
    if 0.15<=m[0]<=0.45 and 1.05<=m[2]<=1.4 and a>120: print("FOLDPOS",round(a),[round(float(x),3) for x in m])
print("POS neck >120")
for a,m in rows:
    if -0.15<=m[0]<=0.15 and 1.4<=m[2]<=1.56 and a>120: print("FOLDPOS",round(a),[round(float(x),3) for x in m])
