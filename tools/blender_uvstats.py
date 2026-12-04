import bpy,bmesh,json,numpy as np,sys
b=bpy.data.objects["Beeruz_Body"];me=b.data
uv=me.uv_layers.active.data
U=np.array([[*uv[l].uv] for l in range(len(me.loops))])
bm=bmesh.new();bm.from_mesh(me);bm.faces.ensure_lookup_table();uvl=bm.loops.layers.uv.active
zero=0;tiny=0;out=0
for f in bm.faces:
    pts=np.array([[*l[uvl].uv] for l in f.loops])
    a=0.5*abs(sum(pts[i,0]*pts[(i+1)%len(pts),1]-pts[(i+1)%len(pts),0]*pts[i,1] for i in range(len(pts))))
    if a<1e-12: zero+=1
    elif a<1e-9: tiny+=1
res={"uv_layers":[x.name for x in me.uv_layers],"loops":int(len(U)),"uv_min":U.min(0).round(4).tolist(),"uv_max":U.max(0).round(4).tolist(),"zero_area_uv_faces":zero,"tiny_uv_faces":tiny,
 "smooth_faces":int(sum(p.use_smooth for p in me.polygons)),"faces":len(me.polygons),"materials":[m.name for m in me.materials],
 "images":{i.name:{"size":list(i.size),"colorspace":i.colorspace_settings.name,"path":i.filepath} for i in bpy.data.images if i.users},
 "objects":[o.name for o in bpy.data.objects],"has_custom_normals":bool(me.has_custom_normals)}
json.dump(res,open(sys.argv[sys.argv.index("--")+1],"w"),indent=1);print("UVSTATS_DONE")
