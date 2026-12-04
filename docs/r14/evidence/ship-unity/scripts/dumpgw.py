import bpy, sys, numpy as np, json
out=sys.argv[sys.argv.index("--")+1]
g=bpy.data.objects["Lord_Z_Garments"]; me=g.data; arm=bpy.data.objects["Armature"]
names=[vg.name for vg in g.vertex_groups]
n=len(me.vertices); W=np.zeros((n,len(names)),np.float32)
for v in me.vertices:
    for e in v.groups: W[v.index,e.group]=e.weight
V=np.empty(n*3,np.float32); me.vertices.foreach_get("co",V)
bones={b.name:(tuple(b.head_local),tuple(b.tail_local),b.parent.name if b.parent else None) for b in arm.data.bones}
F=np.array([p.vertices for p in me.polygons],np.int32)
np.savez(out,V=V.reshape(-1,3),W=W,names=np.array(names),F=F)
json.dump(bones,open(out.replace(".npz","_bones.json"),"w"))
print("OK",n,len(names))
