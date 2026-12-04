import bpy,numpy as np,sys
a=sys.argv[sys.argv.index("--")+1:]
b=bpy.data.objects["Beeruz_Body"]
dg=bpy.context.evaluated_depsgraph_get();ev=b.evaluated_get(dg);me=ev.to_mesh()
n=len(me.vertices);P=np.empty(n*3,np.float32);me.vertices.foreach_get("co",P);me.calc_loop_triangles()
T=np.empty(len(me.loop_triangles)*3,np.int32);me.loop_triangles.foreach_get("vertices",T)
np.savez_compressed(a[0],V=P.reshape(-1,3),T=T.reshape(-1,3));print("DUMPED",n)
