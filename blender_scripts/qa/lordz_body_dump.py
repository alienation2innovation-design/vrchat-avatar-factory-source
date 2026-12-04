"""Read-only: dump the approved body (Beeruz_Body) world-space vertices and triangles to an npz for host-side fitting.

    blender -b <base.blend> --python blender_scripts/qa/lordz_body_dump.py -- <out.npz>"""
import bpy,numpy as np,sys
out=sys.argv[sys.argv.index("--")+1]
b=bpy.data.objects["Beeruz_Body"]; me=b.data; me.calc_loop_triangles()
V=np.array([tuple(b.matrix_world@v.co) for v in me.vertices]); T=np.array([t.vertices[:] for t in me.loop_triangles])
np.savez(out,V=V,T=T); print("BODY",len(V),len(T))
