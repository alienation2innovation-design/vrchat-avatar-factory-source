"""READ a saved candidate file's body UV layout WITHOUT changing anything: the body object of the named saved version is read from its file, its Basis positions, loop
triangles and per-loop UVs are written to candidate/<out>, and the read copy is removed again.  Used to regenerate, and verify by hash, a texture pair that was
overwritten on disk.  ARGS: name=<file stem>  out=<file name under candidate/, new>"""
import numpy as np
OUT = D / "candidate"
p = OUT / (str(ARGS["name"]) + "_NOT_APPLIED.blend")
dst_file = OUT / str(ARGS["out"])
assert p.is_file() and not dst_file.exists(), "source must exist, output must be new"
with bpy.data.libraries.load(str(p), link=False) as (src, dst):
    dst.objects = ["ARM_A_Body"]
ob = dst.objects[0]; me = ob.data
co = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", co)
me.calc_loop_triangles()
tv = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tv)
tl = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tl)
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
dst_file.parent.mkdir(exist_ok=True)
np.savez_compressed(dst_file, co=co.reshape(-1, 3), tri_vertices=tv.reshape(-1, 3), tri_loops=tl.reshape(-1, 3), uv=uv.reshape(-1, 2), uv_layer=np.array(me.uv_layers.active.name))
bpy.data.objects.remove(ob, do_unlink=True)
if me.users == 0:
    bpy.data.meshes.remove(me)
