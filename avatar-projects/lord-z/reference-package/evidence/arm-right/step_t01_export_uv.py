"""READ the candidate body's UV layout for the offline texture step: Basis positions, loop triangles (vertex and loop indices) and per-loop UVs.  Writes candidate/deps/<version>/candidate_uv.npz (new; never replaces a file).  Nothing is changed.  ARGS: version=<label>"""
import numpy as np
ob = bpy.data.objects["ARM_A_Body"]; me = ob.data
co = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", co)
me.calc_loop_triangles()
tv = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tv)
tl = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tl)
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
_p = D / "candidate" / "deps" / str(ARGS["version"]) / "candidate_uv.npz"
assert not _p.exists(), "written once per version"
_p.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(_p, co=co.reshape(-1, 3), tri_vertices=tv.reshape(-1, 3), tri_loops=tl.reshape(-1, 3), uv=uv.reshape(-1, 2), uv_layer=np.array(me.uv_layers.active.name))
