"""READ the body and the garments of the opened z4m copy into arrays for the offline design: Basis positions, triangles, all skin weights, vertex-group names, per-polygon
material index.  Writes candidate/parent_arrays.npz.  Nothing in the scene is changed."""
import hashlib
import numpy as np
OUT = D / "candidate"
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bone_names = [b.name for b in arm.data.bones]
bi = {n: i for i, n in enumerate(bone_names)}
pack = {"bone_names": np.array(bone_names), "bone_heads": np.array([b.head_local[:] for b in arm.data.bones]), "bone_tails": np.array([b.tail_local[:] for b in arm.data.bones]),
        "bone_parents": np.array([bi[b.parent.name] if b.parent else -1 for b in arm.data.bones])}
rep = {}
for key, name in (("body", "Lord_Z_Base_Body"), ("garments", "Lord_Z_Garments")):
    o = bpy.data.objects[name]; me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", co)
    co = co.reshape(-1, 3)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3)
    tri_poly = np.empty(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get("polygon_index", tri_poly)
    pmat = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", pmat)
    W = np.zeros((n, len(bone_names)), np.float32)
    vg = {g.index: g.name for g in o.vertex_groups}
    other = 0
    for v in me.vertices:
        for ge in v.groups:
            nme = vg.get(ge.group)
            if nme in bi:
                W[v.index, bi[nme]] = ge.weight
            elif ge.weight > 0:
                other += 1
    pack.update({key + "_co": co, key + "_tri": tri, key + "_W": W, key + "_tri_material": pmat[tri_poly]})
    rep[key] = {"object": name, "vertices": n, "triangles": int(len(tri)), "basis_sha256_float32": hashlib.sha256(np.ascontiguousarray(co).tobytes()).hexdigest(), "weights_in_non_bone_groups": other,
                "row_sum_min_max": [float(W.sum(1).min()), float(W.sum(1).max())], "materials": [m.name if m else None for m in me.materials],
                "shape_keys": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else []}
np.savez_compressed(OUT / "parent_arrays.npz", **pack)
(OUT / "parent_arrays.json").write_text(json.dumps(rep, indent=1))
