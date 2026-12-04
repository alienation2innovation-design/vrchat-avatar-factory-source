"""SINGLE BLENDER WRITER (scratch output): candidate 5 step 1 - the HIGH-POLY SHAPE REFERENCE, a wrap target and bake source that is never shipped.

    blender -b <c4_nkK1.blend (read only)> --python base_v1_c5_reference.py -- <spec.json>

The reference is ONE watertight surface: the candidate-4 body (torso, back, glutes, legs, arms fitted to the Meshy source, Lord Z's approved hands, feet and tail) from the under-jaw cut down, WITHOUT the claw faces,
voxel-remeshed at `voxel_m`.  (Candidate 4's hands, feet and tail are Lord Z's approved b328e382 geometry: verified by exact vertex match in the report.)  Everything above `cut_z` (head and neck) is removed and the opening
capped; claw-base openings are filled.  Output: <out>.npz (V float32, F int32 flat, F_len int32), <out>.json (counts, bounds, sha256s).  Refuses an existing output.
"""
import hashlib
import json
import os
import sys

import bmesh
import bpy
import numpy as np

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = SPEC["out"]
if os.path.exists(OUT + ".npz"):
    raise SystemExit("REFUSED: output exists")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)


sys.excepthook = _die


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


src_sha = sha(bpy.data.filepath)
if src_sha != SPEC["source_sha256"]:
    raise SystemExit(f"REFUSED: opened {src_sha}, expected {SPEC['source_sha256']}")
body = bpy.data.objects["Beeruz_Body"]
me = body.data
claw_slots = [i for i, m in enumerate(me.materials) if m and m.name in SPEC["claw_materials"]]
bm = bmesh.new()
bm.from_mesh(me)
n_faces0 = len(bm.faces)
claw = [f for f in bm.faces if f.material_index in claw_slots]
bmesh.ops.delete(bm, geom=claw, context="FACES_ONLY")
cut = float(SPEC["cut_z"])
head = [f for f in bm.faces if f.calc_center_median().z > cut]
n_head = len(head)
bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=(0, 0, cut), plane_no=(0, 0, 1), clear_outer=True, clear_inner=False)
bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
# a clean planar cut: cap every open loop (claw bases are small, the neck is the large one)
bd = [e for e in bm.edges if len(e.link_faces) == 1]
bmesh.ops.split_edges(bm, edges=bd)                           # claw-base openings that touch share vertices (bow-ties): split them so every opening is its own simple loop
bd = [e for e in bm.edges if len(e.link_faces) == 1]
res = bmesh.ops.holes_fill(bm, edges=bd, sides=int(SPEC.get("max_hole_sides", 4000)))
bmesh.ops.triangulate(bm, faces=res["faces"])
bd2 = [e for e in bm.edges if len(e.link_faces) == 1]
if bd2:                                                       # claw bases whose openings touch each other: let the triangle filler close what is left
    try:
        r2 = bmesh.ops.triangle_fill(bm, edges=bd2, use_beauty=True)
        print("triangle_fill added", len(r2.get("geom", [])))
    except Exception as ex:
        print("triangle_fill failed", ex)
bd2 = [e for e in bm.edges if len(e.link_faces) == 1]
for _grow in range(4):                                         # pinched leftovers: grow the opening by the faces around it, split bow-ties and fill again
    bd2 = [e for e in bm.edges if len(e.link_faces) == 1]
    if not bd2:
        break
    ring = {f for e in bd2 for v in e.verts for f in v.link_faces}
    bmesh.ops.delete(bm, geom=list(ring), context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
    bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if len(e.link_faces) == 1])
    r4 = bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if len(e.link_faces) == 1], sides=4000)
    bmesh.ops.triangulate(bm, faces=r4["faces"])
    rest = [e for e in bm.edges if len(e.link_faces) == 1]
    if rest:
        try:
            bmesh.ops.triangle_fill(bm, edges=rest, use_beauty=True)
        except Exception as ex:
            print("grow triangle_fill failed", ex)
    print("GROW", _grow, "boundary left", sum(1 for e in bm.edges if len(e.link_faces) == 1))
nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
if nm_edges:                                                   # a non-manifold edge: drop the extra faces (keep the two largest) and refill
    for e in nm_edges:
        fs = sorted(e.link_faces, key=lambda f: -f.calc_area())
        bmesh.ops.delete(bm, geom=[f for f in fs[2:] if f.is_valid], context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
    bd3 = [e for e in bm.edges if len(e.link_faces) == 1]
    if bd3:
        r3 = bmesh.ops.holes_fill(bm, edges=bd3, sides=4000)
        bmesh.ops.triangulate(bm, faces=r3["faces"])
nb = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
rep = {"source": bpy.data.filepath, "source_sha256": src_sha, "faces_before": n_faces0, "claw_faces_removed": len(claw), "head_faces_removed": n_head, "cut_z": cut, "faces_after_cap": len(bm.faces),
       "boundary_edges_after_fill": nb, "non_manifold_edges": nm}
if nb or nm:
    bad = [e for e in bm.edges if len(e.link_faces) != 2][:6]
    rep["problem_edges_sample"] = [[list(v.co) for v in e.verts] + [len(e.link_faces)] for e in bad]
    print("PROBLEM", json.dumps(rep["problem_edges_sample"]))
    raise SystemExit(f"REFUSED: the capped body is not closed manifold ({nb} boundary, {nm} non-manifold)")
me2 = bpy.data.meshes.new("c5_ref")
bm.to_mesh(me2)
bm.free()
ob = bpy.data.objects.new("c5_ref", me2)
bpy.context.scene.collection.objects.link(ob)
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
me2.remesh_voxel_size = float(SPEC["voxel_m"])
me2.use_remesh_fix_poles = False
me2.use_remesh_preserve_volume = True
bpy.ops.object.voxel_remesh()
n = len(me2.vertices)
V = np.empty(n * 3, np.float32)
me2.vertices.foreach_get("co", V)
V = V.reshape(-1, 3)
F = np.array([v for p in me2.polygons for v in p.vertices], np.int32)
FL = np.array([p.loop_total for p in me2.polygons], np.int32)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT + ".npz", V=V, F=F, F_len=FL)
bmr = bmesh.new()
bmr.from_mesh(me2)
rep.update({"voxel_m": SPEC["voxel_m"], "ref_vertices": n, "ref_faces": len(me2.polygons), "bounds_min": V.min(0).tolist(), "bounds_max": V.max(0).tolist(),
            "ref_boundary_edges": sum(1 for e in bmr.edges if len(e.link_faces) == 1), "ref_non_manifold_edges": sum(1 for e in bmr.edges if len(e.link_faces) > 2), "npz_sha256": sha(OUT + ".npz")})
json.dump(rep, open(OUT + ".json", "w"), indent=1)
print("C5_REFERENCE_DONE", {k: rep[k] for k in ("ref_vertices", "ref_faces", "ref_boundary_edges", "npz_sha256")})
