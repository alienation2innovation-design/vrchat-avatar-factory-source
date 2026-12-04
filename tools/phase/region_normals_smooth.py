"""Blender writer: replace the CUSTOM SPLIT NORMALS of a declared mesh region with the mesh's own computed smooth
vertex normals, so the region shades as one continuous field.  Positions, every shape key, weights, UVs, materials,
topology and every normal OUTSIDE the region are bit-identical (profile topology_preserving, region=[]).  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/region_normals_smooth.py -- spec.json
spec = {blend, out_blend, report, object, island_of (a vertex index: the region is that vertex's whole connected
        island) OR faces [[v0, v1, ...], ...] (vertex-set identified like face_winding_flip), derivation}

WHY.  face_winding_flip corrected 9 inverted tongue faces and gave their loops fresh post-flip smooth normals (f2);
the neighbouring loops kept their ORIGINAL custom normals, and the two fields disagree along the boundary - the
z3r inspections name a 'hard-edged vertical shading discontinuity down the tongue midline' on both looks (seam /
fold, aa and oh).  Blending at the boundary is arbitrary; the honest uniform field is the island's own computed
smooth normals everywhere, which is exactly what the flipped loops already carry.  REFUSES if the region resolves
to nothing or to the whole mesh.

KNOWN LIMIT (measured on z3u, 2026-10-31): Blender stores custom split normals QUANTIZED relative to the auto
normals, so normals_split_custom_set round-trips the untouched loops with a small drift (the geometry snapshot is
bit-identical; the RENDERED shading outside the region can shift by up to ~26 of 255 levels at grazing light -
median 9 across 3.5k pixels on the oh mouth capture).  face_winding_flip's whole-array rewrite carries the same
drift (unremarked on z3r, which verified improved).  Judge a successor of this writer on matched images, not on
the outside-region byte claim alone."""
import json
import os
import sys

import bpy

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)

region_faces = set()
if spec.get("island_of") is not None:
    adj = [[] for _ in range(len(me.vertices))]
    for e in me.edges:
        a, b = e.vertices
        adj[a].append(b)
        adj[b].append(a)
    comp = {int(spec["island_of"])}
    frontier = [int(spec["island_of"])]
    while frontier:
        nxt = {w for v in frontier for w in adj[v] if w not in comp}
        comp.update(nxt)
        frontier = list(nxt)
    region_faces = {p.index for p in me.polygons if all(v in comp for v in p.vertices)}
else:
    wanted = {frozenset(int(v) for v in f) for f in spec["faces"]}
    hits = {}
    for p in me.polygons:
        key = frozenset(p.vertices)
        if key in wanted:
            hits.setdefault(key, []).append(p.index)
    for w in wanted:
        got = hits.get(w, [])
        if len(got) != 1:
            raise SystemExit("REFUSED: face %s found %d times" % (sorted(w), len(got)))
        region_faces.add(got[0])
if not region_faces:
    raise SystemExit("REFUSED: the region resolves to no faces")
if len(region_faces) >= len(me.polygons):
    raise SystemExit("REFUSED: the region is the whole mesh; this writer is for a scoped island")

me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
old = {}
for p in me.polygons:
    for li in p.loop_indices:
        old[li] = tuple(me.loops[li].normal)
vn = {v.index: tuple(v.normal) for v in me.vertices}                                         # the computed smooth vertex normals: one continuous field
nors = []
changed = 0
for p in me.polygons:
    for li in p.loop_indices:
        if p.index in region_faces:
            nv = vn[me.loops[li].vertex_index]
            if nv != old[li]:
                changed += 1
            nors.append(nv)
        else:
            nors.append(old[li])
me.normals_split_custom_set(nors)
me.update()
if changed == 0:
    raise SystemExit("REFUSED: no loop normal changes; the region already shades smooth (no-op)")
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=[], expected_blocks=len(me.shape_keys.key_blocks))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"region_faces": len(region_faces), "loops_changed": changed, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("REGION NORMALS SMOOTH OK", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
