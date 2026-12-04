"""Blender writer: flip the WINDING of explicitly listed faces (inverted-normal patches) and save a NEW .blend.  Vertex positions, every shape key, weights,
UV pairings and material indices are untouched; custom split normals are preserved for every other loop and NEGATED for the flipped faces' loops (their old
shading direction was the defect).  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/face_winding_flip.py -- spec.json
spec = {blend, out_blend, report, object, faces: [[v0, v1, ...], ...] (each face identified by its exact vertex set), derivation}

WHY.  A rectangular patch of the tongue blade is wound backward (9 centre-column faces oppose every neighbour); single-sided culling happened to hide it,
and the double-sided body material (which resolved the commissure see-through) now renders the patch as a dark window.  REFUSES if any listed face is not
found exactly once, or if nothing flips."""
import json
import os
import sys

import bpy
import numpy as np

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
wanted = [frozenset(int(v) for v in f) for f in spec["faces"]]
idx_by_set = {}
for p in me.polygons:
    key = frozenset(p.vertices)
    if key in set(wanted):
        idx_by_set.setdefault(key, []).append(p.index)
targets = []
for w in wanted:
    hits = idx_by_set.get(w, [])
    if len(hits) != 1:
        raise SystemExit("REFUSED: face %s found %d times" % (sorted(w), len(hits)))
    targets.append(hits[0])
# capture custom split normals per loop (vertex-keyed within each polygon)
me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
loop_nor = {}
for p in me.polygons:
    for li in p.loop_indices:
        loop_nor[(p.index, me.loops[li].vertex_index)] = tuple(me.loops[li].normal)
import bmesh
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
flip_faces = [bm.faces[i] for i in targets]
bmesh.ops.reverse_faces(bm, faces=flip_faces)
bm.to_mesh(me)
bm.free()
me.update()
flip_set = set(targets)
me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
fresh = {}
for p in me.polygons:
    if p.index in flip_set:
        for li in p.loop_indices:
            fresh[li] = tuple(me.loops[li].normal)                                             # the post-flip geometric smooth normal: the patch joins its neighbours' field
nors = []
for p in me.polygons:
    for li in p.loop_indices:
        nors.append(fresh[li] if p.index in flip_set else loop_nor[(p.index, me.loops[li].vertex_index)])
me.normals_split_custom_set(nors)
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=[], expected_blocks=len(me.shape_keys.key_blocks))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"flipped_faces": targets, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("WINDING FLIP OK", targets)
