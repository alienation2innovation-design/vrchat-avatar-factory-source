"""Ship patch (Blender writer, MECHANICAL, geometry-preserving): on an already assembled ship .blend, reverse the winding of named garment pieces that are inside-out and add the delivery contract's `Toggle_<id>_off` shape keys.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/ship_patch.py -- spec.json
spec = {blend, out_blend, report, assemble_spec (the spec the blend was assembled with: piece order and npz paths), orient: {auto_flip_below: 0.25, flip: [names]}, toggles: {id: [piece names]}}

What it does NOT do: no vertex ever moves (the script compares every vertex position of the mesh before and after, bit for bit, and refuses otherwise), no new surface is authored, no piece is added or removed, weights/UVs/materials are untouched.
Piece ranges come from the assemble spec's merge order (slot order, stable) and are VERIFIED against the pieces' own vertex positions; a mismatch refuses.  Writes a NEW .blend; an existing output refuses."""
import json
import os
import sys

import bpy
import bmesh
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.phase import garment_pieces as GP  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gob = bpy.data.objects["Lord_Z_Garments"]
me = gob.data
asm = json.load(open(spec["assemble_spec"]))
slot_names = list(asm["materials"])
order = sorted(asm["pieces"], key=lambda q: slot_names.index(q["material"]))     # the merge order used by s8_assemble (stable sort by material slot)
pieces = []
for pc in order:
    z = np.load(pc["npz"])
    pieces.append({"name": pc["name"], "V": z["V"].astype(float), "F": z["F"].reshape(-1, 3).astype(np.int64)})
ranges = GP.piece_ranges([len(p["V"]) for p in pieces])
if ranges[-1][1] != len(me.vertices):
    raise SystemExit("REFUSED: the pieces carry %d vertices, the mesh %d" % (ranges[-1][1], len(me.vertices)))
before = np.empty(len(me.vertices) * 3, np.float32)
me.vertices.foreach_get("co", before)
before = before.reshape(-1, 3)
for p, (a, b) in zip(pieces, ranges):
    if not np.allclose(before[a:b], p["V"].astype(np.float32), atol=1e-6):
        raise SystemExit("REFUSED: the mesh vertices of piece %s do not match its npz (the merge order or the mesh changed)" % p["name"])
fo = []
acc = 0
for p in pieces:
    p["poly_range"] = (acc, acc + len(p["F"]))
    acc += len(p["F"])
if acc != len(me.polygons):
    raise SystemExit("REFUSED: the pieces carry %d faces, the mesh %d" % (acc, len(me.polygons)))
orient = spec.get("orient", {})
scores = {p["name"]: GP.orientation_scores(p["V"], p["F"]) for p in pieces}
flip = GP.pieces_to_flip(scores, float(orient.get("auto_flip_below", 0.25)), orient.get("flip", []))
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
for p in pieces:
    if p["name"] in flip:
        for i in range(*p["poly_range"]):
            bm.faces[i].normal_flip()
bm.to_mesh(me)
bm.free()
me.update()
after = np.empty(len(me.vertices) * 3, np.float32)
me.vertices.foreach_get("co", after)
if not np.array_equal(before.reshape(-1), after):
    raise SystemExit("REFUSED: a vertex moved")
rep_t = {}
if spec.get("toggles"):
    gob.shape_key_add(name="Basis", from_mix=False)
    name_range = {p["name"]: r for p, r in zip(pieces, ranges)}
    for tid, names in spec["toggles"].items():
        rng = [name_range[n] for n in names if n in name_range]
        if not rng:
            rep_t[tid] = {"status": "NO_GEOMETRY", "pieces": names}
            continue
        tgt = GP.collapse_targets(before, rng)
        sk = gob.shape_key_add(name="Toggle_%s_off" % tid, from_mix=False)
        for i in np.flatnonzero(np.any(tgt != before, axis=1)):
            sk.data[int(i)].co = tgt[i].tolist()
        rep_t[tid] = {"status": "OK", "shape_key": sk.name, "pieces": [n for n in names if n in name_range], "missing_pieces": [n for n in names if n not in name_range], "vertices": int(sum(b - a for a, b in rng))}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
rep = {"label": spec.get("label"), "source_blend": spec["blend"], "vertices_moved": 0, "orientation_fraction_outward": {k: round(v, 3) for k, v in scores.items()}, "flipped": flip, "toggles": rep_t,
       "garment_shape_keys": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else [], "triangles": len(me.polygons)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("PATCHED", json.dumps(rep)[:800], flush=True)
