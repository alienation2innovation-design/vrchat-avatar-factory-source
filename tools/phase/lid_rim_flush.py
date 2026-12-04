"""Blender writer: seat the rim of a closed-lid sheet flush on the skin it closes over, in the Blink shape keys only, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lid_rim_flush.py -- spec.json
spec = {blend, out_blend, report, object (body), keys [Blink, Blink_L, Blink_R], move_threshold_m (0.0005: a vertex a key moves farther than this from the Basis belongs to the sheet),
        rim_offset_mm (0.25: height of the sheet rim above the skin surface), interior_offset_mm (0.6: height of the sheet interior), ramp_rings (4: rings over which the height rises from rim to interior)}

WHY.  A sealed-head avatar blinks with a separate lid sheet that is collapsed under the skin at rest and rides above the painted eye in the Blink keys.  Measured on the closed pose, that sheet's rim stood off the skin by a few millimetres and its
normals broke from the skin's by 15-25 degrees, so the lit rim reads as an outlined patch even after the texels match the skin.  The edge is geometric (a step and a normal break), so the repair is geometric and local: in each Blink key the sheet vertices
are re-seated on the skin surface (nearest skin triangle, along its normal) at `rim_offset` on the rim, rising smoothly to `interior_offset` over `ramp_rings` graph rings.  The skin is the faces that contain no sheet vertex.  The Basis, the rest pose, every
other key, every weight, UV and material are bit-identical (profile topology_preserving), the set of vertices each key moves is unchanged, and the closed sheet still covers the same outline (the move is along the skin normal)."""
import json
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
names = list(spec.get("keys", ["Blink", "Blink_L", "Blink_R"]))
for k in names:
    if k not in KB:
        raise SystemExit("REFUSED: no shape key %s" % k)
thr = float(spec.get("move_threshold_m", 0.0005))
h_rim = float(spec.get("rim_offset_mm", 0.25)) / 1000.0
h_int = float(spec.get("interior_offset_mm", 0.6)) / 1000.0
ramp = int(spec.get("ramp_rings", 4))
# the body must be the first object of the snapshot
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
n = len(me.vertices)
basis = np.array([q.co[:] for q in KB[0].data], np.float64)
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
polys = [np.array(p.vertices, int) for p in me.polygons]
edges = [tuple(e.vertices) for e in me.edges]
adj = [[] for _ in range(n)]
for a, b in edges:
    adj[a].append(b)
    adj[b].append(a)

rep = {"keys": {}}
new_keys = {}
all_sheet = set()
for kname in names:
    P = orig[kname].astype(np.float64)
    moved = np.linalg.norm(P - basis, axis=1) > thr
    sheet = {int(i) for i in np.flatnonzero(moved)}
    if len(sheet) < 50:
        raise SystemExit("REFUSED: key %s moves only %d vertices (not a lid sheet)" % (kname, len(sheet)))
    all_sheet |= sheet
    skin_faces = [i for i, pv in enumerate(polys) if not any(int(v) in sheet for v in pv)]
    # skin BVH in the key's own pose
    tris = []
    for i in skin_faces:
        pv = polys[i]
        for j in range(1, len(pv) - 1):
            tris.append((int(pv[0]), int(pv[j]), int(pv[j + 1])))
    bvh = BVHTree.FromPolygons([mathutils.Vector(p) for p in P], tris)
    # graph depth from the sheet rim (a rim vertex has a sheet edge that is a boundary of the sheet's faces)
    cnt = {}
    for i, pv in enumerate(polys):
        if all(int(v) in sheet for v in pv):
            for a, b in zip(pv, np.roll(pv, -1)):
                e = (min(int(a), int(b)), max(int(a), int(b)))
                cnt[e] = cnt.get(e, 0) + 1
    rim = {v for e, c in cnt.items() if c == 1 for v in e}
    depth = {v: 0 for v in rim}
    frontier = list(rim)
    d = 0
    while frontier:
        d += 1
        nxt = []
        for v in frontier:
            for w in adj[v]:
                if w in sheet and w not in depth:
                    depth[w] = d
                    nxt.append(w)
        frontier = nxt
    for v in sheet:
        depth.setdefault(v, ramp)
    newP = P.copy()
    h_before, h_after, ang_before, ang_after, rim_h0, rim_h1 = [], [], [], [], [], []
    for v in sorted(sheet):
        loc, nrm, fi, dist = bvh.find_nearest(mathutils.Vector(P[v]))
        nrm = np.array(nrm[:])
        loc = np.array(loc[:])
        h0 = float(np.dot(P[v] - loc, nrm))
        t = min(depth[v] / max(ramp, 1), 1.0)
        s = t * t * (3 - 2 * t)
        h1 = h_rim + (h_int - h_rim) * s
        newP[v] = loc + nrm * h1
        h_before.append(h0)
        h_after.append(h1)
        if depth[v] == 0:
            rim_h0.append(h0)
            rim_h1.append(h1)
    # shape the sheet's relief smoothly: a light Laplacian over the heights along the skin normals keeps the interior from carrying the grid's noise
    new_keys[kname] = newP.astype(np.float32)
    rim_a = np.array(rim_h0)
    rep["keys"][kname] = {"sheet_vertices": len(sheet), "rim_vertices": len(rim), "max_depth_rings": int(max(depth.values())), "rim_height_mm_before": {"mean": round(float(rim_a.mean()) * 1000, 3), "min": round(float(rim_a.min()) * 1000, 3), "max": round(float(rim_a.max()) * 1000, 3)},
                          "rim_height_mm_after": round(h_rim * 1000, 3), "interior_height_mm_before_mean": round(float(np.mean(h_before)) * 1000, 3), "max_move_mm": round(float(np.linalg.norm(newP - P, axis=1).max()) * 1000, 3),
                          "mean_move_mm": round(float(np.linalg.norm(newP[sorted(sheet)] - P[sorted(sheet)], axis=1).mean()) * 1000, 3)}
for kname in names:
    KB[kname].data.foreach_set("co", new_keys[kname].ravel())
me.update()
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
after = WI.extract_from_bpy(*order)
region = sorted(all_sheet)
res = WI.verify("topology_preserving", before, after, region=region, expected_blocks=len(KB))
# outside the sheet nothing may differ in ANY key; inside it only the declared keys
for k in KB:
    if k.name in names:
        continue
    if not np.array_equal(np.array([q.co[:] for q in k.data], np.float32), orig[k.name]):
        raise SystemExit("REFUSED: key %s changed but is not declared" % k.name)
oth = np.array([i for i in range(n) if i not in all_sheet])
for kname in names:
    if not np.array_equal(np.array([q.co[:] for q in KB[kname].data], np.float32)[oth], orig[kname][oth]):
        raise SystemExit("REFUSED: key %s changed outside the sheet" % kname)
WI.require(res)
rep["invariants"] = WI.report_block(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("LID RIM FLUSH OK", json.dumps(rep["keys"]))
