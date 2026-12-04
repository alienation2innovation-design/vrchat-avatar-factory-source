"""Blender (read-only) measurements of the face defects a finish pass repairs, on an EXACT candidate blend and its shipped albedo, written as one JSON the closure evidence quotes.  Avatar-agnostic: every region, index range and rule comes from the spec.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/measure_face_defects.py -- spec.json
spec = {blend, atlas, report, object, reference_blend (optional: the PREDECESSOR candidate, measured the same way for the before numbers),
        nose {centre_world, radius_m, hue_rule {order, min_step}, gutter_px},
        lids {keys [Blink, Blink_L, Blink_R], move_threshold_m, rim_offset_mm},
        cavity {region [first, last], keys [...], band_mm (3: the lowest band of the cavity in a key)},
        tongue {tongue [a, b], lower_teeth [a, b], upper_teeth [a, b], up [0,0,1], keys [...], max_cap_mm}}

Numbers (all absolute, in millimetres or counts):
  nose_off_hue_texels            texels inside the UV footprint (plus gutter) of the faces within radius_m of centre_world that break the product's skin hue rule
  lid_rim_*                      per Blink key: the closed lid sheet's RIM height above the nearest skin triangle along its normal (mean, max |.|), and the normal break between rim vertices and that skin
  lid_inplane_shift_mm_max       largest displacement of a sheet vertex PERPENDICULAR to the skin normal relative to `reference_blend` (the closed sheet still covers the same outline)
  cavity_lower_rim_saw_mm        per key and overall max: height of a vertex above or below the MEDIAN height of the other lowest-band vertices within +-3.5 mm in x and +-3 mm in depth (an alternate-vertex dip stands out; a smooth curved row does not), over the vertices in the lowest `band_mm` of the cavity in that key
  tongue_min_signed_clear_mm     per key: the smallest signed distance from a tongue vertex or edge midpoint to the crowns (capped closed proxies; undefined sign counted as invalid)
Nothing is written but the report."""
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
from tools.phase import surface_clearance as SC  # noqa: E402
from tools.phase import uv_raster as UR  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))


def read_keys(blend, obj, names):
    bpy.ops.wm.open_mainfile(filepath=blend)
    me = bpy.data.objects[obj].data
    KB = me.shape_keys.key_blocks
    return {k: np.array([q.co[:] for q in KB[k].data], np.float64) for k in names}, np.array([q.co[:] for q in KB[0].data], np.float64)


obj = spec.get("object", "Lord_Z_Base_Body")
lid_keys = spec["lids"]["keys"]
ref_keys = ref_basis = None
if spec.get("reference_blend"):
    ref_keys, ref_basis = read_keys(spec["reference_blend"], obj, lid_keys)
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[obj]
me = ob.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
basis = np.array([q.co[:] for q in KB[0].data], np.float64)
rep = {"candidate_blend": spec["blend"], "atlas": spec["atlas"]}

# ---- nose
nz = spec["nose"]
mw = np.array(ob.matrix_world)
Vw = (np.c_[basis, np.ones(n)] @ mw.T)[:, :3]
near = np.linalg.norm(Vw - np.array(nz["centre_world"], float), axis=1) < float(nz["radius_m"])
img = bpy.data.images.load(spec["atlas"])
W, H = img.size
px = np.array(img.pixels[:], np.float32).reshape(H, W, 4)[:, :, :3] * 255
uvd = me.uv_layers.active.data
faces = [p for p in me.polygons if any(near[v] for v in p.vertices)]
mask = UR.dilate(UR.footprint([[uvd[l].uv[:] for l in p.loop_indices] for p in faces], W, H), int(nz.get("gutter_px", 2)))
hue = nz.get("hue_rule", {"order": ["B", "R", "G"], "min_step": [15, 8]})
rep["nose_off_hue_texels"] = int(UR.off_hue(np.rint(px), hue)[mask].sum())
rep["nose_footprint_texels"] = int(mask.sum())

# ---- lids
L = spec["lids"]
thr = float(L.get("move_threshold_m", 0.0005))
polys = [np.array(p.vertices, int) for p in me.polygons]
lid = {}
for k in lid_keys:
    P = np.array([q.co[:] for q in KB[k].data], np.float64)
    moved = np.linalg.norm(P - basis, axis=1) > thr
    sheet = set(np.flatnonzero(moved).tolist())
    skin_tris = [(int(pv[0]), int(pv[j]), int(pv[j + 1])) for pv in polys if not any(int(v) in sheet for v in pv) for j in range(1, len(pv) - 1)]
    bvh = BVHTree.FromPolygons([mathutils.Vector(p) for p in P], skin_tris)
    cnt = {}
    for pv in polys:
        if all(int(v) in sheet for v in pv):
            for a, b in zip(pv, np.roll(pv, -1)):
                e = (min(int(a), int(b)), max(int(a), int(b)))
                cnt[e] = cnt.get(e, 0) + 1
    rim = sorted({v for e, c in cnt.items() if c == 1 for v in e})
    h, ang = [], []
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        v.co = P[v.index]
    bm.normal_update()
    for v in rim:
        loc, nrm, fi, dist = bvh.find_nearest(mathutils.Vector(P[v]))
        nrm = np.array(nrm[:])
        h.append(float(np.dot(P[v] - np.array(loc[:]), nrm)))
        vn = np.array(bm.verts[v].normal[:])
        ang.append(float(np.degrees(np.arccos(np.clip(np.dot(vn, nrm), -1, 1)))))
    bm.free()
    h = np.array(h)
    row = {"sheet_vertices": len(sheet), "rim_vertices": len(rim), "rim_height_mm_mean": round(float(h.mean()) * 1000, 3), "rim_height_mm_abs_max": round(float(np.abs(h).max()) * 1000, 3),
           "rim_normal_break_deg_mean": round(float(np.mean(ang)), 2), "rim_normal_break_deg_max": round(float(np.max(ang)), 2)}
    if ref_keys is not None:
        d = P - ref_keys[k]
        # perpendicular-to-skin displacement needs the skin normal at each vertex: use the unit direction from the sheet vertex to its nearest skin point's normal
        shift = []
        for v in sorted(sheet):
            loc, nrm, fi, dist = bvh.find_nearest(mathutils.Vector(P[v]))
            nrm = np.array(nrm[:])
            dv = d[v]
            shift.append(float(np.linalg.norm(dv - np.dot(dv, nrm) * nrm)))
        row["inplane_shift_mm_max"] = round(max(shift) * 1000, 3)
    lid[k] = row
rep["lids"] = lid
rep["lid_rim_height_mm_abs_max"] = max(r["rim_height_mm_abs_max"] for r in lid.values())
rep["lid_rim_normal_break_deg_mean_max"] = max(r["rim_normal_break_deg_mean"] for r in lid.values())
if ref_keys is not None:
    rep["lid_inplane_shift_mm_max"] = max(r["inplane_shift_mm_max"] for r in lid.values())

# ---- cavity saw
C = spec["cavity"]
lo, hi = C["region"]
inreg = np.zeros(n, bool)
inreg[lo:hi + 1] = True
nbr = [[] for _ in range(n)]
for e in me.edges:
    a, b = e.vertices
    if inreg[a] and inreg[b]:
        nbr[a].append(b)
        nbr[b].append(a)
band = float(C.get("band_mm", 3.0)) / 1000.0
saw = {}
for k in C["keys"]:
    P = np.array([q.co[:] for q in KB[k].data], np.float64)
    idx = np.arange(lo, hi + 1)
    zmin = P[idx, 2].min()
    low = np.array([v for v in idx if P[v, 2] <= zmin + band])
    # a saw is a vertex off the median height of the band vertices around it (within +-3.5 mm along x and +-3 mm in depth): an alternate-vertex dip stands out, a smooth curved row does not, and the open patch boundary does not bias it
    r = []
    for v in low:
        m = (np.abs(P[low, 0] - P[v, 0]) < 0.0035) & (np.abs(P[low, 1] - P[v, 1]) < 0.003) & (low != v)
        if m.sum() >= 3:
            r.append(float(abs(P[v, 2] - np.median(P[low[m], 2]))))
    saw[k] = round(max(r) * 1000, 3) if r else None
rep["cavity_lower_rim_saw_mm"] = saw
rep["cavity_lower_rim_saw_mm_max"] = max(v for v in saw.values() if v is not None)

# ---- tongue clearance
T = spec["tongue"]
Ti, LO, UP = (np.arange(T[k][0], T[k][1] + 1) for k in ("tongue", "lower_teeth", "upper_teeth"))
tset, toothset = set(Ti.tolist()), set(LO.tolist()) | set(UP.tolist())
tf = [tuple(int(v) for v in p.vertices) for p in me.polygons if all(int(v) in tset for v in p.vertices)]
tooth_faces = [tuple(int(v) for v in p.vertices) for p in me.polygons if all(int(v) in toothset for v in p.vertices)]
used = np.array(sorted({v for f in tooth_faces for v in f}))
remap = {int(v): i for i, v in enumerate(used)}
TFt = np.array([[remap[f[0]], remap[f[i]], remap[f[i + 1]]] for f in tooth_faces for i in range(1, len(f) - 1)], np.int64)
par = list(range(len(used)))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for t in TFt:
    for a, b in ((t[0], t[1]), (t[1], t[2])):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
groups = {}
for i in range(len(used)):
    groups.setdefault(find(i), []).append(i)
edges = sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in tf for i in range(len(f))})
clear = {}
for k in T["keys"]:
    P = np.array([q.co[:] for q in KB[k].data], np.float64)
    Vs, Fs, off = [], [], 0
    for members in groups.values():
        loc = {v: i for i, v in enumerate(members)}
        Fc = np.array([[loc[a], loc[b], loc[c]] for a, b, c in TFt if a in loc], np.int64)
        V2, F2, rr = SC.closed_proxy(P[used][members], Fc, max_hole_mm=float(T.get("max_cap_mm", 8.0)))
        if not rr["valid"]:
            raise SystemExit("REFUSED: a crown cannot be closed for measurement: %s" % rr["reason"])
        Vs.append(V2)
        Fs.append(F2 + off)
        off += len(V2)
    samples = np.vstack([P[Ti], np.array([(P[a] + P[b]) / 2 for a, b in edges])])
    r = SC.bvh_signed(np.vstack(Vs), np.vstack(Fs), samples)
    d = np.where(r["valid"], r["sign"] * r["distance"], np.nan)
    clear[k] = {"min_signed_clear_mm": None if np.isnan(d).all() else round(float(np.nanmin(d)) * 1000, 3), "invalid_samples": int((~r["valid"]).sum())}
rep["tongue_clearance_to_crowns"] = clear
vals = [v["min_signed_clear_mm"] for v in clear.values()]
rep["tongue_min_signed_clear_mm_all_keys"] = None if any(v is None for v in vals) else min(vals)
rep["tongue_invalid_samples_total"] = sum(v["invalid_samples"] for v in clear.values())
rep["lip_clearance"] = "UNCERTAIN: the mouth opening is the boundary of the body skin component; judged on the Unity capture of each viseme"
json.dump(rep, open(spec["report"], "w"), indent=1)
print("FACE MEASURE OK", json.dumps({k: v for k, v in rep.items() if k in ("nose_off_hue_texels", "lid_rim_height_mm_abs_max", "lid_rim_normal_break_deg_mean_max", "cavity_lower_rim_saw_mm_max", "tongue_min_signed_clear_mm_all_keys", "tongue_invalid_samples_total")}))
