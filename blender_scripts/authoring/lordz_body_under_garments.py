"""SINGLE BLENDER WRITER: remove the LEGACY CLOTH VOLUMES that the approved body mesh still carries under the newly constructed garments (a DECLARED body attachment region).

    blender -b <blend with the new garment objects and their `<garment>__outer_proxy` sheets> --python blender_scripts/authoring/lordz_body_under_garments.py -- <spec.json> <out.blend>

Why: the approved body is one watertight mesh whose retopology fused the old, rejected clothing into the skin as thick slabs (a hanging flap is a ~30 mm wedge; the new, faithful garment is a 2.5 mm cloth).  A new garment cannot sit cleanly outside those slabs, so a
vertex-wise fit chases them (ragged, puffy results).  Gary's rule allows changes to the body INSIDE a declared attachment region; this stage is that declaration made executable and verifiable.

  region = body vertices (never limb- or hand-weighted) within `margin_m` of a garment's OUTER SHEET (its outward-facing construction surface) that lie on the outer side of the garment's inner wall - old clothing volume that the new garment replaces.
  move   = along the sheet normal to just behind the inner wall (`wall_m` + `gap_m` behind the sheet), weighted by (1 - distance / margin) so the volume tapers into the untouched body; never outward, never by more than `max_move_m`.
  record = vertex indices, original and new coordinates (npz), counts and displacement statistics (json).  Shape-key blocks receive the same displacement, so every key keeps its own delta.  The proxy sheets are deleted before the file is written.

Only `Beeruz_Body` vertices change; topology, UVs, weights, materials, hands, wrists, armature, eyes, teeth and tongue are untouched.  The source blend is never written."""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
GAP = SPEC.get("gap_m", 0.0006)
WALL = SPEC.get("wall_m", 0.0025)
MARGIN = SPEC.get("margin_m", 0.03)
MAX_MOVE = SPEC.get("max_move_m", 0.06)
LIMB_KEYS = ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")

body = bpy.data.objects["Beeruz_Body"]
me = body.data
n = len(me.vertices)
P = np.empty(n * 3)
me.vertices.foreach_get("co", P)
P = P.reshape(-1, 3)
limb_idx = {g.index for g in body.vertex_groups if any(k in g.name for k in LIMB_KEYS)}
limb_w = np.array([sum(gg.weight for gg in v.groups if gg.group in limb_idx) for v in me.vertices])
hand_verts = {v for p in me.polygons if p.material_index in (2, 5) for v in p.vertices}
movable = np.array([limb_w[i] < 0.5 and i not in hand_verts for i in range(n)])

sv, st = [], []
proxies = []
for name in SPEC["garments"]:
    px = bpy.data.objects[name + "__outer_proxy"]
    proxies.append(px)
    px.data.calc_loop_triangles()
    b0 = len(sv)
    sv += [px.matrix_world @ v.co for v in px.data.vertices]
    st += [tuple(b0 + i for i in t.vertices) for t in px.data.loop_triangles]
sbvh = BVHTree.FromPolygons(sv, st)
# distance from a sheet point to the sheet's own boundary: inside the footprint the old volume is removed completely, beside the footprint it tapers
import bmesh
from mathutils.kdtree import KDTree
bnd_pts = []
for px in proxies:
    bm_ = bmesh.new()
    bm_.from_mesh(px.data)
    bnd_pts += [px.matrix_world @ v.co for v in bm_.verts if v.is_boundary]
    bm_.free()
kd_b = KDTree(len(bnd_pts))
for i_, p_ in enumerate(bnd_pts):
    kd_b.insert(p_, i_)
kd_b.balance()
RIM_FULL = SPEC.get("rim_full_m", 0.010)
INSIDE_REACH = SPEC.get("inside_reach_m", 0.09)
FULL_NEAR = SPEC.get("full_near_m", 0.012)
RIDGE_ONLY = SPEC.get("ridge_only_m", 0.0)      # garments laid over the body's own surface (the trousers): only old relief that stands more than this proud of the sheet (the old sash ridges) is removed; the garment is lifted over the rest

PASSES = SPEC.get("passes", 4)
# solid garments (for poke-through detection: any body triangle that intersects a garment solid has all its vertices pulled back in full)
solid_v, solid_t = [], []
for gname in SPEC["garments"]:
    go = bpy.data.objects[gname]
    go.data.calc_loop_triangles()
    b0 = len(solid_v)
    solid_v += [go.matrix_world @ v.co for v in go.data.vertices]
    solid_t += [tuple(b0 + i for i in t.vertices) for t in go.data.loop_triangles]
solid_bvh = BVHTree.FromPolygons(solid_v, solid_t)
body_tris = [tuple(t.vertices) for t in me.loop_triangles] if (me.calc_loop_triangles() or True) else []
cur = P.copy()
total = np.zeros((n, 3))
for _pass in range(PASSES):
    # a coarse body triangle can cross the garment although its vertices clear it; the pull is therefore repeated from the updated positions until it settles
    step = np.zeros((n, 3))
    cross = BVHTree.FromPolygons([Vector(c) for c in cur], body_tris).overlap(solid_bvh)
    forced = {vv for bt, _g in cross for vv in body_tris[bt]}
    for i in np.nonzero(movable)[0]:
        v = Vector(cur[i])
        loc, nor, idx, dist = sbvh.find_nearest(v, INSIDE_REACH)
        if loc is None:
            continue
        d_rim = kd_b.find(loc)[2]
        s_ = (v - loc).dot(nor)                      # signed distance along the sheet's OUTWARD normal (> 0: outside the sheet)
        need = s_ + WALL + GAP                       # how far the vertex must move back to sit behind the inner wall
        if need <= 0 or s_ <= RIDGE_ONLY:
            continue                                 # already behind the inner wall (legitimate skin under the cloth) or not proud enough to count as old relief
        w_in = min(1.0, d_rim / RIM_FULL)                       # 1 well inside the footprint, 0 at the rim
        w_taper = min(1.0, max(0.0, (MARGIN - dist) / (MARGIN - FULL_NEAR)))      # beside the footprint: full within FULL_NEAR, then soft
        w = 1.0 if i in forced else max(w_in, w_taper)
        mv = min(MAX_MOVE - float(np.linalg.norm(total[i])), need * w)       # cumulative over the passes: never beyond MAX_MOVE in total
        if mv > 1e-9:
            step[i] = -np.array(nor) * mv
    if not step.any():
        break
    cur = cur + step
    total += step
disp = np.linalg.norm(total, axis=1)
moved = np.nonzero(disp > 1e-9)[0]
newP = cur
me.vertices.foreach_set("co", newP.ravel())
if me.shape_keys:
    delta = newP - P
    for kb in me.shape_keys.key_blocks:
        K = np.empty(n * 3)
        kb.data.foreach_get("co", K)
        kb.data.foreach_set("co", (K.reshape(-1, 3) + delta).ravel())
me.update()
stored = np.empty(n * 3)                 # what the mesh actually holds (single precision): the record and the per-vertex hashes must agree on exactly these numbers
me.vertices.foreach_get("co", stored)
stored = stored.reshape(-1, 3)
orig_path = SPEC.get("original_npz")
if orig_path:
    # the record is always against the ORIGINAL approved body (cumulative over every stage that touched it)
    O = np.load(orig_path)["V"]
    moved = np.nonzero((np.round(stored, 7) != np.round(O, 7)).any(axis=1))[0]            # the gate's own definition of "moved": the per-vertex hash rounds to 1e-7 m
    np.savez(OUT + ".body-region.npz", indices=moved, old=O[moved], new=stored[moved])
    disp = np.linalg.norm(stored - O, axis=1)
else:
    np.savez(OUT + ".body-region.npz", indices=moved, old=P[moved], new=stored[moved])
rep = {"garments": SPEC["garments"], "gap_m": GAP, "wall_m": WALL, "margin_m": MARGIN, "max_move_m": MAX_MOVE, "cumulative_against_original": bool(orig_path), "body_vertices": n, "moved_vertices": int(len(moved)), "excluded_limb_or_hand_vertices": int((~movable).sum()),
       "displacement_mm": {"p50": float(np.percentile(disp[moved], 50) * 1000), "p90": float(np.percentile(disp[moved], 90) * 1000), "p99": float(np.percentile(disp[moved], 99) * 1000), "max": float(disp.max() * 1000)} if len(moved) else {}}
json.dump(rep, open(OUT + ".body-region.json", "w"), indent=1)
for px in proxies:
    bpy.data.objects.remove(px)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_body_under_garments')
print("BODY UNDER GARMENTS WRITTEN", OUT, json.dumps(rep)[:400])
