"""SINGLE BLENDER WRITER: put the body behind the inner wall of a FITTED ring garment (the belt): the declared body attachment region, second part.

    blender -b <blend after the residual fit> --python blender_scripts/authoring/lordz_body_behind_ring.py -- <spec.json> <out.blend>

spec: {"garment": "Garment_Belt", "axis_xy": [x, y], "gap_m": 0.0006, "taper_m": 0.03, "max_move_m": 0.059, "original_npz": <approved body world coordinates (V)>, "garments": [...], "wall_m": .., "margin_m": ..}

Why: the first region stage judges a body vertex against the NEAREST garment sheet.  The belt lies under the vest flaps, so old clothing volume that the retopology fused into the body (wedges hanging from the shoulder bones: the root of a flap, the strip beside its edge) is nearer to a flap sheet and is
called "skin under the cloth", yet it stands outside the belt's inner wall and the belt would have to climb over it (a radial lift cannot clear a wedge's near-vertical side).  The belt is therefore fitted to the real skin FIRST (residual fit), and THEN every movable body vertex that stands outside the fitted belt's inner wall, at its own azimuth and height, goes radially back to just behind that wall (`gap_m`): the same rule the first stage applies to every garment, evaluated against the belt's own final wall.  Skin the fit already cleared does not move.  Beyond the belt's top and bottom edge the move tapers
to nothing over `taper_m` (the nearest ring row stands in for the wall), so no cliff is cut into the body.  Limb and hand vertices never move.  The total move from the approved body stays within `max_move_m` (cumulative over every region stage); a vertex that would need more is moved as far as the limit
allows and the remainder shows up as measured penetration, never hidden.  The record (`.body-region.npz` / `.json`) is written against the ORIGINAL approved body (cumulative, the format of lordz_body_under_garments).  Shape keys receive the same displacement.  The garment, UVs, weights and every other object are untouched."""
import json
import math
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
TAPER = SPEC.get("taper_m", 0.03)
MAX_MOVE = SPEC.get("max_move_m", 0.059)
AX = np.array(SPEC["axis_xy"], float)
LIMB_KEYS = ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")

body = bpy.data.objects["Beeruz_Body"]
belt = bpy.data.objects[SPEC["garment"]]
me = body.data
n = len(me.vertices)
P = np.empty(n * 3)
me.vertices.foreach_get("co", P)
P = P.reshape(-1, 3)
O = np.load(SPEC["original_npz"])["V"]
limb_idx = {g.index for g in body.vertex_groups if any(k in g.name for k in LIMB_KEYS)}
limb_w = np.array([sum(gg.weight for gg in v.groups if gg.group in limb_idx) for v in me.vertices])
hand_verts = {v for p in me.polygons if p.material_index in (2, 5) for v in p.vertices}
movable = np.array([limb_w[i] < 0.5 and i not in hand_verts for i in range(n)])

belt.data.calc_loop_triangles()
bv = [belt.matrix_world @ v.co for v in belt.data.vertices]
bvh = BVHTree.FromPolygons(bv, [tuple(t.vertices) for t in belt.data.loop_triangles])
zs = np.array([v.z for v in bv])
zlo, zhi = float(zs.min()), float(zs.max())


def inner_radius(phi, z):
    """radius of the belt's INNER wall at azimuth phi, height z: the first hit of a ray from the axis outward."""
    d = Vector((math.sin(phi), -math.cos(phi), 0.0))
    loc, nor, idx, dist = bvh.ray_cast(Vector((AX[0], AX[1], z)), d)
    return None if loc is None else dist


cur = P.copy()
n_moved, n_capped = 0, 0
for i in np.nonzero(movable)[0]:
    x, y, z = cur[i]
    if z < zlo - TAPER or z > zhi + TAPER:
        continue
    zc = min(max(z, zlo + 0.002), zhi - 0.002)
    r = math.hypot(x - AX[0], y - AX[1])
    phi = math.atan2(x - AX[0], -(y - AX[1]))
    r_in = inner_radius(phi, zc)
    if r_in is None:
        continue
    r_t = r_in - GAP
    if r <= r_t:
        continue
    edge = max(0.0, zlo - z, z - zhi)
    t = max(0.0, 1.0 - edge / TAPER)
    w = t * t * (3 - 2 * t)
    want = (r - r_t) * w
    room = MAX_MOVE - float(np.linalg.norm(cur[i] - O[i]))
    mv = min(want, max(room, 0.0))
    if mv < want - 1e-9:
        n_capped += 1
    if mv <= 1e-9:
        continue
    cur[i] = (x - (x - AX[0]) / r * mv, y - (y - AX[1]) / r * mv, z)
    n_moved += 1

me.vertices.foreach_set("co", cur.ravel())
if me.shape_keys:
    delta = cur - P
    for kb in me.shape_keys.key_blocks:
        K = np.empty(n * 3)
        kb.data.foreach_get("co", K)
        kb.data.foreach_set("co", (K.reshape(-1, 3) + delta).ravel())
me.update()
stored = np.empty(n * 3)
me.vertices.foreach_get("co", stored)
stored = stored.reshape(-1, 3)
moved = np.nonzero((np.round(stored, 7) != np.round(O, 7)).any(axis=1))[0]            # the gate's own definition of "moved": the per-vertex hash rounds to 1e-7 m
np.savez(OUT + ".body-region.npz", indices=moved, old=O[moved], new=stored[moved])
disp = np.linalg.norm(stored - O, axis=1)
rep = {"garments": SPEC["garments"], "gap_m": GAP, "wall_m": SPEC.get("wall_m"), "margin_m": SPEC.get("margin_m"), "max_move_m": MAX_MOVE, "cumulative_against_original": True, "body_vertices": n, "moved_vertices": int(len(moved)),
       "vertices_moved_by_this_stage": n_moved, "vertices_limited_by_the_move_cap": n_capped, "excluded_limb_or_hand_vertices": int((~movable).sum()),
       "displacement_mm": {"p50": float(np.percentile(disp[moved], 50) * 1000), "p90": float(np.percentile(disp[moved], 90) * 1000), "p99": float(np.percentile(disp[moved], 99) * 1000), "max": float(disp.max() * 1000)} if len(moved) else {}}
json.dump(rep, open(OUT + ".body-region.json", "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_body_behind_ring')
print("BODY BEHIND RING WRITTEN", OUT, json.dumps(rep)[:400])
