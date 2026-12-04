"""SINGLE BLENDER WRITER: the first honest BASE-v1 candidate - a clean template torso and legs joined to the approved Lord Z head, arms, hands, feet and tail.

    blender -b <b328e382 rigged.blend (read only: the result is written to a NEW file)> --python base_v1_build.py -- <spec.json>

Pipeline (every step recorded in <out>.report.json):
  A. RETARGET  the approved BEERUZ_BODY_A template (clean, unclothed, rigged, hash-proven) onto Lord Z: per-bone anisotropic transform blended by the template's own weights; the shoulder/upper-arm targets use
     the Lord Z arm GEOMETRY (his rig's shoulder joint sits about 15 cm below the visible deltoid); legs and spine use his rig joints.
  B. CUT       both bodies at the same explicit planes: neck, both upper arms, both ankles, tail.  Lord Z keeps head, arms+hands, feet, tail; the template keeps neck-to-ankle between them.
     Everything else of Lord Z (fused vest/shoulder panels, belt, stole, trousers, ankle wraps, legacy cuffs) is not carried.
  C. MERGE     the template into Lord Z's own bmesh (shape keys, UVs, vertex groups preserved; template vertices get zero-delta shape keys and weights mapped onto Lord Z's bone names).
  D. BRIDGE    every cut loop pair; E. report: topology, weights, joins, proportions, the legacy-slot/texture inventory.
Nothing is deleted from the source file; the legacy cuff objects are simply not in the new file.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_v1_common as C  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
REP = {"steps": {}, "joins": {}, "defects": []}


def log(*a):
    print("[base-v1]", *a, flush=True)


body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
PL = SPEC["planes"]
N = {k: Vector(v["normal"]).normalized() for k, v in PL.items()}
P0 = {k: Vector(v["point"]) for k, v in PL.items()}

# ---------------------------------------------------------------------------------------------------------- A. retarget
z = np.load(SPEC["template_npz"], allow_pickle=False)
V, W, bones = z["V"], z["W"], [str(b) for b in z["bones"]]
F_flat, flen = z["F"], z["face_len"]
tfaces, k = [], 0
for n in flen:
    tfaces.append(tuple(int(x) for x in F_flat[k:k + n]))
    k += n
tskel = json.load(open(SPEC["template_skeleton"]))["bones"]
tb = {b.name: {"head": np.array(arm.matrix_world @ b.head_local), "tail": np.array(arm.matrix_world @ b.tail_local)} for b in arm.data.bones}
for side, sgn in (("Left", 1.0), ("Right", -1.0)):                   # geometry-driven arm targets (mesh axis of the upper arm), not the low rig joint
    ua = SPEC["arm_axis"][side]
    sh_head = np.array([sgn * 0.065, 0.03, 1.445])
    tb[f"{side}Shoulder"] = {"head": sh_head, "tail": np.array(ua["start"])}
    tb[f"{side}UpperArm"] = {"head": np.array(ua["start"]), "tail": np.array(ua["end"])}
# TORSO bones: height-only mapping (no rotation).  Lord Z's rig tilts Spine/Chest 25-32 degrees against the template's (forward lean vs lordosis), which bends the chest slab into a shelf; the torso
# is therefore stretched between matching joint heights and shifted in depth, never rotated.
zmap = SPEC.get("torso_zmap")
if zmap:
    tz = [r_[0] for r_ in zmap["pairs"]]
    lz_ = [r_[1] for r_ in zmap["pairs"]]
    for tname in ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"):
        th_ = np.array(tskel[tname]["head"], float)
        tt_ = np.array(tskel[tname]["tail"], float)
        h2 = np.array([th_[0], th_[1] + zmap["dy"], float(np.interp(th_[2], tz, lz_))])
        t2 = np.array([tt_[0], tt_[1] + zmap["dy"], float(np.interp(tt_[2], tz, lz_))])
        tb[C.NAME_MAP[tname]] = {"head": h2, "tail": t2}
    REP["steps"]["torso_zmap"] = zmap
LAT = {"UpperArm.L": 1.32, "UpperArm.R": 1.32, "Shoulder.L": 1.25, "Shoulder.R": 1.25}
Vn, info, missing = C.retarget(V, W, bones, tskel, tb, lateral=LAT)
REP["steps"]["retarget"] = {"per_bone": info, "unweighted_vertices": missing}
log("retargeted template", len(Vn), "verts; unweighted", missing)

# torso widening: the template's ribcage/chest is narrower than the shoulders Lord Z needs (measured chest half-width about 0.20 m against 0.147 m); widen x (and a little y) by a measured
# piecewise profile, weighted to the TORSO bones only so the limb roots do not move (the ring fit re-centres them afterwards)
tw = SPEC.get("torso_widen")
if tw:
    bix = [bones.index(n_) for n_ in ("Hips", "Spine", "Chest", "UpperChest") if n_ in bones]
    wt_t = np.clip(W[:, bix].sum(axis=1), 0.0, 1.0)
    zs_ = np.array([r_[0] for r_ in tw["profile"]])
    sx_ = np.interp(Vn[:, 2], zs_, [r_[1] for r_ in tw["profile"]])
    sy_ = np.interp(Vn[:, 2], zs_, [r_[2] for r_ in tw["profile"]])
    cy_ = tw.get("y_center", -0.03)
    Vn = Vn.copy()
    Vn[:, 0] = Vn[:, 0] * (1.0 + (sx_ - 1.0) * wt_t)
    Vn[:, 1] = cy_ + (Vn[:, 1] - cy_) * (1.0 + (sy_ - 1.0) * wt_t)
    REP["steps"]["torso_widen"] = {"profile": tw["profile"], "verts_affected": int((wt_t > 0.05).sum())}

# front-surface fit of the exposed chest/abdomen: the template front is moved toward Lord Z's exposed skin surface, smoothed, so depth matches while the anatomy stays the template's
dg = bpy.context.evaluated_depsgraph_get()
bev = body.evaluated_get(dg)
bme = bev.to_mesh()
bvh_lz = BVHTree.FromPolygons([body.matrix_world @ v.co for v in bme.vertices], [tuple(p.vertices) for p in bme.polygons])
bev.to_mesh_clear()
fz = SPEC.get("front_fit")
tmesh = bpy.data.meshes.new("tmpl_tmp")
tmesh.from_pydata([tuple(v) for v in Vn], [], tfaces)
tmesh.update()
nrm = np.zeros_like(Vn)
for p in tmesh.polygons:
    for vi in p.vertices:
        nrm[vi] += np.array(p.normal)
nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
disp = np.zeros(len(Vn))
wt = np.zeros(len(Vn))
for i, v in enumerate(Vn if fz else []):
    if fz["z0"] <= v[2] <= fz["z1"] and abs(v[0]) < fz["halfwidth"] and nrm[i][1] < -0.35:
        hit = bvh_lz.ray_cast(Vector((v[0], -1.0, v[2])), Vector((0, 1, 0)), 2.0)
        if hit[0] is not None:
            tw = min(1.0, (v[2] - fz["z0"]) / 0.05, (fz["z1"] - v[2]) / 0.05, (fz["halfwidth"] - abs(v[0])) / 0.03)
            disp[i] = (hit[0].y - fz["inset"]) - v[1]
            wt[i] = max(0.0, tw)
adj = [set() for _ in Vn]
for f in tfaces:
    for a in range(len(f)):
        adj[f[a]].add(f[(a + 1) % len(f)])
        adj[f[(a + 1) % len(f)]].add(f[a])
d = disp * wt
for _ in range(25):                                                    # smooth the displacement field: keep volume, drop the clothed-surface noise
    nd = d.copy()
    for i in range(len(d)):
        if adj[i]:
            nd[i] = 0.5 * d[i] + 0.5 * np.mean([d[j] for j in adj[i]])
    d = nd
d = np.clip(d, -0.06, 0.06)
Vn[:, 1] += d
REP["steps"]["front_fit"] = {"moved_verts": int((np.abs(d) > 1e-4).sum()), "max_shift_mm": round(float(np.abs(d).max() * 1000), 1)}
bpy.data.meshes.remove(tmesh)

# ring fit: at every join the template is scaled radially (and centred) to the measured Lord Z ring, tapering back to its own anatomy along the limb
def smooth01(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


RING_REPORT = {}
for jn, rt in SPEC["ring_targets"].items():
    n_ = N[rt["plane"]]
    p_ = P0[rt["plane"]]
    sign = rt["retained"]                                         # +1: the template keeps the side the normal points to; -1: the opposite side
    L_fit, Rmax = rt["length"], rt["rmax"]
    cen_lz = Vector(rt["center"])
    d_ = (Vn - np.array(p_)) @ np.array(n_)
    u_ = sign * d_                                                # depth into the retained template side
    rad_v = Vn - np.array(p_) - np.outer(d_, np.array(n_))
    rr = np.linalg.norm(rad_v - np.array(rt["axis_offset"]) if "axis_offset" in rt else rad_v, axis=1)
    sel0 = (np.abs(d_) < 0.006) & (rr < Rmax)
    if sel0.sum() < 6:
        RING_REPORT[jn] = {"error": "template ring not found"}
        continue
    cen_t = Vn[sel0].mean(0)
    cen_t_perp = cen_t - np.array(p_) - ((cen_t - np.array(p_)) @ np.array(n_)) * np.array(n_)
    r_t = float(np.mean(np.linalg.norm(Vn[sel0] - cen_t, axis=1)))
    f_ = rt["radius"] / r_t
    shift = np.array(cen_lz) - np.array(p_)
    shift = shift - (shift @ np.array(n_)) * np.array(n_) - cen_t_perp
    near = (u_ > -0.01) & (u_ < L_fit) & (np.linalg.norm(Vn - cen_t - np.outer((Vn - cen_t) @ np.array(n_), np.array(n_)), axis=1) < Rmax)
    w = np.array([smooth01(1.0 - max(0.0, u) / L_fit) for u in u_])
    w[~near] = 0.0
    q = Vn - cen_t
    ax_c = np.outer(q @ np.array(n_), np.array(n_))
    rad_c = q - ax_c
    r_c = np.linalg.norm(rad_c, axis=1)
    w_rad = np.clip((Rmax - r_c) / max(1e-6, Rmax - 1.25 * r_t), 0.0, 1.0)         # radial falloff: only the limb/neck TUBE is refit, never the trapezius/chest/thigh mass around it
    w_rad = w_rad * w_rad * (3 - 2 * w_rad)
    w = w * w_rad
    Vn = cen_t + ax_c + rad_c * (1.0 + (f_ - 1.0) * w)[:, None] + shift[None, :] * w[:, None]
    RING_REPORT[jn] = {"template_radius_before": round(r_t, 4), "target_radius": rt["radius"], "factor": round(f_, 3), "verts_adjusted": int((w > 0.01).sum()), "centre_shift_mm": round(float(np.linalg.norm(shift) * 1000), 1)}
REP["steps"]["ring_fit"] = RING_REPORT
log("ring fit", RING_REPORT)

# Taubin (volume-preserving) smoothing of the shoulder / upper-chest zone: the retarget stretches the template's axilla and pectoral folds into a visible crease
sm = SPEC.get("shoulder_smooth")
if sm:
    adj2 = [set() for _ in Vn]
    for f in tfaces:
        for a_ in range(len(f)):
            adj2[f[a_]].add(f[(a_ + 1) % len(f)])
            adj2[f[(a_ + 1) % len(f)]].add(f[a_])
    zone = (Vn[:, 2] > sm["z0"]) & (Vn[:, 2] < sm["z1"]) & (np.abs(Vn[:, 0]) < sm["halfwidth"])
    wz = np.array([smooth01(min((v[2] - sm["z0"]) / 0.04, (sm["z1"] - v[2]) / 0.04)) if zone[i] else 0.0 for i, v in enumerate(Vn)])
    before = Vn.copy()
    for it in range(sm["iterations"]):
        for lam in (sm["lambda"], sm["mu"]):
            avg = np.array([Vn[list(adj2[i])].mean(0) if adj2[i] else Vn[i] for i in range(len(Vn))])
            Vn = Vn + lam * (avg - Vn) * wz[:, None]
    REP["steps"]["shoulder_smooth"] = {"iterations": sm["iterations"], "verts_in_zone": int(zone.sum()), "max_move_mm": round(float(np.linalg.norm(Vn - before, axis=1).max() * 1000), 1)}

# ---------------------------------------------------------------------------------------------------------- B. template side
tbm = bmesh.new()
tdl = tbm.verts.layers.deform.verify()                 # created BEFORE the vertices: adding a layer later would invalidate every vertex reference
tv = [tbm.verts.new(tuple(v)) for v in Vn]
for f in tfaces:
    try:
        tbm.faces.new([tv[i] for i in f])
    except ValueError:
        pass
tbm.verts.ensure_lookup_table()
for i in range(len(Vn)):                               # template weights live in the bmesh deform layer so the plane cuts interpolate them onto the new vertices
    for bi in np.nonzero(W[i] > 1e-5)[0]:
        tv[i][tdl][int(bi)] = float(W[i, bi])


def bisect(bm, name, geom_filter=None):
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    if geom_filter is not None:
        vs = [v for v in bm.verts if geom_filter(v.co)]
        vset = set(vs)
        es = [e for e in bm.edges if e.verts[0] in vset or e.verts[1] in vset]
        fs = [f for f in bm.faces if any(v in vset for v in f.verts)]
        geom = vs + es + fs
    r = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=P0[name], plane_no=N[name])
    return r


def arm_axis_dist(co, side):
    """Distance to the whole arm polyline (upper arm, forearm, hand, fingertip) taken from the Lord Z geometry/rig."""
    pts = [Vector(p) for p in SPEC["arm_axis"][side]["poly"]]
    best = 1e9
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = max(0.0, min(1.0, (co - a).dot(ab) / ab.length_squared))
        best = min(best, (co - (a + ab * t)).length)
    return best


def near_arm(co, side):
    return arm_axis_dist(co, side) < 0.16 and (co - P0["arm" + side[0]]).dot(N["arm" + side[0]]) > -0.2


# cut the template at every plane (restricted so a slanted plane only touches its own limb), then delete the wrong sides
bisect(tbm, "neck", lambda c: abs(c.z - P0["neck"].z) < 0.2 and abs(c.x) < 0.2)
for s in ("L", "R"):
    side = "Left" if s == "L" else "Right"
    bisect(tbm, "arm" + s, lambda c, side=side: near_arm(c, side))
    bisect(tbm, "ankle" + s, lambda c, s=s: abs(c.z - P0["ankle" + s].z) < 0.15 and (c.x > 0) == (s == "L"))
tbm.faces.ensure_lookup_table()
kill = []
for f in tbm.faces:
    c = f.calc_center_median()
    gone = c.z > P0["neck"].z + 1e-6
    for s in ("L", "R"):
        side = "Left" if s == "L" else "Right"
        if arm_axis_dist(c, side) < 0.14 and (c - P0["arm" + s]).dot(N["arm" + s]) > 1e-6 and c.z < P0["neck"].z - 0.02:
            gone = True
        if c.z < P0["ankle" + s].z - 1e-6 and (c.x > 0) == (s == "L") and abs(c.x) > 0.03:
            gone = True
    if gone:
        kill.append(f)
bmesh.ops.delete(tbm, geom=kill, context="FACES")
loose = [v for v in tbm.verts if not v.link_faces]
bmesh.ops.delete(tbm, geom=loose, context="VERTS")
log("template after cuts: verts", len(tbm.verts), "faces", len(tbm.faces))
REP["steps"]["template_cut"] = {"verts": len(tbm.verts), "faces": len(tbm.faces), "boundary_edges": sum(1 for e in tbm.edges if len(e.link_faces) == 1)}

# the tail hole: a circular opening on the template's back where the tail axis meets it
th = SPEC["tail"]
tail_c = Vector(th["center"])
hit = None
tmp_me = bpy.data.meshes.new("tt")
tbm.to_mesh(tmp_me)
tbvh = BVHTree.FromPolygons([v.co.copy() for v in tmp_me.vertices], [tuple(p.vertices) for p in tmp_me.polygons])
bpy.data.meshes.remove(tmp_me)
loc = None
for dx in (0.0013, -0.0013, 0.0031, -0.0031):                          # the template is mirror-symmetric: a ray exactly on x=0 can slip through the centre seam
    loc, nor, idx, dist = tbvh.ray_cast(Vector((tail_c.x + dx, tail_c.y + 0.6, th["hole_z"])), Vector((0, -1, 0)), 1.5)
    if loc is not None:
        break
if loc is None:
    raise RuntimeError("the tail axis does not meet the template's back")
hole_center = loc
tbm.faces.ensure_lookup_table()
kill = [f for f in tbm.faces if (f.calc_center_median() - hole_center).length < th["hole_radius"] and f.calc_center_median().y > hole_center.y - 0.04]
bmesh.ops.delete(tbm, geom=kill, context="FACES")
loose = [v for v in tbm.verts if not v.link_faces]
bmesh.ops.delete(tbm, geom=loose, context="VERTS")
REP["steps"]["tail_hole"] = {"center": [round(x, 4) for x in hole_center], "radius_m": th["hole_radius"], "faces_removed": len(kill)}

# ---------------------------------------------------------------------------------------------------------- C. Lord Z side (cut + keep)
bm = bmesh.new()
bm.from_mesh(body.data)
bm.verts.ensure_lookup_table()
dl = bm.verts.layers.deform.verify()
gnames = {g.index: g.name for g in body.vertex_groups}
gidx = {g.name: g.index for g in body.vertex_groups}
tail_ids = {gidx[n] for n in ("Tail1", "Tail2", "Tail3", "Tail4", "Tail5", "Tail6")}
mw = body.matrix_world
assert np.allclose(np.array(mw), np.eye(4)), "Beeruz_Body carries a non-identity world matrix"


def dom(v):
    best, bw = -1, 0.0
    for g, w in v[dl].items():
        if w > bw:
            best, bw = g, w
    return best


bisect(bm, "neck", lambda c: abs(c.z - P0["neck"].z) < 0.2 and abs(c.x) < 0.2)
for s in ("L", "R"):
    side = "Left" if s == "L" else "Right"
    bisect(bm, "arm" + s, lambda c, side=side: near_arm(c, side))
    bisect(bm, "ankle" + s, lambda c, s=s: abs(c.z - P0["ankle" + s].z) < 0.15 and (c.x > 0) == (s == "L"))
bisect(bm, "tail", lambda c: abs(c.z - P0["tail"].z) < 0.2 and abs(c.x) < 0.12 and c.y > 0.1)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
keep_faces = set()
for f in bm.faces:
    c = f.calc_center_median()
    k_ = False
    if c.z > P0["neck"].z - 1e-6:
        k_ = True
    for s in ("L", "R"):
        side = "Left" if s == "L" else "Right"
        if arm_axis_dist(c, side) < 0.14 and (c - P0["arm" + s]).dot(N["arm" + s]) > -1e-6 and c.z < P0["neck"].z - 0.02:
            k_ = True
        if c.z < P0["ankle" + s].z + 1e-6 and (c.x > 0) == (s == "L") and abs(c.x) > 0.03:
            k_ = True
    if abs(c.x) < 0.12 and c.z < P0["tail"].z + 1e-6 and c.y > 0.1 and sum(1 for v in f.verts if dom(v) in tail_ids) >= max(1, len(f.verts) // 2 + 1):
        k_ = True
    if k_:
        keep_faces.add(f)
drop = [f for f in bm.faces if f not in keep_faces]
bmesh.ops.delete(bm, geom=drop, context="FACES")
loose = [v for v in bm.verts if not v.link_faces]
bmesh.ops.delete(bm, geom=loose, context="VERTS")
# drop tiny floating islands (clothing fragments that survived the classification)
bm.faces.ensure_lookup_table()
seen, comps = set(), []
for f in bm.faces:
    if f in seen:
        continue
    stack, comp = [f], []
    seen.add(f)
    while stack:
        g = stack.pop()
        comp.append(g)
        for e in g.edges:
            for h in e.link_faces:
                if h not in seen:
                    seen.add(h)
                    stack.append(h)
    comps.append(comp)
comps.sort(key=len, reverse=True)
REP["steps"]["lordz_components"] = [len(c) for c in comps]
small = [f for c in comps if len(c) < 200 for f in c]
bmesh.ops.delete(bm, geom=small, context="FACES")
loose = [v for v in bm.verts if not v.link_faces]
bmesh.ops.delete(bm, geom=loose, context="VERTS")
REP["steps"]["lordz_kept"] = {"verts": len(bm.verts), "faces": len(bm.faces), "components_kept": [len(c) for c in comps if len(c) >= 200], "small_fragments_dropped": len(small)}
log("Lord Z kept", len(bm.verts), "verts", len(bm.faces), "faces; components", REP["steps"]["lordz_kept"]["components_kept"])

# ---------------------------------------------------------------------------------------------------------- D. merge the template in
mat_new = bpy.data.materials.new("BASE_template_skin")
mat_new.use_nodes = True
mat_new.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*SPEC["template_skin_rgb"], 1.0)
mat_new.diffuse_color = (*SPEC["template_skin_rgb"], 1.0)
body.data.materials.append(mat_new)
mat_slot = len(body.data.materials) - 1
shape_layers = list(bm.verts.layers.shape.values())
new_v = {}
for v in tbm.verts:
    nv = bm.verts.new(v.co)
    for lay in shape_layers:
        nv[lay] = v.co.copy()
    for bi, w in v[tdl].items():
        tgt = C.NAME_MAP.get(bones[bi])
        if tgt in gidx:
            nv[dl][gidx[tgt]] = nv[dl].get(gidx[tgt], 0.0) + w
    new_v[v.index] = nv
n_new_faces = 0
for f in tbm.faces:
    try:
        nf = bm.faces.new([new_v[v.index] for v in f.verts])
        nf.material_index = mat_slot
        nf.smooth = True
        n_new_faces += 1
    except ValueError:
        pass
bm.verts.ensure_lookup_table()
REP["steps"]["merge"] = {"template_verts": len(new_v), "template_faces": n_new_faces, "uv": "template faces carry no UVs yet (flat colour)"}


# ---------------------------------------------------------------------------------------------------------- E. bridge the cut loops
def boundary_loops(bm_):
    edges = [e for e in bm_.edges if len(e.link_faces) == 1]
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        a, b = find(e.verts[0]), find(e.verts[1])
        if a != b:
            parent[a] = b
    groups = {}
    for e in edges:
        groups.setdefault(find(e.verts[0]), []).append(e)
    return list(groups.values())


def move_vert(v, delta):
    """Move a vertex AND every shape-key layer by the same delta (a shape key stores absolute positions: moving only v.co would be undone by the Basis key)."""
    v.co += delta
    for lay in shape_layers:
        v[lay] = v[lay] + delta


template_vs = set(new_v.values())
loops = boundary_loops(bm)
info_loops = []
for lp in loops:
    vs = {v for e in lp for v in e.verts}
    cen = sum((v.co for v in vs), Vector()) / len(vs)
    is_t = sum(1 for v in vs if v in template_vs) > len(vs) / 2
    rad = sum(((v.co - cen).length for v in vs)) / len(vs)
    info_loops.append({"edges": lp, "center": cen, "template": is_t, "n": len(lp), "radius": rad})
tmpl_loops = [l for l in info_loops if l["template"]]
lz_loops = [l for l in info_loops if not l["template"]]
REP["steps"]["loops_before_bridge"] = {"template": [(l["n"], [round(x, 3) for x in l["center"]], round(l["radius"], 4)) for l in tmpl_loops],
                                       "lordz": [(l["n"], [round(x, 3) for x in l["center"]], round(l["radius"], 4)) for l in lz_loops]}
# the tail: extend the Lord Z tail loop toward the hole by extruding rings along the line from the loop to the hole centre (a clean tube, no new anatomy invented beyond the tube)
tail_loop = min(lz_loops, key=lambda l: abs(l["center"].z - P0["tail"].z) + abs(l["center"].x) * 2 + (0 if l["center"].y > 0.1 else 1))
hole_loop = min(tmpl_loops, key=lambda l: (l["center"] - hole_center).length)
if SPEC["tail"].get("shift_root", True):                                    # carry the tail root onto the template's back, falling off smoothly down the tail (the tail tip stays where Meshy put it)
    delta = hole_loop["center"] - tail_loop["center"]
    start_vs = {v for e in tail_loop["edges"] for v in e.verts}
    comp, stack = set(start_vs), list(start_vs)
    while stack:
        v = stack.pop()
        for e in v.link_edges:
            o = e.other_vert(v)
            if o not in comp and o not in template_vs:
                comp.add(o)
                stack.append(o)
    L_b = SPEC["tail"].get("blend_length", 0.35)
    moved = 0
    for v in comp:
        wv = smooth01(1.0 - max(0.0, P0["tail"].z - v.co.z) / L_b)
        if wv > 1e-4:
            move_vert(v, delta * wv)
            moved += 1
    REP["steps"]["tail_shift"] = {"delta_mm": [round(x * 1000, 1) for x in delta], "verts_moved": moved, "component_verts": len(comp), "blend_length_m": L_b}
    for l in lz_loops:
        l["center"] = sum((v.co for v in {v for e in l["edges"] for v in e.verts}), Vector()) / len({v for e in l["edges"] for v in e.verts})
pairs = []
used = set()
for tl in lz_loops:
    cand = [m for m in tmpl_loops if id(m) not in used and m is not hole_loop]
    if tl is tail_loop:
        m = hole_loop
    else:
        m = min(cand, key=lambda m_: (m_["center"] - tl["center"]).length)
    used.add(id(m))
    pairs.append((tl, m))
bridged = []
for tl, m in pairs:
    gap = (tl["center"] - m["center"]).length
    res = bmesh.ops.bridge_loops(bm, edges=tl["edges"] + m["edges"], use_pairs=False, use_cyclic=True, use_merge=False, merge_factor=0.5, twist_offset=0)
    for f in res["faces"]:
        f.material_index = mat_slot if m["template"] else f.material_index
        f.smooth = True
    bridged.append({"lordz_center": [round(x, 3) for x in tl["center"]], "template_center": [round(x, 3) for x in m["center"]], "gap_m": round(gap, 4), "lordz_loop_edges": tl["n"],
                    "template_loop_edges": m["n"], "bridge_faces": len(res["faces"]), "lordz_radius": round(tl["radius"], 4), "template_radius": round(m["radius"], 4)})
REP["joins"] = bridged
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
open_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
REP["steps"]["after_bridge"] = {"verts": len(bm.verts), "faces": len(bm.faces), "boundary_edges": open_edges, "nonmanifold_edges": nm}
log("bridged", len(bridged), "joins; boundary edges left", open_edges)

# ---------------------------------------------------------------------------------------------------------- write the NEW object
new_me = bpy.data.meshes.new("BASE_v1_Body")
new_ob = bpy.data.objects.new("BASE_v1_Body", new_me)
bpy.context.scene.collection.objects.link(new_ob)
src_keys = list(body.data.shape_keys.key_blocks) if body.data.shape_keys else []
for kb in src_keys:                                     # recreate the key blocks first so bm.to_mesh writes the interpolated shape layers into them (visemes, blink, expressions survive)
    new_ob.shape_key_add(name=kb.name, from_mix=False)
bm.to_mesh(new_me)
if src_keys:
    nk = new_me.shape_keys.key_blocks
    for kb in src_keys:
        t_ = nk[kb.name]
        t_.slider_min, t_.slider_max, t_.value, t_.mute = kb.slider_min, kb.slider_max, kb.value, kb.mute
        t_.relative_key = nk[kb.relative_key.name]
        t_.vertex_group = kb.vertex_group
        t_.interpolation = kb.interpolation
for m in body.data.materials:
    new_me.materials.append(m)
for p in new_me.polygons:
    p.use_smooth = True
for g in body.vertex_groups:
    new_ob.vertex_groups.new(name=g.name)
# vertex groups are carried by the deform layer written above; re-apply by index (same order)
md = new_ob.modifiers.new("Armature", "ARMATURE")
md.object = arm
new_ob["af_role"] = "BASE-v1 CANDIDATE 1 (PENDING_GARY_VISUAL_REVIEW): Lord Z head/arms/hands/feet/tail + Body A template torso/legs; NOT approved"
# dominant-bone colours (inspection aid) and join markers
lay = new_me.color_attributes.new("dominant_bone", "BYTE_COLOR", "POINT")
rng = np.random.default_rng(7)
pal = {i: tuple(rng.uniform(0.2, 1.0, 3)) + (1.0,) for i in range(len(new_ob.vertex_groups))}
for v in new_me.vertices:
    best, bw = -1, 0.0
    for g in v.groups:
        if g.weight > bw:
            best, bw = g.group, g.weight
    lay.data[v.index].color = pal.get(best, (0.5, 0.5, 0.5, 1.0))
# remove the source body and the legacy cuffs from THIS new file only
for nme in ("Beeruz_Body", "LeftForearmCuff", "RightForearmCuff"):
    o = bpy.data.objects.get(nme)
    if o is not None:
        bpy.data.objects.remove(o, do_unlink=True)
new_ob.name = "Beeruz_Body"
new_me.name = "Beeruz_Body"
# weights / topology report
unweighted = sum(1 for v in new_me.vertices if not v.groups)
maxinf = max((len(v.groups) for v in new_me.vertices), default=0)
tri = sum(len(p.vertices) - 2 for p in new_me.polygons)
quads = sum(1 for p in new_me.polygons if len(p.vertices) == 4)
REP["mesh"] = {"verts": len(new_me.vertices), "polys": len(new_me.polygons), "triangles": tri, "quad_polys": quads, "unweighted_verts": unweighted, "max_influences": maxinf,
               "materials": [m.name if m else None for m in new_me.materials], "shape_keys": len(new_me.shape_keys.key_blocks) if new_me.shape_keys else 0,
               "uv_layers": [u.name for u in new_me.uv_layers]}
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_build')
REP["out"] = SPEC["out"]
json.dump(REP, open(SPEC["out"] + ".report.json", "w"), indent=1, default=str)
print("BASE_V1_DONE", json.dumps(REP["mesh"]), json.dumps(REP["steps"]["after_bridge"]))
