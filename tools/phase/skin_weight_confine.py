"""Blender writer (TOPOLOGY_PRESERVING profile): CONFINE named bones' skin weights to the geometry those bones own and hand the removed weight to a receiver
bone, saving a NEW .blend.  The `weight_confine` method of `contracts/pipeline/repair-methods.json` (item class skin_weights).  Nothing moves: the rest
pose, every shape key, UVs, materials and topology are bit-identical; only how the named vertices follow the bones changes.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/skin_weight_confine.py -- spec.json
spec = {blend, out_blend, report, body (Lord_Z_Base_Body), armature (Armature), groups: ["LeftEar1", "LeftEar2", "RightEar1", "RightEar2"], receiver: "Head",
        full_radius_m (0.05: a vertex this close to one of the groups' bone segments keeps its weights bit for bit), zero_radius_m (0.08: beyond this the
        groups' weight is 0; a smoothstep between), chain_clip_min_z_m (optional: ignore the chain below this world height -- bones that start inside the
        skull), check: {swing_deg: 40, max_outside_vertices: 0, exclude_group_substring: "Eye"}}

WHY (Lord Z z4b, 2026-11-04, dr-0439).  The ear bones' automatic weights spread over the whole face: 3403 skin vertices beyond 60 mm of any ear bone carry a
mean ear weight of 0.50, the chin 0.50.  At runtime the ears swing (PhysBones) with body motion, the ear-weighted chin skin swings with them, and the Head-rigid
teeth, tongue and cavity show through the chin -- Gary's VRChat observation.  The dental parts are correct (Head=1); the skin is what follows the wrong bone.
Confining the ear groups to the ears (full weight inside `full_radius_m` of the ear bone chain, smooth fall-off to zero at `zero_radius_m`) and giving the
removed weight to the Head makes the face Head-rigid like its contents.  The writer then POSES the armature in memory (ears swung `swing_deg` sideways,
outward, backward; head turned with the ears swung) and counts interior-component vertices outside the skin shell before and after; it REFUSES unless the
after-count meets `max_outside_vertices`.  The ears' own motion is proved unchanged (vertices inside `full_radius_m` bit-identical).  Pose state is restored
before saving; the file is saved at rest.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: out_blend exists: %s" % spec["out_blend"])
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = body.data
objects_all = [o.name for o in bpy.data.objects if o.type == "MESH"]
before = WI.extract_from_bpy(body.name, *[n for n in objects_all if n != body.name])
if not np.allclose(np.array(body.matrix_world), np.eye(4), atol=1e-6):
    raise SystemExit("REFUSED: the body object carries a non-identity world matrix")
GROUPS = list(spec["groups"])
RECV = spec.get("receiver", "Head")
R0, R1 = float(spec.get("full_radius_m", 0.05)), float(spec.get("zero_radius_m", 0.08))
if not (0 < R0 < R1):
    raise SystemExit("REFUSED: need 0 < full_radius_m < zero_radius_m")
gi = {vg.name: vg.index for vg in body.vertex_groups}
for g in GROUPS + [RECV]:
    if g not in gi or g not in arm.data.bones:
        raise SystemExit("REFUSED: group/bone %s missing on the body or armature" % g)
segs = [(np.array(arm.matrix_world @ arm.data.bones[g].head_local), np.array(arm.matrix_world @ arm.data.bones[g].tail_local)) for g in GROUPS]
# chain_clip_min_z_m (optional): the part of the bone chain BELOW this world height does not count as "the bones' own geometry".  Lord Z: the Ear1 heads sit inside
# the skull at eye level (z 1.634, 50 mm from the eyes), so a radius about the whole chain cannot separate the ears from the face; the visible ears rise from the
# crown (Head tail z 1.734), so the chain is clipped there and the eye/cheek skin falls outside every radius.
clip = spec.get("chain_clip_min_z_m")
if clip is not None:
    clip = float(clip); clipped = []
    for a, b in segs:
        lo, hi = (a, b) if a[2] <= b[2] else (b, a)
        if hi[2] < clip:
            continue
        if lo[2] < clip:
            t = (clip - lo[2]) / max(hi[2] - lo[2], 1e-9); lo = lo + t * (hi - lo)
        clipped.append((lo, hi))
    if not clipped:
        raise SystemExit("REFUSED: chain_clip_min_z_m leaves no bone segment")
    segs = clipped
V = np.array([v.co[:] for v in me.vertices], float)
n = len(V)


def seg_dist(P):
    best = np.full(len(P), np.inf)
    for a, b in segs:
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return best


d = seg_dist(V)
u = np.clip((d - R0) / (R1 - R0), 0.0, 1.0)
f = 1.0 - u * u * (3.0 - 2.0 * u)                      # 1 inside R0, smoothstep to 0 at R1
gidx = {gi[g] for g in GROUPS}
W = np.zeros(n)
for v in me.vertices:
    W[v.index] = sum(ge.weight for ge in v.groups if ge.group in gidx)
changed = np.where((W > 0.0) & (f < 1.0 - 1e-9))[0]
if len(changed) == 0:
    raise SystemExit("REFUSED: no vertex carries %s weight beyond %.0f mm of their bones; nothing to confine" % (GROUPS, R0 * 1000))

# ---- measurement helpers (in-memory posing; restored before save) -------------------------------------------------------------------------------------------
par = np.arange(n)


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for e in me.edges:
    a, b = e.vertices
    ra, rb = find(a), find(b)
    if ra != rb:
        par[ra] = rb
roots = np.array([find(i) for i in range(n)])
comps = {}
for i, r in enumerate(roots):
    comps.setdefault(int(r), []).append(i)
comps = sorted(comps.values(), key=len, reverse=True)
skin = np.array(comps[0]); inskin = np.zeros(n, bool); inskin[skin] = True
tris = []
for p in me.polygons:
    vs = list(p.vertices)
    if inskin[vs].all():
        for k in range(1, len(vs) - 1):
            tris.append((vs[0], vs[k], vs[k + 1]))
tris = np.array(tris)
excl = spec.get("check", {}).get("exclude_group_substring", "Eye")
names_by_index = {vg.index: vg.name for vg in body.vertex_groups}


def dominant(c):
    acc = {}
    for i in c:
        for ge in me.vertices[i].groups:
            acc[names_by_index[ge.group]] = acc.get(names_by_index[ge.group], 0.0) + ge.weight
    return max(acc, key=acc.get) if acc else ""


interior = [np.array(c) for c in comps[1:] if len(c) > 1 and excl not in dominant(c)]
saved_pose = {pb.name: (pb.rotation_mode, tuple(pb.rotation_quaternion), tuple(pb.rotation_euler), tuple(pb.location), tuple(pb.scale)) for pb in arm.pose.bones}
saved_pos = arm.data.pose_position
saved_keys = {kb.name: kb.value for kb in (me.shape_keys.key_blocks if me.shape_keys else [])}
mod_show = {m.name: m.show_viewport for m in body.modifiers}


def reset_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
    for kb in (me.shape_keys.key_blocks if me.shape_keys else []):
        kb.value = 0.0


def rot(bone, axis_world, deg):
    pb = arm.pose.bones[bone]
    axis_local = (arm.matrix_world @ pb.matrix).to_3x3().inverted() @ Vector(axis_world)
    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(axis_local.normalized(), math.radians(deg))


def evaluate():
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    return np.array([v.co[:] for v in body.evaluated_get(dg).data.vertices])


SW = float(spec.get("check", {}).get("swing_deg", 40))
L, Rr = [g for g in GROUPS if g.startswith("Left")], [g for g in GROUPS if g.startswith("Right")]
lroot, rroot = (L[0] if L else None), (Rr[0] if Rr else None)
POSES = {"ears_side": [(lroot, (0, 1, 0), SW), (rroot, (0, 1, 0), SW)], "ears_out": [(lroot, (0, 1, 0), SW), (rroot, (0, 1, 0), -SW)], "ears_back": [(lroot, (1, 0, 0), SW), (rroot, (1, 0, 0), SW)],
         "head_turn_ears_side": [(RECV, (0, 0, 1), 60), (lroot, (0, 1, 0), SW), (rroot, (0, 1, 0), SW)], "rest": []}


def protrusion():
    arm.data.pose_position = "POSE"
    out = {}
    tips = {}
    for name, ops in POSES.items():
        reset_pose()
        for b, ax, dg in ops:
            if b:
                rot(b, ax, dg)
        B = evaluate()
        bvh = BVHTree.FromPolygons([Vector(v) for v in B], [tuple(int(i) for i in t) for t in tris], all_triangles=True)
        cnt, worst, per = 0, 0.0, []
        for ci, c in enumerate(interior):
            cc, cw = 0, 0.0
            for p in B[c]:
                loc, nrm, idx, dist = bvh.find_nearest(Vector(p))
                if loc is not None:
                    s = float((Vector(p) - loc).dot(nrm)) * 1000
                    if s > 0.05:
                        cc += 1; cw = max(cw, s)
            if cc:
                per.append({"component": ci, "vertices": int(len(c)), "outside": cc, "max_mm": round(cw, 2), "centroid_rel_receiver_mm": [round(float(x) * 1000, 1) for x in (V[c].mean(axis=0) - np.array(arm.matrix_world @ arm.data.bones[RECV].head_local))]})
            cnt += cc; worst = max(worst, cw)
        per.sort(key=lambda r: -r["outside"])
        out[name] = {"interior_vertices_outside_skin": cnt, "max_outside_mm": round(worst, 2), "worst_components": per[:6]}
        tips[name] = B[d < R0 * 0.5].mean(axis=0).tolist() if (d < R0 * 0.5).any() else None   # the ears' own geometry: where it ends up in this pose
    reset_pose()
    arm.data.pose_position = saved_pos
    return out, tips


prot_before, tips_before = protrusion()

# ---- the confinement ------------------------------------------------------------------------------------------------------------------------------------------
recv = body.vertex_groups[RECV]
moved = np.zeros(n)
for i in changed:
    v = me.vertices[int(i)]
    removed = 0.0
    present = {ge.group: ge.weight for ge in v.groups}
    for g in GROUPS:
        vg = body.vertex_groups[g]
        if vg.index not in present:
            continue
        w = present[vg.index]
        nw = w * f[i]
        removed += w - nw
        if nw <= 1e-7:
            vg.remove([int(i)])
        else:
            vg.add([int(i)], float(nw), "REPLACE")
    if removed > 0:
        cur = present.get(recv.index, 0.0)
        recv.add([int(i)], float(cur + removed), "REPLACE")
        moved[i] = removed
# Every row the writer changed is NORMALISED to 1 (the invariants' weights_valid check judges changed rows; the shipped body carries rows that never were --
# FBX import normalises them anyway, so this changes what Unity skins by nothing and makes the row honest).  The row sums before are reported.
row_sums_before = np.array([sum(ge.weight for ge in me.vertices[int(i)].groups) for i in changed])
for i in changed:
    v = me.vertices[int(i)]
    tot = sum(ge.weight for ge in v.groups)
    if tot > 1e-9 and abs(tot - 1.0) > 1e-6:
        for ge in list(v.groups):
            body.vertex_groups[ge.group].add([int(i)], float(ge.weight / tot), "REPLACE")
me.update()
prot_after, tips_after = protrusion()

# ---- restore pose state exactly, verify, save ----------------------------------------------------------------------------------------------------------------
for pb in arm.pose.bones:
    mode, q, e, loc, sc = saved_pose[pb.name]
    pb.rotation_mode = mode; pb.rotation_quaternion = q; pb.rotation_euler = e; pb.location = loc; pb.scale = sc
arm.data.pose_position = saved_pos
for kb in (me.shape_keys.key_blocks if me.shape_keys else []):
    kb.value = saved_keys[kb.name]
bpy.context.view_layer.update()
after = WI.extract_from_bpy(body.name, *[n for n in objects_all if n != body.name])
inv = WI.verify("topology_preserving", before, after, region=np.array(sorted(int(i) for i in changed), dtype=np.int64), objects=after.get("objects"))
clo = spec.get("check", {})
ok_prot = all(r["interior_vertices_outside_skin"] <= int(clo.get("max_outside_vertices", 0)) for k, r in prot_after.items() if k != "rest")
ear_core = np.where(d < R0)[0]
far_before = W[d > 0.06]
report = {"profile": "topology_preserving", "groups": GROUPS, "receiver": RECV, "full_radius_mm": R0 * 1000, "zero_radius_mm": R1 * 1000,
          "vertices_with_group_weight_before": int((W > 0).sum()), "vertices_changed": int(len(changed)), "weight_moved_to_receiver": {"sum": round(float(moved.sum()), 3), "max": round(float(moved.max()), 3), "mean_over_changed": round(float(moved[changed].mean()), 3)},
          "beyond_60mm_before": {"vertices": int((far_before > 0).sum()), "mean_group_weight": round(float(far_before[far_before > 0].mean()), 3) if (far_before > 0).any() else 0.0},
          "ear_core_vertices_untouched": int(len(ear_core)), "changed_row_sums_before": {"min": round(float(row_sums_before.min()), 4), "max": round(float(row_sums_before.max()), 4), "not_normalised": int((np.abs(row_sums_before - 1.0) > 1e-4).sum())}, "protrusion_before": prot_before, "protrusion_after": prot_after, "ear_geometry_centroid_by_pose_before": tips_before, "ear_geometry_centroid_by_pose_after": tips_after,
          "check": clo, "closure_met": bool(ok_prot), "interior_components_checked": len(interior), "region_vertices": int(len(changed))}
report["invariants"] = inv["report_block"] if isinstance(inv, dict) and "report_block" in inv else inv
json.dump(report, open(spec["report"], "w"), indent=1)
if not ok_prot:
    raise SystemExit("REFUSED: interior geometry still leaves the skin after confinement: %s" % json.dumps(prot_after))
if not (report["invariants"].get("ok") if isinstance(report["invariants"], dict) else False):
    raise SystemExit("REFUSED: invariants failed: %s" % json.dumps(report["invariants"])[:800])
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("WEIGHT_CONFINE OK", json.dumps({k: report[k] for k in ("vertices_changed", "weight_moved_to_receiver", "protrusion_before", "protrusion_after", "closure_met")}))
