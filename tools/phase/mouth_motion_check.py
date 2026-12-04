"""READ-ONLY regression check (Blender): does any INTERIOR part of the body (teeth, tongue, cavity, eyelid shells -- every connected component but the skin
shell) leave the skin under head/neck motion, under the swing of named extra bones (ears: PhysBone-driven at runtime), under every speech shape with the
head still, and under both combined?  The blend is posed IN MEMORY and never saved.  Retained from Lord Z dr-0439 (2026-11-04: ear-bone weights on the chin
skin let the Head-rigid teeth show beneath the chin in VRChat).

    blender -b <blend> --factory-startup --python tools/phase/mouth_motion_check.py -- spec.json
spec = {out, body (Lord_Z_Base_Body), armature (Armature), head_bone (Head), neck_bone (Neck), swing_bones (["LeftEar1", "RightEar1"]), swing_deg (40),
        shape_prefix ("vrc.v_"), exclude_group_substring ("Eye": eyeballs are interior components that legitimately bulge through the lids)}

Verdict: `motion_only_ok` is True when NO interior vertex is outside the skin shell in any head/neck pose or bone swing with every shape at zero (the shell's
opened mouth is not an opening at rest, so 0 is the honest bound).  Speech-shape rows are reported separately: with the mouth opened, the tongue and teeth are
'outside' the closed-mouth shell by construction, so those rows are compared with the rest-shape baseline and listed, never judged by this check.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if spec.get("blend"):
    bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects[spec.get("armature", "Armature")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
me = body.data
HEAD, NECK = spec.get("head_bone", "Head"), spec.get("neck_bone", "Neck")
SWING = [b for b in spec.get("swing_bones", ["LeftEar1", "RightEar1"]) if b in arm.pose.bones]
SW = float(spec.get("swing_deg", 40))
PFX = spec.get("shape_prefix", "vrc.v_")
EXCL = spec.get("exclude_group_substring", "Eye")
for m in body.modifiers:
    if m.type == "ARMATURE" and m.object:
        m.object.data.pose_position = "POSE"
n = len(me.vertices)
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
gname = {vg.index: vg.name for vg in body.vertex_groups}


def dominant(c):
    acc = {}
    for i in c:
        for ge in me.vertices[i].groups:
            acc[gname[ge.group]] = acc.get(gname[ge.group], 0.0) + ge.weight
    return max(acc, key=acc.get) if acc else ""


interior = [(ci, np.array(c)) for ci, c in enumerate(comps[1:], 1) if len(c) > 1 and EXCL not in dominant(c)]
V0 = np.array([v.co[:] for v in me.vertices])
head0 = np.array(arm.matrix_world @ arm.data.bones[HEAD].head_local)


def reset():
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


L = [b for b in SWING if b.startswith("Left")]; R = [b for b in SWING if b.startswith("Right")]
MOTION = {"rest": [], "neck_turn_L60": [(NECK, (0, 0, 1), 60)], "neck_turn_R60": [(NECK, (0, 0, 1), -60)], "head_turn_L60": [(HEAD, (0, 0, 1), 60)], "head_turn_R60": [(HEAD, (0, 0, 1), -60)],
          "head_tilt_L30": [(HEAD, (0, 1, 0), 30)], "head_tilt_R30": [(HEAD, (0, 1, 0), -30)], "nod_down40": [(NECK, (1, 0, 0), -20), (HEAD, (1, 0, 0), -20)], "nod_up40": [(NECK, (1, 0, 0), 20), (HEAD, (1, 0, 0), 20)],
          "turn_tilt_down_L": [(NECK, (0, 0, 1), 40), (HEAD, (0, 0, 1), 20), (HEAD, (0, 1, 0), 20), (NECK, (1, 0, 0), -15), (HEAD, (1, 0, 0), -15)]}
if SWING:
    MOTION.update({"swing_side": [(b, (0, 1, 0), SW) for b in SWING], "swing_out": [(b, (0, 1, 0), SW) for b in L] + [(b, (0, 1, 0), -SW) for b in R], "swing_in": [(b, (0, 1, 0), -SW) for b in L] + [(b, (0, 1, 0), SW) for b in R],
                   "swing_back": [(b, (1, 0, 0), SW) for b in SWING], "swing_fwd": [(b, (1, 0, 0), -SW) for b in SWING], "head_turn_L60_swing_side": [(HEAD, (0, 0, 1), 60)] + [(b, (0, 1, 0), SW) for b in SWING]})
SHAPES = [k.name for k in (me.shape_keys.key_blocks if me.shape_keys else []) if k.name.startswith(PFX)]
rows = {}


def measure(name, B):
    bvh = BVHTree.FromPolygons([Vector(v) for v in B], [tuple(int(i) for i in t) for t in tris], all_triangles=True)
    tot, worst, per = 0, 0.0, []
    for ci, c in interior:
        cnt, cw = 0, 0.0
        for p in B[c]:
            loc, nrm, idx, dist = bvh.find_nearest(Vector(p))
            if loc is not None:
                s = float((Vector(p) - loc).dot(nrm)) * 1000
                if s > 0.05:
                    cnt += 1; cw = max(cw, s)
        if cnt:
            per.append({"component": ci, "vertices": int(len(c)), "outside": cnt, "max_mm": round(cw, 2), "centroid_rel_head_mm": [round(float(x) * 1000, 1) for x in (V0[c].mean(0) - head0)]})
        tot += cnt; worst = max(worst, cw)
    rows[name] = {"interior_vertices_outside": tot, "max_outside_mm": round(worst, 2), "components": sorted(per, key=lambda r: -r["outside"])[:8]}
    print("%-26s outside %5d max %6.2f mm" % (name, tot, worst), flush=True)


for name, ops in MOTION.items():
    reset()
    for b, ax, d in ops:
        rot(b, ax, d)
    measure(name, evaluate())
for s in SHAPES:
    reset(); me.shape_keys.key_blocks[s].value = 1.0; measure("shape_" + s, evaluate())
if SHAPES:
    big = max(SHAPES, key=lambda s: rows["shape_" + s]["interior_vertices_outside"])
    for name, ops in (("turn_tilt_down_L", MOTION["turn_tilt_down_L"]), ("nod_down40", MOTION["nod_down40"])) + ((("swing_side", MOTION["swing_side"]),) if SWING else ()):
        reset()
        for b, ax, d in ops:
            rot(b, ax, d)
        me.shape_keys.key_blocks[big].value = 1.0; measure(name + "+" + big, evaluate())
reset()
motion_rows = {k: v for k, v in rows.items() if not k.startswith("shape_") and "+" not in k}
verdict = {"motion_only_ok": all(v["interior_vertices_outside"] == 0 for v in motion_rows.values()), "motion_only_worst": max(((v["interior_vertices_outside"], k) for k, v in motion_rows.items()), default=(0, None)),
           "speech_rows_informational": {k: (v["interior_vertices_outside"], v["max_outside_mm"]) for k, v in rows.items() if k.startswith("shape_") or "+" in k}}
out = {"schema": "af-mouth-motion-check/1", "blend": spec.get("blend") or bpy.data.filepath, "body": body.name, "interior_components": len(interior), "skin_vertices": int(len(skin)), "swing_bones": SWING, "swing_deg": SW, "shapes": SHAPES, "rows": rows, "verdict": verdict}
json.dump(out, open(spec["out"], "w"), indent=1)
print("VERDICT motion_only_ok =", verdict["motion_only_ok"], "worst", verdict["motion_only_worst"]); print("WROTE", spec["out"])
