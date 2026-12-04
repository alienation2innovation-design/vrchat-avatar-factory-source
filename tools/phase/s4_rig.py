"""supersedes: blender_scripts/authoring/lb_rig/g1_armature.py + g2_weights.py (they need the old LB shell attributes this body lacks; the g2 PATTERN is reused here: ARMATURE_AUTO baseline on the isolated body, gated by anatomy region, orphans rescued, influence limit, normalise, then authored overrides).  weights=\"heat_gated\" is the G2 path; the default \"computed\" is the overnight fallback kept for comparison.

S4 (Blender writer): the Humanoid rig on the real body.  Opens the candidate .blend, builds the armature from the measured joints (tools/phase/s4_joints.py output), binds the body with automatic weights, parents the face
objects rigidly to the Head bone, writes a NEW versioned .blend (never the input), and reports the S4 gates: <= 4 influences per vertex, 0 unweighted vertices, bone count.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s4_rig.py -- spec.json
spec = {blend, joints, out_blend, report}
"""
import json
import os
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
J = json.load(open(spec["joints"]))
jt = {k: mathutils.Vector(v) for k, v in J["joints"].items()}
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
face_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name != body.name and not o.name.startswith("BAKE")] if True else []
HEAD_ANCHOR = bpy.data.objects.get("Head_Anchor")
print("PROGRESS objects", [o.name for o in bpy.data.objects], flush=True)

arm_d = bpy.data.armatures.new("Armature")
arm = bpy.data.objects.new("Armature", arm_d)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_d.edit_bones
bones = {}


def add(name, head, tail, parent=None, connect=False):
    b = eb.new(name)
    b.head, b.tail = mathutils.Vector(head), mathutils.Vector(tail)
    if (b.tail - b.head).length < 1e-4:
        b.tail = b.head + mathutils.Vector((0, 0, 0.01))
    if parent:
        b.parent = eb[parent]
    bones[name] = b
    return b


add("Hips", jt["Hips"], jt["Spine"])
add("Spine", jt["Spine"], jt["Chest"], "Hips")
add("Chest", jt["Chest"], jt["UpperChest"], "Spine")
add("UpperChest", jt["UpperChest"], jt["Neck"], "Chest")
add("Neck", jt["Neck"], jt["Head"], "UpperChest")
add("Head", jt["Head"], jt["HeadTop"], "Neck")
for side in ("Left", "Right"):
    add(f"{side}Shoulder", jt[f"{side}Shoulder"], jt[f"{side}UpperArm"], "UpperChest")
    add(f"{side}UpperArm", jt[f"{side}UpperArm"], jt[f"{side}LowerArm"], f"{side}Shoulder")
    add(f"{side}LowerArm", jt[f"{side}LowerArm"], jt[f"{side}Hand"], f"{side}UpperArm")
    ch = J["fingers"][side]
    mid_mcp = mathutils.Vector(ch["Middle"][0])
    add(f"{side}Hand", jt[f"{side}Hand"], mid_mcp, f"{side}LowerArm")
    for slot, pts in ch.items():
        for i, seg in enumerate(("Proximal", "Intermediate", "Distal")):
            add(f"{side}{slot}{seg}", pts[i], pts[i + 1], f"{side}{slot}{('Proximal', 'Intermediate')[i - 1]}" if i else f"{side}Hand")
    if spec.get("finger_roll", True):                                 # Z3: every digit bone's Z axis points to the palm side, so local X is the flexion axis for all three segments (the certify curl driver needs a local flexion axis)
        v_i, v_l, v_m = (mathutils.Vector(ch[k][0]) for k in ("Index", "Little", "Middle"))
        palm_n = (v_l - v_i).cross(v_m - jt[f"{side}Hand"]).normalized()
        toward_body = -1.0 if side == "Left" else 1.0                  # hanging arms: the palms face the body
        if palm_n.x * toward_body < 0:
            palm_n = -palm_n
        for slot in ch:
            for seg in ("Proximal", "Intermediate", "Distal"):
                bones[f"{side}{slot}{seg}"].align_roll(palm_n)
    add(f"{side}UpperLeg", jt[f"{side}UpperLeg"], jt[f"{side}LowerLeg"], "Hips")
    add(f"{side}LowerLeg", jt[f"{side}LowerLeg"], jt[f"{side}Foot"], f"{side}UpperLeg")
    add(f"{side}Foot", jt[f"{side}Foot"], jt[f"{side}Toes"], f"{side}LowerLeg")
    add(f"{side}Toes", jt[f"{side}Toes"], jt[f"{side}ToeTip"], f"{side}Foot")
    e = J["ears"][side]
    add(f"{side}Ear1", e[0], e[1], "Head")
    add(f"{side}Ear2", e[1], e[2], f"{side}Ear1")
tl = J["tail"]
for i in range(len(tl) - 1):
    add(f"Tail{i + 1}", tl[i], tl[i + 1], "Hips" if i == 0 else f"Tail{i}")
bpy.ops.object.mode_set(mode="OBJECT")
print("PROGRESS armature", len(arm_d.bones), flush=True)

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from tools.phase import s4_weights as SW  # noqa: E402

me = body.data
vgn = {g.index: g.name for g in body.vertex_groups}
mw_body = body.matrix_world
V = np.array([tuple(mw_body @ v.co) for v in me.vertices])
F = np.array([tuple(p.vertices) for p in me.polygons], dtype=np.int64)
pov = [set(vgn[g.group][5:] for g in v.groups if vgn[g.group].startswith("PART_") and g.weight > 0.5) for v in me.vertices]
bone_ends = {b.name: (np.array(arm.matrix_world @ b.head_local), np.array(arm.matrix_world @ b.tail_local)) for b in arm_d.bones}
mode = spec.get("weights", "computed")
heat_report = {}
if mode == "heat_gated":
    part_groups = [(g.name, [v.index for v in me.vertices if any(x.group == g.index and x.weight > 0.5 for x in v.groups)]) for g in body.vertex_groups if g.name.startswith("PART_")]
    for g in list(body.vertex_groups):
        body.vertex_groups.remove(g)
    face_objs = []
    for o in list(bpy.data.objects):                                  # ISOLATE: only the armature and the body take part (no face objects, garments, eyeballs)
        if o not in (arm, body):
            bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    bnames = [b.name for b in arm_d.bones]
    gi = {g.name: g.index for g in body.vertex_groups}
    M = np.zeros((len(V), len(bnames)))
    for v in me.vertices:
        for x in v.groups:
            n = body.vertex_groups[x.group].name
            if n in bnames:
                M[v.index, bnames.index(n)] = x.weight
    heat_report["baseline_weighted_vertices"] = int((M.sum(axis=1) > 1e-9).sum())
    heat_report["baseline_bones_with_weights"] = int((M.sum(axis=0) > 1e-9).sum())
    # region gate (g2 pattern): a bone only influences the parts it belongs to; orphans go whole to the nearest permitted bone
    gated = M.copy()
    for i in range(len(V)):
        allowed = {b for p in pov[i] for b in SW.allowed_bones(p)}
        if not allowed:
            continue
        for k, bn in enumerate(bnames):
            if bn not in allowed:
                gated[i, k] = 0.0
    orphans = np.flatnonzero(gated.sum(axis=1) < 1e-9)
    heat_report["orphans_rescued"] = int(len(orphans))
    for i in orphans:
        allowed = [k for k, bn in enumerate(bnames) if any(bn in SW.allowed_bones(p) for p in pov[i])] or list(range(len(bnames)))
        d = [SW.seg_dist(V[i:i + 1], *bone_ends[bnames[k]])[0] for k in allowed]
        gated[i, allowed[int(np.argmin(d))]] = 1.0
    if spec.get("gated_npz"):                                          # Y1: the region-gated heat baseline, for host-side weight design and tests
        np.savez(spec["gated_npz"], gated=gated, names=np.array(bnames))
    arm_v2 = spec.get("arm_v2")
    if arm_v2 is not None:                                            # Y1/Y1b: anatomy-built arm weights (geodesic armpit mask, clavicle, deltoid, tight bands); no smoothing pass, no port
        from tools.phase import arm_weights_v2 as AW  # noqa: E402
        gated, aw_rep = AW.apply(V, F, pov, bnames, bone_ends, gated, **(arm_v2 if isinstance(arm_v2, dict) else {}))
        heat_report["arm_v2"] = aw_rep
    hand_v2 = spec.get("hand_v2")
    if hand_v2 is not None:                                           # Z2: digit + palm weights authored from the finger chains (one owner digit per vertex), wrist band to the forearm
        from tools.phase import hand_weights as HW  # noqa: E402
        gated, hw_rep = HW.apply(V, F, pov, bnames, bone_ends, gated, **(hand_v2 if isinstance(hand_v2, dict) else {}))
        heat_report["hand_v2"] = hw_rep
    # authored overrides: the deltoid / pec / trapezius around each shoulder joint follow the humerus with a smooth radial falloff (heat leaves the shoulder cap on the clavicle bone, which never rotates)
    port = np.load(spec["port_npz"]) if spec.get("port_npz") else None
    for side in (() if (port is not None or arm_v2 is not None) else ("Left", "Right")):
        sj = bone_ends[side + "UpperArm"][0]
        ua, sh = bnames.index(side + "UpperArm"), bnames.index(side + "Shoulder")
        for i in range(len(V)):
            r = np.linalg.norm(V[i] - sj)
            if r < 0.11 and gated[i, sh] > 0 and (pov[i] & {"neck-shoulders", "torso", "upper-arms"}) and np.sign(V[i, 0]) == (1 if side == "Left" else -1):
                f = 1.0 - min(1.0, max(0.0, (r - 0.03) / 0.08))
                f = f * f * (3 - 2 * f) * 0.75
                moved = gated[i, sh] * f
                gated[i, sh] -= moved
                gated[i, ua] += moved
    if port is not None and arm_v2 is None:                           # A0: arm/shoulder weights ported from the worn candidate along limb coordinates, blended by the port factor
        pn = [str(x) for x in port["names"]]
        col = [(pn.index(b) if b in pn else -1) for b in bnames]
        for k, vid in enumerate(port["ids"]):
            row = np.array([port["rows"][k][c] if c >= 0 else 0.0 for c in col])
            if row.sum() < 1e-9:
                continue
            row = row / row.sum()
            f = float(port["factor"][k])
            gated[vid] = (1 - f) * gated[vid] / max(gated[vid].sum(), 1e-12) + f * row
        # smooth the blended rows over the mesh around the port so no seam remains (neighbour average, 8 iterations, only vertices the port touched or neighbours of them)
        import collections
        nb = collections.defaultdict(set)
        for tri in F:
            for a in tri:
                nb[int(a)].update(int(b) for b in tri if b != a)
        act = set(int(v) for v in port["ids"])
        for v in list(act):
            act |= nb[v]
        for _ in range(int(spec.get("port_smooth_iters", 8))):
            new = gated.copy()
            for v in act:
                nbr = list(nb[v])
                if not nbr:                                    # a loose vertex has no neighbours: leave its row untouched
                    continue
                new[v] = 0.5 * gated[v] + 0.5 * gated[nbr].mean(axis=0)
            gated = new
        heat_report["ported_vertices"] = int(len(port["ids"]))
    heat_report["overrides"] = "shoulder cap follows the humerus (smoothstep 30-110 mm from the shoulder joint, max 0.75)"
    for g in list(body.vertex_groups):
        body.vertex_groups.remove(g)
    for bn in bnames:
        body.vertex_groups.new(name=bn)
    top = np.argsort(-gated, axis=1)[:, :4]
    tw = np.take_along_axis(gated, top, axis=1)
    tw /= np.maximum(tw.sum(axis=1, keepdims=True), 1e-12)
    for k in range(4):
        for ci in np.unique(top[:, k]):
            sel = np.flatnonzero((top[:, k] == ci) & (tw[:, k] > 1e-5))
            for wv in np.unique(np.round(tw[sel, k], 3)):
                vs = sel[np.round(tw[sel, k], 3) == wv]
                body.vertex_groups[bnames[ci]].add([int(x) for x in vs], float(wv), "REPLACE")
    body.parent = arm
    if not any(m.type == "ARMATURE" for m in body.modifiers):
        mod = body.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
    method = "ARMATURE_AUTO baseline on the isolated body + region gate + authored shoulder override"
else:
    idx, w, names = SW.compute(V, F, pov, bone_ends, power=float(spec.get("power", 3.0)), smooth_iters=int(spec.get("smooth_iters", 25)))
    for g in list(body.vertex_groups):
        body.vertex_groups.remove(g)
    for n in names:
        body.vertex_groups.new(name=n)
    for k in range(idx.shape[1]):
        for ci in np.unique(idx[:, k]):
            sel = np.flatnonzero((idx[:, k] == ci) & (w[:, k] > 1e-5))
            for wv in np.unique(np.round(w[sel, k], 3)):
                vs = sel[np.round(w[sel, k], 3) == wv]
                body.vertex_groups[names[ci]].add([int(x) for x in vs], float(wv), "REPLACE")
    body.parent = arm
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    method = "computed inverse-distance, part-restricted, smoothed (s4_weights.py)"
print("PROGRESS weighted", method, heat_report, flush=True)

# face objects ride the Head bone rigidly
bpy.ops.object.select_all(action="DESELECT")
for o in face_objs:
    if o.parent is not None and o.parent.type == "ARMATURE":
        continue
    mw = o.matrix_world.copy()
    o.parent = arm
    o.parent_type = "BONE"
    o.parent_bone = "Head"
    o.matrix_world = mw

# gates: influences <= 4, unweighted == 0, every group is a bone
bone_names = set(b.name for b in arm_d.bones)
bad = unw2 = foreign = 0
for v in me.vertices:
    gs = [g for g in v.groups if g.weight > 1e-6]
    if len(gs) > 4:
        bad += 1
    if not gs:
        unw2 += 1
foreign = sum(1 for g in body.vertex_groups if g.name not in bone_names)
rep = {"bones": len(arm_d.bones), "method": method, "vertices": len(me.vertices), "face_objects": [o.name for o in face_objs], "gate_max_4_influences_violations": bad, "gate_unweighted": unw2,
       "non_bone_groups": foreign, "heat": heat_report}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("RIGGED", json.dumps(rep), flush=True)
