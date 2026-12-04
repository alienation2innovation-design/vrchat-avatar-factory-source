"""Eye rest fix -- a PARAMETERISED, geometry-minimal port of the Zyvrax c7_eye_rest bone half.

    blender -b --factory-startup --python eye_rest_fix.py -- --blend <src> --out <new.blend>
        [--rest-outward 0.0] [--shell Beeruz_Body] [--eye-left LeftEye] [--eye-right RightEye]
        [--expect-source-sha256 H] [--manifest manifests/<lineage>.json] [--label T]

WHAT IT CHANGES (and nothing else):
  * the two eye BONES: rest direction (yaw only, elevation kept) and head position (onto the eyeball centre);
  * the two eyeball OBJECTS' location, by the mirrored-mean translation (<= ~0.55 mm), so the pair is symmetric AND
    each pivot is on its own ball. The eyeball mesh DATA (local vertex coordinates), weights, UVs, materials and
    every other object/bone are frozen and proven so. The eyeballs are rigid 100 % to their own eye bone, so
    re-aiming the bone at the rest pose moves no vertex.
WHAT IT DELIBERATELY DOES NOT DO (c7 did): rescale LookUp/LookDown lid-margin shapes, rewrite manifest limits.
No descriptor-dependent fact is touched. REFUSES to save unless the frozen proof and the gate arithmetic pass.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
src = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve()
TARGET = float(A.get("rest-outward", "0.0"))
SHELL = A.get("shell", "Beeruz_Body")
EYE = {"Left": A.get("eye-left", "LeftEye"), "Right": A.get("eye-right", "RightEye")}
SIGN = {"Left": 1.0, "Right": -1.0}          # +X is character left on this rig family
MAX_REST, MAX_PIVOT_MM, MAX_MIRROR_MM, MAX_DELTA_DEG = 8.5, 0.1, 0.01, 0.01

if out == src or "prepared" in out.parts or "eye-fix" not in out.as_posix():
    raise SystemExit("REFUSED: output must be a NEW file under builds/_work/arm-v4-lanes/eye-fix/")
if out.exists():
    raise SystemExit(f"REFUSED: {out} exists (fresh run dirs only)")
sha_src = hashlib.sha256(src.read_bytes()).hexdigest()
if A.get("expect-source-sha256") and sha_src != A["expect-source-sha256"]:
    raise SystemExit(f"REFUSED: source sha {sha_src} != expected {A['expect-source-sha256']}")
out.parent.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
shell = bpy.data.objects[SHELL]
balls = {s: bpy.data.objects[n] for s, n in EYE.items()}


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def hs(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snapshot():
    snap = {"objects": {}, "images": {}, "actions": sorted(a.name for a in bpy.data.actions),
            "materials": sorted(m.name for m in bpy.data.materials),
            "collections": {c.name: sorted(o.name for o in c.objects) for c in bpy.data.collections}}
    for im in bpy.data.images:
        snap["images"][im.name] = {"filepath": im.filepath, "packed": bool(im.packed_file), "size": tuple(im.size)}
    for o in bpy.data.objects:
        e = {"type": o.type, "parent": o.parent.name if o.parent else None, "matrix_world": np.array(o.matrix_world),
             "matrix_parent_inverse": h(np.array(o.matrix_parent_inverse)),
             "custom_props": sorted(o.keys()), "vgroups": [g.name for g in o.vertex_groups],
             "modifiers": [(m.type, m.name, getattr(getattr(m, "object", None), "name", None)) for m in o.modifiers],
             "constraints": [c.type for c in o.constraints], "anim": bool(o.animation_data and o.animation_data.action),
             "drivers": len(o.animation_data.drivers) if o.animation_data else 0}
        if o.type == "MESH":
            me = o.data
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            e["co"] = h(co)
            e["nv"] = len(me.vertices)
            e["np"] = len(me.polygons)
            e["polys"] = hs(repr([tuple(p.vertices) for p in me.polygons]))
            e["mat_idx"] = h(np.array([p.material_index for p in me.polygons]))
            e["mats"] = [m.name if m else None for m in me.materials]
            e["uv"] = {}
            for uv in me.uv_layers:
                a = np.empty(len(uv.data) * 2)
                uv.data.foreach_get("uv", a)
                e["uv"][uv.name] = h(a)
            e["shape_keys"] = {}
            if me.shape_keys:
                for kb in me.shape_keys.key_blocks:
                    a = np.empty(len(kb.data) * 3)
                    kb.data.foreach_get("co", a)
                    e["shape_keys"][kb.name] = h(a) + ":%.6f:%.3f:%.3f" % (kb.value, kb.slider_min, kb.slider_max)
            dense = np.zeros((len(me.vertices), max(1, len(o.vertex_groups))))
            for v in me.vertices:
                for g in v.groups:
                    dense[v.index, g.group] = g.weight
            e["weights"] = h(dense)
        if o.type == "ARMATURE":
            e["pose_rest"] = all(np.allclose(np.array(pb.matrix_basis), np.eye(4)) for pb in o.pose.bones)
            e["pose_props"] = {pb.name: (sorted(pb.keys()), len(pb.constraints)) for pb in o.pose.bones}
            e["bones"] = {b.name: {"head": np.array(b.head_local), "tail": np.array(b.tail_local),
                                   "matrix": np.array(b.matrix_local), "parent": b.parent.name if b.parent else None,
                                   "deform": b.use_deform, "connect": b.use_connect,
                                   "inherit_rot": b.use_inherit_rotation, "inherit_scale": b.inherit_scale,
                                   "envelope": (b.envelope_distance, b.head_radius, b.tail_radius)}
                          for b in o.data.bones}
        snap["objects"][o.name] = e
    return snap


def evaluated_world():
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    res = {}
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(eo.matrix_world)
        res[o.name] = co @ mw[:3, :3].T + mw[:3, 3]
        eo.to_mesh_clear()
    return res


def centroid(obj):
    d = np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
    return Vector(d.mean(axis=0))


def outward(direction, sign):
    hz = Vector((direction.x, direction.y, 0.0)).normalized()
    return math.degrees(math.atan2(sign * hz.x, -hz.y))


def bone_state(side):
    b = arm.data.bones[side + "Eye"]
    head = arm.matrix_world @ Vector(b.head_local)
    tail = arm.matrix_world @ Vector(b.tail_local)
    return head, (tail - head).normalized(), (tail - head).length


def eye_metrics():
    m = {}
    for side in ("Left", "Right"):
        head, fwd, _ = bone_state(side)
        c = centroid(balls[side])
        m[side] = {"rest_outward_deg": outward(fwd, SIGN[side]),
                   "elevation_deg": math.degrees(math.asin(fwd.z)),
                   "pivot_off_centre_mm": (head - c).length * 1000.0,
                   "head": list(head), "forward": list(fwd), "centre": list(c)}
    a, b = Vector(m["Left"]["head"]), Vector(m["Right"]["head"])
    m["bone_head_mirror_mm"] = (a - Vector((-b.x, b.y, b.z))).length * 1000.0
    m["rest_outward_delta_deg"] = abs(m["Left"]["rest_outward_deg"] - m["Right"]["rest_outward_deg"])
    cl, cr = Vector(m["Left"]["centre"]), Vector(m["Right"]["centre"])
    m["eyeball_centre_mirror_mm"] = (cl - Vector((-cr.x, cr.y, cr.z))).length * 1000.0
    return m


before_snap = snapshot()
before_eval = evaluated_world()
before_metrics = eye_metrics()

# ---- targets: mirrored mean of the two measured centres ---------------------------------------------------------
cl, cr = Vector(before_metrics["Left"]["centre"]), Vector(before_metrics["Right"]["centre"])
tl = Vector(((cl.x - cr.x) * 0.5, (cl.y + cr.y) * 0.5, (cl.z + cr.z) * 0.5))
centres = {"Left": tl, "Right": Vector((-tl.x, tl.y, tl.z))}
shifts = {s: centres[s] - Vector(before_metrics[s]["centre"]) for s in ("Left", "Right")}

# ---- 1: eyeball objects, translate by the symmetrising shift (mesh data untouched) ------------------------------
for s, ob in balls.items():
    ob.matrix_world = Matrix.Translation(shifts[s]) @ ob.matrix_world
bpy.context.view_layer.update()

# ---- 2: eye bones -----------------------------------------------------------------------------------------------
bone_geom = {}
for s in ("Left", "Right"):
    head0, fwd0, length = bone_state(s)
    bone_geom[s] = (head0, fwd0, length)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
inv = arm.matrix_world.inverted()
bone_report = {}
for s in ("Left", "Right"):
    eb = arm.data.edit_bones[s + "Eye"]
    head0, fwd0, length = bone_geom[s]
    elev = math.asin(fwd0.z)
    yaw = math.radians(TARGET)
    new_dir = Vector((SIGN[s] * math.sin(yaw) * math.cos(elev), -math.cos(yaw) * math.cos(elev), math.sin(elev)))
    hw = centres[s]
    eb.head = inv @ hw
    eb.tail = inv @ (hw + new_dir * length)
    eb.align_roll(inv.to_3x3() @ Vector((0.0, 0.0, 1.0)))
    bone_report[s] = {"head_moved_mm": round((hw - head0).length * 1000, 4), "length_mm": round(length * 1000, 4),
                      "roll_rad": eb.roll}
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.view_layer.update()

after_snap = snapshot()
after_eval = evaluated_world()
after_metrics = eye_metrics()

# ---- frozen-set proof ------------------------------------------------------------------------------------------
problems, notes = [], {}
eye_objs = {ob.name for ob in balls.values()}
eye_bones = {s + "Eye" for s in ("Left", "Right")}
for name, b in before_snap["objects"].items():
    a = after_snap["objects"].get(name)
    if a is None:
        problems.append(f"object {name} disappeared")
        continue
    for k, v in b.items():
        if k in ("matrix_world", "bones"):
            continue
        if a[k] != v:
            problems.append(f"{name}.{k} changed")
    if name in eye_objs:
        d = np.array(a["matrix_world"]) - np.array(b["matrix_world"])
        side = "Left" if name == EYE["Left"] else "Right"
        exp = np.zeros((4, 4))
        exp[:3, 3] = np.array(shifts[side])
        if np.abs(d - exp).max() > 1e-6:
            problems.append(f"{name}.matrix_world changed by more than the intended translation")
    elif np.abs(np.array(a["matrix_world"]) - np.array(b["matrix_world"])).max() != 0.0:
        problems.append(f"{name}.matrix_world changed")
    if "bones" in b:
        bone_diff = {}
        for bn, bb in b["bones"].items():
            ab = a["bones"].get(bn)
            if ab is None:
                problems.append(f"bone {bn} vanished")
                continue
            mx = max(float(np.abs(np.array(ab[k]) - np.array(bb[k])).max()) for k in ("head", "tail", "matrix"))
            nonnum = [k for k in bb if k not in ("head", "tail", "matrix") and ab[k] != bb[k]]
            bone_diff[bn] = mx
            if nonnum:
                problems.append(f"bone {bn} non-numeric props changed {nonnum}")
            if bn not in eye_bones and mx != 0.0:
                problems.append(f"bone {bn} moved by {mx:.3e} (edit-mode round trip)")
        if set(a["bones"]) != set(b["bones"]):
            problems.append("bone set changed")
        notes["eye_bones_max_abs_diff_m"] = {k: v for k, v in bone_diff.items() if k in eye_bones}
        notes["non_eye_bones_compared"] = len([k for k in bone_diff if k not in eye_bones])
        notes["non_eye_bones_max_abs_diff_m"] = max([v for k, v in bone_diff.items() if k not in eye_bones] or [0.0])
for k in ("images", "actions", "materials", "collections"):
    if before_snap[k] != after_snap[k]:
        problems.append(f"{k} changed")
if set(before_snap["objects"]) != set(after_snap["objects"]):
    problems.append("object set changed")

# evaluated rest surface: everything but the eyeballs unchanged; eyeballs moved by exactly the shift
eval_report = {}
for name, pts in before_eval.items():
    d = after_eval[name] - pts
    if name in eye_objs:
        side = "Left" if name == EYE["Left"] else "Right"
        resid = float(np.abs(d - np.array(shifts[side])).max() * 1000)
        eval_report[name] = {"moved_uniformly_mm": round(float(shifts[side].length * 1000), 4),
                             "residual_vs_rigid_shift_mm": round(resid, 6)}
        if resid > 5e-4:
            problems.append(f"{name} evaluated rest is not the rigid shift (residual {resid:.4g} mm)")
    else:
        mx = float(np.abs(d).max() * 1000)
        eval_report[name] = {"max_delta_mm": round(mx, 6)}
        if mx > 5e-4:
            problems.append(f"{name} evaluated rest surface moved {mx:.4g} mm")
if not after_snap["objects"][arm.name]["pose_rest"]:
    problems.append("armature is not at rest pose")

# ---- gate arithmetic (same reductions as factory/motion/sweep.analyse_eye_survey) ------------------------------
gates = {
    "eye_rest_divergence": max(after_metrics[s]["rest_outward_deg"] for s in ("Left", "Right")),
    "eye_pivot_on_centre": max(after_metrics[s]["pivot_off_centre_mm"] for s in ("Left", "Right")),
    "bone_head_mirror_mm": after_metrics["bone_head_mirror_mm"],
    "rest_outward_delta_deg": after_metrics["rest_outward_delta_deg"],
}
if gates["eye_rest_divergence"] > MAX_REST:
    problems.append("rest divergence over limit")
if gates["eye_pivot_on_centre"] > MAX_PIVOT_MM:
    problems.append("pivot off centre over limit")
if gates["bone_head_mirror_mm"] > MAX_MIRROR_MM or gates["rest_outward_delta_deg"] > MAX_DELTA_DEG:
    problems.append("eye symmetry over limit")

manifest_note = None
if A.get("manifest"):
    mf = json.loads(Path(A["manifest"]).read_text(encoding="utf-8"))
    manifest_note = {"path": A["manifest"], "eye_look": (mf.get("descriptor") or {}).get("eye_look"),
                     "read_only": True}

report = {"schema": "af-eye-rest-fix/1", "label": A.get("label", "eye-rest-fix"),
          "source": {"path": str(src), "sha256": sha_src}, "output": {"path": str(out)},
          "target_rest_outward_deg": TARGET, "params": {"shell": SHELL, "eyes": EYE},
          "before": before_metrics, "after": after_metrics, "gates_after": gates, "bones": bone_report,
          "eyeball_object_shift_mm": {s: round(float(v.length * 1000), 4) for s, v in shifts.items()},
          "eyeball_shift_vec_m": {s: [float(c) for c in v] for s, v in shifts.items()},
          "frozen": ["every mesh's local vertex coordinates incl. both eyeballs (hash-identical)",
                     "polygons, UVs, material indices",
                     "every shape key (names, coordinates, values, slider range)",
                     "all vertex-group weights on every mesh",
                     "modifiers, constraints, animation/driver counts, images, materials, collections",
                     "every armature bone except LeftEye/RightEye (head/tail/matrix bit-identical)",
                     "evaluated rest surface of every mesh except the two eyeballs (<5e-4 mm)",
                     "object transforms of everything except the two eyeball objects (translation only)"],
          "notes": notes, "evaluated_rest": eval_report, "manifest": manifest_note,
          "not_done": ["LookUp/LookDown/EyeLidFollow* lid-shape rescale (descriptor-dependent; not needed by a geometry gate)",
                       "manifest eye_look limits (unchanged; V1 ships eye look disabled)",
                       "eyeball mesh rotation (painted pupils measured near straight ahead; the bone was the mis-aimed part)"],
          "problems": problems}
rp = Path(str(out) + ".report.json")
if problems:
    out.with_name(out.name + ".REFUSED.report.json").write_text(
        json.dumps(report, indent=1, default=float), encoding="utf-8", newline="\n")
    raise SystemExit("REFUSED: " + "; ".join(problems))
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=False)
report["output"]["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
with open(rp, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(json.dumps(report, indent=1, default=float))
print("EYE-REST-FIX-OK", json.dumps({"gates_after": gates, "sha256": report["output"]["sha256"]}))
