"""v2 review checkpoint: baseline vs CANDIDATE-A, authored hinge poses + Unity replay poses, with explicit
REMAINING-DEFECT overlays. (v1 = review_pair_checkpoint.py, untouched.)

    launch.py review_pair_checkpoint_v2.py --blend <baseline> --cand <candA> --loc-base <json> --loc-cand <json>         --transforms <motion-probe-report-pose-transforms.json> --out <NEW review_v2.blend>

Frames: 1 neutral; authored hinge Left-only / Right-only / BOTH at 30,60,90,105,120; then Unity replay
angle.elbow_30/60/90/120 (both arms), mapped exactly as intersections/localize.py does.
Defect overlays (hidden collections, per model, visible only on their pose frames):
  crossings (recorded new-vs-neutral face pairs, BVH re-confirmed), outer-elbow-vs-Hips pairs,
  compressed fold (body arm faces, posed/rest area < 0.5, severe < 0.25), shoulder/armpit strain
  (faces within 100 mm of the shoulder joint that move > 2 mm although no shoulder/upper-arm bone rotates).
The last two metrics are DEFINED HERE (documented in the scene), not taken from an earlier lane.
Review aid only: not an approval, not a runtime certificate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from blender_scripts.qa import arm_deformation_board as B  # noqa: E402

BASE_PREFIX, CAND_PREFIX = "BASE_", "CANDA_"
COL_BASE, COL_CAND = "BASELINE_bfaf584b", "CANDIDATE_A_unapproved"
DEGS = (30, 60, 90, 105, 120)
SIDES = ("Left", "Right")
UDEGS = (30, 60, 90, 120)
# frame map: 1 neutral; authored Left-only, Right-only, BOTH; then Unity replay (both arms)
FRAMES = [("neutral", None, 0)]
FRAMES += [("L%d" % d, "Left", d) for d in DEGS]
FRAMES += [("R%d" % d, "Right", d) for d in DEGS]
FRAMES += [("BOTH%d" % d, "Both", d) for d in DEGS]
FRAMES += [("UNITYrest", "Unity", 0)] + [("UNITY%d" % d, "Unity", d) for d in UDEGS]
FRAME_OF = {(s, d): i + 1 for i, (_, s, d) in enumerate(FRAMES) if s}
TEXTURE_FALLBACKS = [
    REPO / "builds/_work/lord-z-replay-r1/arm-v4-test-20260929/prepared/textures",
    REPO / "builds/_work/lord-z-replay-r1/codex-arm-chain-20260929/v4/candidate",
]
ATOL_DEG = 0.05


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:]
    return {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def strip_lib_suffix(n):
    return n


# ------------------------------------------------------------------ textures
def fix_and_pack_images(report):
    out = []
    for img in bpy.data.images:
        if img.source != "FILE" or img.type == "RENDER_RESULT":
            continue
        if not img.users:
            continue
        p = Path(bpy.path.abspath(img.filepath)) if img.filepath else None
        if not img.packed_file and (p is None or not p.is_file()):
            base = Path(img.filepath.replace("\\", "/")).name
            hit = next((d / base for d in TEXTURE_FALLBACKS if (d / base).is_file()), None)
            if hit is None:
                raise SystemExit("REFUSED: texture %s (%s) cannot be found anywhere" % (img.name, img.filepath))
            img.filepath = str(hit)
            img.reload()
            out.append({"image": img.name, "relinked_to": hit.as_posix()})
        if not img.packed_file:
            img.reload()
            if img.size[0] == 0:
                raise SystemExit("REFUSED: texture %s did not load (size 0)" % img.name)
            img.pack()
        if img.size[0] == 0:
            raise SystemExit("REFUSED: texture %s size 0 after pack" % img.name)
    report["textures_relinked"] = out
    report["images_packed"] = sorted(i.name for i in bpy.data.images if i.packed_file and i.users)


def mat_image_names(m):
    if not m.use_nodes or not m.node_tree:
        return []
    return sorted({Path(n.image.filepath.replace("\\", "/")).name if n.image.filepath else n.image.name
                   for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})


# ------------------------------------------------------------------ helpers
def find_layer_col(lc, name):
    if lc.name == name:
        return lc
    for c in lc.children:
        r = find_layer_col(c, name)
        if r:
            return r
    return None


def set_pose(arm, names_axes, side_deg):
    """side_deg: {side: deg}. Identity everywhere, then the authored hinge rotation about the flex axis."""
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    for side, deg in side_deg.items():
        names, axes = names_axes[side]
        rest_m = arm.data.bones[names["lower"]].matrix_local.to_3x3()
        local = rest_m.inverted() @ Vector(axes["flex_axis"])
        pb = arm.pose.bones[names["lower"]]
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local.normalized(), math.radians(deg))
    bpy.context.view_layer.update()


def fcurves(action):
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def constant(id_):
    ad = getattr(id_, "animation_data", None)
    if ad and ad.action:
        for fc in fcurves(ad.action):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def interior_angle(arm, names):
    Aw = arm.matrix_world
    pb = arm.pose.bones
    sh = np.array(Aw @ pb[names["upper"]].head)
    el = np.array(Aw @ pb[names["lower"]].head)
    wr = np.array(Aw @ pb[names["hand"]].head)
    u, f = sh - el, wr - el
    return math.degrees(math.acos(float(np.clip(u @ f / np.linalg.norm(u) / np.linalg.norm(f), -1, 1))))


def main():
    A = _args()
    base_path, cand_path = Path(A["blend"]).resolve(), Path(A["cand"]).resolve()
    out = Path(A["out"]).resolve()
    loc = {"BASE": Path(A["loc-base"]).resolve(), "CANDA": Path(A["loc-cand"]).resolve()}
    if out.exists():
        raise SystemExit("REFUSED: %s exists; a review checkpoint is never overwritten" % out)
    if out in (base_path, cand_path):
        raise SystemExit("REFUSED: output must be a new file")
    src_sha = {"BASE": sha(base_path), "CANDA": sha(cand_path)}
    locs = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in loc.items()}
    for k in locs:
        if locs[k]["blend"]["sha256"] != src_sha[k]:
            raise SystemExit("REFUSED: localization %s was computed on %s, not on %s" %
                             (loc[k].name, locs[k]["blend"]["sha256"][:12], src_sha[k][:12]))
    report = {"schema": "af-review-pair-checkpoint/2", "status": "REVIEW_AID_NOT_AN_APPROVAL",
              "baseline": {"path": base_path.as_posix(), "sha256": src_sha["BASE"],
                           "note": "prepared derivative 28fc7569 of the approved arm v4 bfaf584b; localization of the two "
                                   "gave identical pair counts"},
              "candidate_a": {"path": cand_path.as_posix(), "sha256": src_sha["CANDA"],
                              "status": "NOT APPROVED, NOT RUNTIME-CERTIFIED"},
              "localization": {k: {"path": loc[k].as_posix(), "sha256": sha(loc[k])} for k in loc},
              "refusals": []}

    # ---------------- baseline file is the scene ----------------
    bpy.ops.wm.open_mainfile(filepath=str(base_path), load_ui=False)
    scene = bpy.context.scene
    base_objs = list(bpy.data.objects)
    base_mats = {m.name: m for m in bpy.data.materials}
    base_imgs = set(bpy.data.images)
    base_arm = next(o for o in base_objs if o.type == "ARMATURE")
    for o in base_objs:
        o.name = BASE_PREFIX + o.name
        if o.data is not None and o.type in ("MESH", "ARMATURE"):
            o.data.name = BASE_PREFIX + o.data.name

    # ---------------- candidate objects, appended (not linked) ----------------
    pre_objs = set(bpy.data.objects)
    pre_mats = set(bpy.data.materials)
    with bpy.data.libraries.load(str(cand_path), link=False) as (df, dt):
        dt.objects = list(df.objects)
        dt.materials = list(df.materials)
        orig_mat_names = list(df.materials)
    ref_to_orig = {m: n for m, n in zip(dt.materials, orig_mat_names) if m is not None}
    cand_objs = [o for o in bpy.data.objects if o not in pre_objs]
    cand_arm = next(o for o in cand_objs if o.type == "ARMATURE")
    if len(cand_objs) != len(base_objs):
        raise SystemExit("REFUSED: candidate holds %d objects, baseline %d" % (len(cand_objs), len(base_objs)))

    # share ONE material set: candidate slots -> the baseline's material of the same source name
    mat_report = []
    for ref, orig in ref_to_orig.items():
        b = base_mats.get(orig)
        if b is None:
            raise SystemExit("REFUSED: candidate material %r has no baseline counterpart" % orig)
        bi, ci = mat_image_names(b), mat_image_names(ref)
        # baseline may hold .002/.005 image copies of the same file: compare by file basename
        same = bi == ci
        mat_report.append({"material": orig, "baseline_images": bi, "candidate_images": ci, "same_image_files": same})
        if not same:
            report["refusals"].append("material %s differs in texture files" % orig)
    report["materials"] = mat_report
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % report["refusals"])
    for o in cand_objs:
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            if slot.material is not None:
                slot.material = base_mats[ref_to_orig.get(slot.material, slot.material.name)]
    for ref in ref_to_orig:
        bpy.data.materials.remove(ref)
    for img in list(bpy.data.images):
        if img not in base_imgs and img.users == 0:
            bpy.data.images.remove(img)
    for o in cand_objs:
        o.name = CAND_PREFIX + o.name
        if o.data is not None and o.type in ("MESH", "ARMATURE"):
            o.data.name = CAND_PREFIX + o.data.name

    # ---------------- collections ----------------
    def make_col(name, objs):
        col = bpy.data.collections.new(name)
        scene.collection.children.link(col)
        for o in objs:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
        return col

    colB = make_col(COL_BASE, base_objs)
    colC = make_col(COL_CAND, cand_objs)
    colB["af_status"] = "APPROVED arm v4 bfaf584b (prepared derivative 28fc7569)"
    colC["af_status"] = "NOT APPROVED, NOT RUNTIME-CERTIFIED (candidate A, weights-only elbow fit, 6eac2ee9)"

    fix_and_pack_images(report)

    # ---------------- side by side (offset applied AFTER keying: Unity mapping is fitted at the origin) ----------------
    bpy.context.view_layer.update()
    body_b = bpy.data.objects[BASE_PREFIX + "Beeruz_Body"]
    xs = [(body_b.matrix_world @ v.co).x for v in body_b.data.vertices]
    width = max(xs) - min(xs)
    offset = float(math.ceil((width + 0.35) * 20) / 20.0)
    report["offset_x_m"] = offset
    report["body_width_m"] = round(width, 4)
    OFFV = {"BASE": np.zeros(3), "CANDA": np.array([offset, 0.0, 0.0])}

    # ---------------- poses ----------------
    models = {"BASE": base_arm, "CANDA": cand_arm}
    na = {}
    for k, arm in models.items():
        na[k] = {}
        for s in SIDES:
            names = B._bone_names(arm, s)
            axes = B._derive_axes(arm, s, names)
            na[k][s] = (names, axes)
    ax_diff = max(float(np.abs(np.array(na["BASE"][s][1]["flex_axis"]) - np.array(na["CANDA"][s][1]["flex_axis"])).max())
                  for s in SIDES)
    head_diff = max(float((Vector(base_arm.data.bones[b.name].head_local) - Vector(b.head_local)).length)
                    for b in cand_arm.data.bones if b.name in base_arm.data.bones)
    report["flex_axis_max_abs_diff_between_models"] = ax_diff
    report["rest_bone_head_max_diff_m"] = head_diff
    if ax_diff > 1e-6 or head_diff > 1e-6:
        raise SystemExit("REFUSED: the two rigs are not identical at rest (axis %.2e, heads %.2e)" % (ax_diff, head_diff))

    # Unity replay mapping, exactly as intersections/localize.py::pose_unity
    from blender_scripts.qa import unity_pose_replay as R
    tpath = Path(A["transforms"]).resolve()
    tdoc = json.loads(tpath.read_text(encoding="utf-8"))
    report["unity_transforms"] = {"path": tpath.as_posix(), "sha256": sha(tpath)}
    if locs["CANDA"]["replay"]["transforms"]["sha256"] != report["unity_transforms"]["sha256"]:
        raise SystemExit("REFUSED: the localization was computed from a different Unity pose dump")
    rows_by = {}
    for p in tdoc["poses"]:
        lab = p.get("sweep") or p.get("source")
        rows_by[lab] = np.asarray(p["transforms"], dtype=np.float64)
    unames = [b["name"] for b in tdoc["bones"]]
    uidx = {n: i for i, n in enumerate(unames)}
    unity_ctx = {}
    for k, arm in models.items():
        Aw = np.array(arm.matrix_world)
        assert abs(Aw[0, 3]) < 1e-9, "armature must sit at the origin while the Unity mapping is fitted"
        present = [i for i, n in enumerate(unames) if n in arm.data.bones]

        def bone_w(n, arm=arm, Aw=Aw):
            return (Aw @ np.append(np.array(arm.data.bones[n].head_local), 1.0))[:3]
        b_rest = np.array([bone_w(unames[i]) for i in present])
        P, scl, t, res = R.fit_mapping(rows_by["rest"][present, :3], b_rest)
        if res.max() > 10.0:
            raise SystemExit("REFUSED: Unity rest mapping residual %.4f mm" % res.max())
        rest_rot = {unames[i]: R.quat_to_mat(rows_by["rest"][i, 3:]) for i in present}
        b_rest_rot = {unames[i]: Aw[:3, :3] @ np.array(arm.data.bones[unames[i]].matrix_local)[:3, :3] for i in present}
        order = []

        def visit(b, order=order):
            order.append(b.name)
            for c in b.children:
                visit(c)
        for b in arm.data.bones:
            if b.parent is None:
                visit(b)
        unity_ctx[k] = dict(P=P, scl=scl, t=t, rest_rot=rest_rot, b_rest_rot=b_rest_rot, order=order, Ainv=np.linalg.inv(Aw),
                            present=present, res=float(res.max()))
    report["unity_mapping_rest_residual_mm_max"] = {k: round(v["res"], 4) for k, v in unity_ctx.items()}

    def pose_unity(k, label):
        arm, cx = models[k], unity_ctx[k]
        rows = rows_by[label]
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in cx["order"]:
            i = uidx.get(name)
            if i is None or name not in arm.pose.bones:
                continue
            D = cx["P"] @ (R.quat_to_mat(rows[i, 3:]) @ cx["rest_rot"][name].T) @ cx["P"].T
            Rw = D @ cx["b_rest_rot"][name]
            Rw = Rw / np.linalg.norm(Rw, axis=0)
            Wm = np.eye(4)
            Wm[:3, :3] = Rw
            Wm[:3, 3] = cx["scl"] * (cx["P"] @ rows[i, :3]) + cx["t"]
            arm.pose.bones[name].matrix = Matrix((cx["Ainv"] @ Wm).tolist())
            bpy.context.view_layer.update()
        heads = np.array([np.array(arm.matrix_world @ arm.pose.bones[unames[i]].head) for i in cx["present"]])
        want = np.array([cx["scl"] * (cx["P"] @ rows[i, :3]) + cx["t"] for i in cx["present"]])
        return float((np.linalg.norm(heads - want, axis=1) * 1000).max())

    for k, arm in models.items():
        if arm.animation_data is None:
            arm.animation_data_create()
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
    unity_resid = {}
    for fi, (label, side, deg) in enumerate(FRAMES, start=1):
        for k, arm in models.items():
            if side == "Unity":
                unity_resid["%s:%d" % (k, deg)] = round(pose_unity(k, "angle.elbow_%d" % deg if deg else "unity.rest"), 4)
            else:
                sd = {} if side is None else ({"Left": deg, "Right": deg} if side == "Both" else {side: deg})
                set_pose(arm, na[k], sd)
            for pb in arm.pose.bones:
                pb.keyframe_insert("location", frame=fi)
                pb.keyframe_insert("rotation_quaternion", frame=fi)
                pb.keyframe_insert("scale", frame=fi)
        tag = {"Left": "LEFT", "Right": "RIGHT", "Both": "BOTH", "Unity": "UNITY replay both"}.get(side)
        if side == "Unity" and deg == 0:
            label = "UNITY rest (reference for the Unity poses)"
        scene.timeline_markers.new("%02d %s" % (fi, label if (side is None or (side == "Unity" and deg == 0)) else "%s %d deg" % (tag, deg)), frame=fi)
    for k, arm in models.items():
        arm.animation_data.action.name = "AF_review_poses_v2_" + k
        constant(arm)
    scene.frame_start, scene.frame_end = 1, len(FRAMES)
    report["unity_replay_head_residual_mm_max"] = unity_resid
    if max(unity_resid.values()) > 0.01:
        raise SystemExit("REFUSED: Unity replay heads off by %s mm" % max(unity_resid.values()))
    # which bones does the Unity 120 pose turn besides the two lower arms? (measured and reported)
    scene.frame_set(FRAME_OF[("Unity", 120)])
    bpy.context.view_layer.update()
    other_rot = {}
    for pb in base_arm.pose.bones:
        ang = math.degrees(pb.matrix_basis.to_quaternion().angle)
        if ang > 0.05 and pb.name not in ("LeftLowerArm", "RightLowerArm"):
            other_rot[pb.name] = round(ang, 3)
    report["unity_120_other_bones_rotated_deg"] = other_rot

    # now the side-by-side placement
    cand_arm.location.x += offset
    bpy.context.view_layer.update()

    # scrub verification against recorded interior angles
    worst_angle, worst_mm = 0.0, 0.0
    scrub = []
    rec_ang = lambda key: locs["CANDA"]["poses"][key]["interior_angle_deg_shoulder_elbow_wrist"]
    neutral_ang = {"Left": rec_ang("authored:flex30.Right")["Left"], "Right": rec_ang("authored:flex30.Left")["Right"]}
    for fi, (label, side, deg) in enumerate(FRAMES, start=1):
        scene.frame_set(fi)
        bpy.context.view_layer.update()
        row = {"frame": fi, "pose": label}
        for s in SIDES:
            if side == "Unity" and deg == 0:
                want = None
            elif side == "Unity":
                want = rec_ang("unity:angle.elbow_%d" % deg)[s]
            elif side is not None and (side == "Both" or side == s):
                want = neutral_ang[s] - deg
            else:
                want = neutral_ang[s]
            ang = {k: interior_angle(models[k], na[k][s][0]) for k in models}
            row["interior_angle_deg_" + s] = {k: round(v, 3) for k, v in ang.items()}
            row["recorded_or_expected_deg_" + s] = None if want is None else round(want, 3)
            for k in models:
                if want is not None:
                    worst_angle = max(worst_angle, abs(ang[k] - want))
        for b in models["BASE"].pose.bones:
            hb = np.array(models["BASE"].matrix_world @ b.head)
            hc = np.array(models["CANDA"].matrix_world @ models["CANDA"].pose.bones[b.name].head) - OFFV["CANDA"]
            worst_mm = max(worst_mm, float(np.linalg.norm(hb - hc)) * 1000)
        scrub.append(row)
    report["scrub"] = scrub
    report["scrub_angle_worst_deg_vs_recorded_localization"] = round(worst_angle, 4)
    report["scrub_worst_mm"] = round(worst_mm, 5)
    if worst_angle > ATOL_DEG:
        raise SystemExit("REFUSED: a scrubbed pose differs from the recorded/expected angle by %.3f deg" % worst_angle)

    # ---------------- defect overlays ----------------
    def mat(name, rgb):
        m = bpy.data.materials.new(name)
        m.diffuse_color = (rgb[0], rgb[1], rgb[2], 1.0)
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs[0], o.inputs[0])
        return m
    COL = {"cross": (1.0, 0.05, 0.05), "hips": (0.1, 1.0, 0.2), "fold_severe": (1.0, 0.92, 0.0),
           "fold_moderate": (1.0, 0.5, 0.0), "armpit_high": (0.0, 0.95, 1.0), "armpit_low": (0.2, 0.55, 1.0)}
    MATS = {k: mat("AF_defect_" + k, v) for k, v in COL.items()}

    def new_col(name):
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        c.hide_render = True
        find_layer_col(bpy.context.view_layer.layer_collection, name).hide_viewport = True
        return c

    MLABEL = {"BASE": "BASELINE", "CANDA": "CANDIDATE_A_unapproved"}
    CATS = {"cross": "1_crossings", "cross_xray": "1_crossings_xray", "hips": "4_outer_elbow_vs_hips",
            "fold": "2_compressed_fold", "armpit": "3_shoulder_armpit_strain"}
    ov_cols = {(k, c): new_col("DEFECT_%s_%s" % (MLABEL[k], CATS[c])) for k in models for c in CATS}
    all_overlay_objs = []
    stats = {k: {} for k in models}
    ov_report = {}

    def ramp_fold(r):            # ratio 0 -> 0.5 : dark red -> yellow
        t_ = float(np.clip(r / 0.5, 0, 1))
        return (0.35 + 0.65 * t_, 0.9 * t_, 0.0, 1.0)

    def ramp_disp(mm):           # 2 -> 12 mm : blue -> white
        t_ = float(np.clip((mm - 2.0) / 10.0, 0, 1))
        return (0.1 + 0.9 * t_, 0.4 + 0.6 * t_, 1.0, 1.0)

    def make_obj(name, coll, faces_pts, material, color, front, frames_on, note, values=None, colors=None):
        verts, polys = [], []
        for vs in faces_pts:
            n = np.cross(vs[1] - vs[0], vs[2] - vs[0])
            ln = np.linalg.norm(n)
            n = n / ln if ln > 1e-15 else n
            b0 = len(verts)
            for v in vs:
                verts.append(tuple((v + n * (0.0 if front else 0.0005)).tolist()))
            polys.append(tuple(range(b0, b0 + len(vs))))
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], polys)
        if values is not None:
            at = me.attributes.new("af_value", "FLOAT", "FACE")
            at.data.foreach_set("value", np.asarray(values, dtype=np.float32))
        if colors is not None:
            ca = me.color_attributes.new("AF_heat", "FLOAT_COLOR", "CORNER")
            flat = []
            for c_, poly in zip(colors, polys):
                flat.extend([c_] * len(poly))
            ca.data.foreach_set("color", np.asarray(flat, dtype=np.float32).ravel())
        ob = bpy.data.objects.new(name, me)
        ob.color = (color[0], color[1], color[2], 1.0)
        ob.show_in_front = front
        ob.data.materials.append(material)
        ob["af_note"] = note
        ob.hide_select = True
        coll.objects.link(ob)
        all_overlay_objs.append((ob, set(frames_on)))
        return ob

    def eval_mesh(o, dg):
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        Mn = np.array(o.matrix_world)
        w = co @ Mn[:3, :3].T + Mn[:3, 3]
        n_p = len(me.polygons)
        ls = np.empty(n_p, dtype=np.int64)
        lt = np.empty(n_p, dtype=np.int64)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        area = np.empty(n_p)
        me.polygons.foreach_get("area", area)
        me.calc_loop_triangles()
        tris = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64).reshape(-1, 3)
        tri_poly = np.array([t.polygon_index for t in me.loop_triangles], dtype=np.int64)
        ev.to_mesh_clear()
        return dict(w=w, ls=ls, lt=lt, lv=lv, area=area, tris=tris, tri_poly=tri_poly)

    def face_mean(e, vals):
        """mean of per-vertex `vals` over each polygon's vertices"""
        idx = e["lv"]
        acc = np.add.reduceat(vals[idx], e["ls"], axis=0)
        return acc / e["lt"].reshape((-1,) + (1,) * (acc.ndim - 1))

    # reference states, per model and pose family: authored poses are measured against the Blender neutral (frame 1),
    # Unity poses against the Unity rest pose (frame UNITYrest) so the Unity-rest offset is not reported as strain
    ZONE_R = 0.10
    REFF = {"authored": 1, "unity": FRAME_OF[("Unity", 0)]}
    REF = {}
    for k, arm in models.items():
        prefix = BASE_PREFIX if k == "BASE" else CAND_PREFIX
        body = bpy.data.objects[prefix + "Beeruz_Body"]
        objs = [body] + [bpy.data.objects[prefix + n] for n in ("LeftForearmCuff", "RightForearmCuff")
                         if prefix + n in bpy.data.objects]
        REF[k] = dict(objs=objs, body=body, prefix=prefix)
        gname = {g.index: g.name for g in body.vertex_groups}
        dom_v = []
        for v in body.data.vertices:
            dom_v.append(gname[max(v.groups, key=lambda x: x.weight).group] if v.groups else "")
        for fam, fr in REFF.items():
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ev0 = {o.name: eval_mesh(o, dg) for o in objs}
            e = ev0[body.name]
            dom_f = []
            for i in range(len(e["ls"])):
                vs = e["lv"][e["ls"][i]:e["ls"][i] + e["lt"][i]]
                c = {}
                for v in vs:
                    c[dom_v[v]] = c.get(dom_v[v], 0) + 1
                dom_f.append(max(c, key=c.get))
            cent = face_mean(e, e["w"]) - OFFV[k]
            REF[k][fam] = dict(ev0=ev0)
            for s_ in SIDES:
                names = na[k][s_][0]
                sh = np.array(arm.matrix_world @ arm.pose.bones[names["upper"]].head) - OFFV[k]
                arm_f = np.array([d.startswith(s_) and ("UpperArm" in d or "LowerArm" in d) for d in dom_f])
                not_dist = np.array([not any(w in d for w in ("LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))
                                     for d in dom_f])
                zone = (np.linalg.norm(cent - sh, axis=1) <= ZONE_R) & not_dist
                REF[k][fam][s_] = dict(arm_faces=np.where(arm_f)[0], zone=np.where(zone)[0])
        report.setdefault("reference_faces", {})[k] = {fam: {s_: {"arm_faces": int(len(REF[k][fam][s_]["arm_faces"])),
                                                                 "armpit_zone_faces": int(len(REF[k][fam][s_]["zone"]))}
                                                             for s_ in SIDES} for fam in REFF}

    entries = []      # (family, json key, subject sides, frame, frames_on, deg)
    for s in SIDES:
        for d in DEGS:
            fr = FRAME_OF[(s, d)]
            entries.append(("authored", "authored:flex%d.%s" % (d, s), (s,), fr, {fr, FRAME_OF[("Both", d)]}, d))
    for d in UDEGS:
        fr = FRAME_OF[("Unity", d)]
        entries.append(("unity", "unity:angle.elbow_%d" % d, SIDES, fr, {fr}, d))

    for k, arm in models.items():
        prefix = REF[k]["prefix"]
        objs = REF[k]["objs"]
        goff, n_faces = {}, 0
        for o in objs:
            goff[o.name] = n_faces
            n_faces += len(o.data.polygons)
        jsn = locs[k]
        for fam, key, subj, fr, frames_on, d in entries:
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ev = {o.name: eval_mesh(o, dg) for o in objs}
            pose_rec = jsn["poses"].get(key)
            new_pairs, hips_pairs, faceset, hips_faces = {}, {}, set(), set()
            if pose_rec:
                for s in subj:
                    for p in pose_rec["sides"][s]["pairs"]:
                        if p["pre_existing_at_neutral"]:
                            continue
                        ga = goff[prefix + p["a"]["object"]] + p["a"]["local_index"]
                        gb = goff[prefix + p["b"]["object"]] + p["b"]["local_index"]
                        pid = (min(ga, gb), max(ga, gb))
                        new_pairs[pid] = s
                        fa = (prefix + p["a"]["object"], p["a"]["local_index"])
                        fb = (prefix + p["b"]["object"], p["b"]["local_index"])
                        faceset |= {fa, fb}
                        if any(x.startswith("other:Hips") for x in p["pair_regions"]):
                            hips_pairs[pid] = s
                            hips_faces |= {fa, fb}
            confirmed = 0
            if new_pairs:
                pts_all, tris, tri_face, voff = [], [], [], 0
                for o in objs:
                    e = ev[o.name]
                    pts_all.append(e["w"])
                    tris.extend((e["tris"] + voff).tolist())
                    tri_face.extend((e["tri_poly"] + goff[o.name]).tolist())
                    voff += len(e["w"])
                pts = np.vstack(pts_all)
                tree = BVHTree.FromPolygons([tuple(p) for p in pts.tolist()], [tuple(t) for t in tris], all_triangles=True)
                ovs = {(min(tri_face[x], tri_face[y]), max(tri_face[x], tri_face[y])) for x, y in tree.overlap(tree)
                       if tri_face[x] != tri_face[y]}
                confirmed = sum(1 for g in new_pairs if g in ovs)
                if confirmed != len(new_pairs):
                    report["refusals"].append("%s %s: only %d/%d recorded new pairs reproduce in this scene" %
                                              (k, key, confirmed, len(new_pairs)))
            beyond = None
            if fam == "unity" and d != 30:
                def keyset(kk, s_):
                    return {(min(p["a"]["face"], p["b"]["face"]), max(p["a"]["face"], p["b"]["face"]))
                            for p in jsn["poses"][kk]["sides"][s_]["pairs"] if not p["pre_existing_at_neutral"]}
                beyond = {s_: len(keyset(key, s_) - keyset("unity:angle.elbow_30", s_)) for s_ in subj}
            st = {"new_pairs": {s_: sum(1 for v in new_pairs.values() if v == s_) for s_ in subj} if pose_rec else None,
                  "new_pairs_beyond_unity30": beyond, "hips_pairs": len(hips_pairs), "pairs_bvh_confirmed": confirmed}
            tag = "%s_%s" % (fam, key.split(":")[1].replace(".", "_"))
            body = REF[k]["body"]
            eb = ev[body.name]

            def face_pts(oname, li):
                e = ev[oname]
                return e["w"][e["lv"][e["ls"][li]:e["ls"][li] + e["lt"][li]]]
            if faceset:
                fl = sorted(faceset)
                for nm, front, cat in (("surface", False, "cross"), ("xray", True, "cross_xray")):
                    make_obj("OVL_%s_%s_cross_%s" % (k, tag, nm), ov_cols[(k, cat)], [face_pts(o_, i_) for o_, i_ in fl],
                             MATS["cross"], COL["cross"], front, frames_on,
                             "new-vs-neutral crossing face pairs, %s, %s" % (k, key))
            if hips_faces:
                fl = sorted(hips_faces)
                make_obj("OVL_%s_%s_hips" % (k, tag), ov_cols[(k, "hips")], [face_pts(o_, i_) for o_, i_ in fl],
                         MATS["hips"], COL["hips"], True, frames_on, "outer-elbow vs Hips pairs, %s, %s" % (k, key))
            rest_e = REF[k][fam]["ev0"][body.name]
            ratio = eb["area"] / np.maximum(rest_e["area"], 1e-12)
            disp_v = np.linalg.norm(eb["w"] - rest_e["w"], axis=1) * 1000.0
            face_disp = face_mean(eb, disp_v)
            for s in subj:
                af = REF[k][fam][s]["arm_faces"]
                sev = [int(i) for i in af if ratio[i] < 0.25]
                mod = [int(i) for i in af if 0.25 <= ratio[i] < 0.5]
                st.setdefault("fold", {})[s] = {"lt_0.25": len(sev), "0.25_to_0.5": len(mod),
                                               "min_ratio": round(float(ratio[af].min()), 4)}
                for band, idxs in (("severe", sev), ("moderate", mod)):
                    if idxs:
                        make_obj("OVL_%s_%s_%s_fold_%s" % (k, tag, s, band), ov_cols[(k, "fold")],
                                 [face_pts(body.name, i) for i in idxs], MATS["fold_" + band], COL["fold_" + band], False,
                                 frames_on, "compressed fold %s: face area / rest area %s" % (s, "< 0.25" if band == "severe" else "0.25-0.5"),
                                 values=ratio[idxs], colors=[ramp_fold(ratio[i]) for i in idxs])
                zn = REF[k][fam][s]["zone"]
                hi = [int(i) for i in zn if face_disp[i] > 5.0]
                lo = [int(i) for i in zn if 2.0 < face_disp[i] <= 5.0]
                st.setdefault("armpit", {})[s] = {"gt_5mm": len(hi), "2_to_5mm": len(lo),
                                                  "max_mm": round(float(face_disp[zn].max()) if len(zn) else 0.0, 2)}
                for band, idxs in (("high", hi), ("low", lo)):
                    if idxs:
                        make_obj("OVL_%s_%s_%s_armpit_%s" % (k, tag, s, band), ov_cols[(k, "armpit")],
                                 [face_pts(body.name, i) for i in idxs], MATS["armpit_" + band], COL["armpit_" + band], False,
                                 frames_on, "shoulder/armpit faces moving %s mm although no shoulder/upper-arm bone rotates" %
                                 (">5" if band == "high" else "2-5"), values=face_disp[idxs],
                                 colors=[ramp_disp(face_disp[i]) for i in idxs])
            stats[k][key] = st
            ov_report["%s:%s" % (k, key)] = st
    report["defect_stats"] = stats
    report["overlays"] = ov_report
    for ob, on_frames in all_overlay_objs:
        for fi in range(1, len(FRAMES) + 1):
            hide = fi not in on_frames
            ob.hide_viewport = hide
            ob.hide_render = hide
            ob.keyframe_insert("hide_viewport", frame=fi)
            ob.keyframe_insert("hide_render", frame=fi)
        constant(ob)
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % report["refusals"])

    # ---------------- cameras (aimed from the 90-degree pose of each model) ----------------
    def make_cam(name, loc_, target, ortho, span):
        cd = bpy.data.cameras.new(name)
        cd.type = "ORTHO"
        cd.ortho_scale = span
        cd.clip_start, cd.clip_end = 0.01, 40
        cam = bpy.data.objects.new(name, cd)
        scene.collection.objects.link(cam)
        cam.location = Vector(loc_)
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        return cam

    mid = Vector((offset / 2, 0, 1.0))
    front = make_cam("CAM_front_both", (offset / 2 + 0.55, -8.0, 1.05), (offset / 2 + 0.55, 0.0, 1.05), True, max(offset + 3.2, 5.4))
    cam_report = {}
    for k, arm in models.items():
        for s in SIDES:
            scene.frame_set(FRAME_OF[(s, 90)])
            bpy.context.view_layer.update()
            names, axes = na[k][s]
            pb = arm.pose.bones
            Aw = arm.matrix_world
            sh = np.array(Aw @ pb[names["upper"]].head)
            el = np.array(Aw @ pb[names["lower"]].head)
            wr = np.array(Aw @ pb[names["hand"]].head)
            u = sh - el
            u /= np.linalg.norm(u)
            f = wr - el
            f /= np.linalg.norm(f)
            hinge = np.cross(u, f)
            hinge /= max(np.linalg.norm(hinge), 1e-9)
            flex_w = np.array(Aw.to_3x3() @ Vector(axes["flex_axis"]))
            if hinge @ flex_w < 0:
                hinge = -hinge
            bis = u + f
            bis /= max(np.linalg.norm(bis), 1e-9)
            tag = "%s_%s" % (k, s)
            for cname, d_, span in (("CAM_elbow_crease_", bis, 0.30), ("CAM_hinge_side_", hinge, 0.42), ("CAM_outer_elbow_", -bis, 0.30)):
                make_cam(cname + tag, el + d_ * 3.0, el, True, span)
            cam_report[tag] = {"elbow_world_m": [round(float(x), 4) for x in el]}
    report["cameras"] = cam_report
    scene.camera = front
    scene.frame_set(1)

    # ---------------- labels, scene state ----------------
    def label(text, x, colr, size=0.05, z=1.98):
        cu = bpy.data.curves.new("AF_label_" + text[:12], "FONT")
        cu.body = text
        cu.size = size
        cu.align_x = "CENTER"
        ob = bpy.data.objects.new("AF_LABEL_" + text[:24].replace(" ", "_"), cu)
        ob.rotation_euler = (math.pi / 2, 0, 0)
        ob.location = (x, 0.0, z)
        ob.color = colr
        ob.hide_select = True
        return ob

    lb = label("BASELINE bfaf584b (approved arm v4)", 0.0, (0.2, 0.9, 0.3, 1))
    lc = label("CANDIDATE A - NOT APPROVED - NOT RUNTIME-CERTIFIED", offset, (1.0, 0.45, 0.05, 1))
    lc2 = label("weights-only elbow fit 6eac2ee9; visual review only", offset, (1.0, 0.45, 0.05, 1), 0.04, 1.90)
    colB.objects.link(lb)
    colC.objects.link(lc)
    colC.objects.link(lc2)

    # ---- REMAINING DEFECTS panel: numbers come from the measurements above, nothing typed by hand
    cs = stats["CANDA"]
    def n_(key, s_):
        return cs[key]["new_pairs"][s_] if cs[key]["new_pairs"] else None
    def fold_(key, s_):
        return cs[key]["fold"][s_]
    def arm_(key, s_):
        return cs[key]["armpit"][s_]
    lines = [
        "REMAINING DEFECTS (candidate A)",
        "NOT APPROVED / NOT RUNTIME-CERTIFIED",
        "",
        "1 Residual crossings (new vs neutral face pairs), 120 deg",
        "   authored  Left %s  Right %s   (baseline: Left %s  Right %s)" % (
            n_("authored:flex120.Left", "Left"), n_("authored:flex120.Right", "Right"),
            stats["BASE"]["authored:flex120.Left"]["new_pairs"]["Left"], stats["BASE"]["authored:flex120.Right"]["new_pairs"]["Right"]),
        "   Unity     Left %s  Right %s   (%s / %s beyond Unity-30 offset)" % (
            n_("unity:angle.elbow_120", "Left"), n_("unity:angle.elbow_120", "Right"),
            cs["unity:angle.elbow_120"]["new_pairs_beyond_unity30"]["Left"], cs["unity:angle.elbow_120"]["new_pairs_beyond_unity30"]["Right"]),
        "2 Compressed fold (arm faces, area < 0.25 of rest; Unity vs Unity rest)",
        "   authored 90/105/120  L %d/%d/%d   R %d/%d/%d" % tuple(
            [fold_("authored:flex%d.Left" % d, "Left")["lt_0.25"] for d in (90, 105, 120)] +
            [fold_("authored:flex%d.Right" % d, "Right")["lt_0.25"] for d in (90, 105, 120)]),
        "   Unity 120            L %d   R %d   (area < 0.5: L %d  R %d)" % (
            fold_("unity:angle.elbow_120", "Left")["lt_0.25"], fold_("unity:angle.elbow_120", "Right")["lt_0.25"],
            fold_("unity:angle.elbow_120", "Left")["lt_0.25"] + fold_("unity:angle.elbow_120", "Left")["0.25_to_0.5"],
            fold_("unity:angle.elbow_120", "Right")["lt_0.25"] + fold_("unity:angle.elbow_120", "Right")["0.25_to_0.5"]),
        "3 Shoulder/armpit strain (faces <100 mm from shoulder moving >2 mm)",
        "   authored 120  L %d (max %.1f mm)  R %d (max %.1f mm)" % (
            arm_("authored:flex120.Left", "Left")["gt_5mm"] + arm_("authored:flex120.Left", "Left")["2_to_5mm"], arm_("authored:flex120.Left", "Left")["max_mm"],
            arm_("authored:flex120.Right", "Right")["gt_5mm"] + arm_("authored:flex120.Right", "Right")["2_to_5mm"], arm_("authored:flex120.Right", "Right")["max_mm"]),
        "   Unity 120     L %d (max %.1f mm)  R %d (max %.1f mm)  [vs Unity rest]" % (
            arm_("unity:angle.elbow_120", "Left")["gt_5mm"] + arm_("unity:angle.elbow_120", "Left")["2_to_5mm"], arm_("unity:angle.elbow_120", "Left")["max_mm"],
            arm_("unity:angle.elbow_120", "Right")["gt_5mm"] + arm_("unity:angle.elbow_120", "Right")["2_to_5mm"], arm_("unity:angle.elbow_120", "Right")["max_mm"]),
        "4 Outer elbow vs Hips pairs (Right, Unity poses): %d" % cs["unity:angle.elbow_120"]["hips_pairs"],
        "",
        "Metrics 2 and 3 are defined in this review file (see README);",
        "1 and 4 are the recorded localization face pairs, BVH re-confirmed.",
    ]
    panel_txt = "\n".join(lines)
    report["defect_panel_lines"] = lines
    cu = bpy.data.curves.new("AF_defect_panel", "FONT")
    cu.body = panel_txt
    cu.size = 0.032
    cu.align_x = "LEFT"
    pob = bpy.data.objects.new("AF_DEFECT_PANEL", cu)
    pob.rotation_euler = (math.pi / 2, 0, 0)
    pob.location = (offset + 0.85, 0.0, 1.85)
    pob.color = (1.0, 0.75, 0.2, 1)
    pob.hide_select = True
    colC.objects.link(pob)
    dt = bpy.data.texts.new("AF_REMAINING_DEFECTS_candA")
    dt.write(panel_txt + "\n")

    scene["AF_REVIEW_STATUS"] = ("REVIEW AID v2. BASELINE bfaf584b = Gary-approved arm v4 (prepared derivative 28fc7569). "
                                 "CANDIDATE A 6eac2ee9 = NOT approved, NOT runtime-certified, unresolved mechanical defects remain.")
    scene["AF_baseline_sha256"] = src_sha["BASE"]
    scene["AF_candidate_a_sha256"] = src_sha["CANDA"]
    scene["AF_frames"] = json.dumps([{"frame": i + 1, "pose": l, "family": ("neutral" if sd is None else "unity" if sd == "Unity" else "authored")}
                                     for i, (l, sd, _) in enumerate(FRAMES)])
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.view_settings.view_transform = "Standard"
    for arm in models.values():
        arm.hide_render = True
        arm.data.display_type = "OCTAHEDRAL"
    txt = bpy.data.texts.new("AF_REVIEW_README")
    txt.write("AF ELBOW REVIEW v2 (advisory; NOT an approval)\n"
              "Left model = BASELINE bfaf584b (approved arm v4). Right model = CANDIDATE A 6eac2ee9: NOT approved, "
              "NOT runtime-certified.\n\nTimeline (frame = pose, markers name them):\n" +
              "\n".join("%02d  %s" % (i + 1, l if sd is None else "%s %d deg" % (sd, d)) for i, (l, sd, d) in enumerate(FRAMES)) +
              "\n\nDEFECT_* collections are hidden; enable the eye icon. Per model: 1 crossings (red), 2 compressed fold (yellow/orange), "
              "3 shoulder/armpit strain (cyan/blue), 4 outer elbow vs Hips (green). Shown only on their pose frames.\n"
              "Run AF_review_ui.py (Text editor > Run Script) for the panel (N key > AF Review).\n\n" + panel_txt + "\n")
    ui_src = (REPO / "blender_scripts" / "qa" / "review_pair_gui_v2.py").read_text(encoding="utf-8")
    ui = bpy.data.texts.new("AF_review_ui.py")
    ui.write(ui_src)

    # ---------------- save ----------------
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    report["output_frames"] = len(FRAMES)
    report["forward_world"] = [0.0, -1.0, 0.0]
    report["candidate"] = {"path": cand_path.as_posix(), "sha256": src_sha["CANDA"]}
    report["output"] = {"path": out.as_posix(), "sha256": sha(out)}
    from blender_scripts.authoring import stage_report as _stage_report
    _stage_report.write_stage_report(out, stage="qa review_pair_checkpoint_v2", extra={
        "script": "blender_scripts/qa/review_pair_checkpoint_v2.py",
        "kind": "review_scene", "approval": "NOT_A_CANDIDATE",
        "purpose": "baseline-vs-candidate review scene for Gary's eyes; the candidate it "
                   "shows is bound below and is NOT approved or runtime-certified",
        "baseline": report.get("baseline"), "candidate_a": report.get("candidate_a"),
        "candidate": report["candidate"], "output_frames": report["output_frames"]})
    (out.with_suffix(".checkpoint.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("REVIEW_CHECKPOINT_OK", out, "frames", len(FRAMES), "scrub_angle_worst_deg", report["scrub_angle_worst_deg_vs_recorded_localization"],
          "scrub_worst_mm", report["scrub_worst_mm"])
    print("OVERLAYS", json.dumps(ov_report))


main()
