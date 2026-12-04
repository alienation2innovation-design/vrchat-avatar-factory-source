"""Build a side-by-side BASELINE vs CANDIDATE-A elbow REVIEW checkpoint (interactive, scrubbable).

    launch.py review_pair_checkpoint.py --blend <baseline candidate.blend> --cand <candA candidate.blend> \
        --loc-base <baseline localization.json> --loc-cand <candA localization.json> --out <NEW review.blend>

WHAT IT IS: a NEW file holding BOTH models (collections `BASELINE_bfaf584b` and
`CANDIDATE_A_unapproved`), candidate offset in +X, sharing ONE set of materials/textures (candidate
materials are remapped onto the baseline's; every texture is re-pointed at the real file and PACKED so
nothing renders magenta). Each armature carries the SAME keyed elbow-flexion poses (timeline frame N =
pose N, CONSTANT interpolation, markers name each): neutral, then Left-only 30/60/90/120, Right-only
30/60/90/120, then BOTH 30/60/90/120. The poses are the authored hinge poses of the intersections/elbow-fix
lanes (`localize.py::pose_authored`): rotate LowerArm about the `arm_deformation_board._derive_axes`
flex axis. Precomputed new-crossing face pairs (from the lanes' localization JSONs, bound by sha256) are
built as hidden overlay meshes, visible only on their pose frames when the overlay collection is enabled.

NOTHING existing is modified: source blends are only read; the geometry, weights, joints and materials of
both models are exactly what the sources hold. This is a review aid, not an approval or a certificate.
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
DEGS = (30, 60, 90, 120)
SIDES = ("Left", "Right")
# frame map: 1 neutral; 2-5 Left-only; 6-9 Right-only; 10-13 both
FRAMES = [("neutral", None, 0)]
FRAMES += [("L%d" % d, "Left", d) for d in DEGS]
FRAMES += [("R%d" % d, "Right", d) for d in DEGS]
FRAMES += [("BOTH%d" % d, "Both", d) for d in DEGS]
FRAME_OF = {(s, d): i + 1 for i, (_, s, d) in enumerate(FRAMES)}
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
    report = {"schema": "af-review-pair-checkpoint/1", "status": "REVIEW_AID_NOT_AN_APPROVAL",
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

    # ---------------- side by side ----------------
    bpy.context.view_layer.update()
    body_b = bpy.data.objects[BASE_PREFIX + "Beeruz_Body"]
    xs = [(body_b.matrix_world @ v.co).x for v in body_b.data.vertices]
    width = max(xs) - min(xs)
    offset = float(math.ceil((width + 0.35) * 20) / 20.0)
    cand_arm.location.x += offset
    bpy.context.view_layer.update()
    report["offset_x_m"] = offset
    report["body_width_m"] = round(width, 4)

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

    for k, arm in models.items():
        if arm.animation_data is None:
            arm.animation_data_create()
        arm.animation_data.action = None
    for fi, (label, side, deg) in enumerate(FRAMES, start=1):
        sd = {} if side is None else ({"Left": deg, "Right": deg} if side == "Both" else {side: deg})
        for k, arm in models.items():
            set_pose(arm, na[k], sd)
            for s in SIDES:
                arm.pose.bones[na[k][s][0]["lower"]].keyframe_insert("rotation_quaternion", frame=fi)
        scene.timeline_markers.new("%02d %s" % (fi, label if side is None else
                                                ("%s %d deg" % ({"Left": "LEFT", "Right": "RIGHT", "Both": "BOTH"}[side], deg))), frame=fi)
    for k, arm in models.items():
        arm.animation_data.action.name = "AF_review_poses_" + k
        constant(arm)
    scene.frame_start, scene.frame_end = 1, len(FRAMES)

    # scrub verification against the lanes' recorded interior angles
    worst_angle, worst_mm = 0.0, 0.0
    scrub = []
    rec_ang = lambda d, s: locs["CANDA"]["poses"]["authored:flex%d.%s" % (d, s)]["interior_angle_deg_shoulder_elbow_wrist"]
    neutral_ang = {"Left": rec_ang(30, "Right")["Left"], "Right": rec_ang(30, "Left")["Right"]}
    for fi, (label, side, deg) in enumerate(FRAMES, start=1):
        scene.frame_set(fi)
        bpy.context.view_layer.update()
        flexed = set() if side is None else (set(SIDES) if side == "Both" else {side})
        row = {"frame": fi, "pose": label}
        for s in SIDES:
            want = rec_ang(deg, s)[s] if s in flexed else neutral_ang[s]
            ang = {k: interior_angle(models[k], na[k][s][0]) for k in models}
            row["interior_angle_deg_" + s] = {k: round(v, 3) for k, v in ang.items()}
            row["recorded_angle_deg_" + s] = want
            for k in models:
                worst_angle = max(worst_angle, abs(ang[k] - want))
        for b in models["BASE"].pose.bones:
            hb = np.array(models["BASE"].matrix_world @ b.head)
            hc = np.array(models["CANDA"].matrix_world @ models["CANDA"].pose.bones[b.name].head) - np.array([offset, 0, 0])
            worst_mm = max(worst_mm, float(np.linalg.norm(hb - hc)) * 1000)
        scrub.append(row)
    report["scrub"] = scrub
    report["scrub_angle_worst_deg_vs_recorded_localization"] = round(worst_angle, 4)
    report["scrub_worst_mm"] = round(worst_mm, 5)   # same bone heads in both models at every frame
    if worst_angle > ATOL_DEG:
        raise SystemExit("REFUSED: a scrubbed pose differs from the recorded angle by %.3f deg" % worst_angle)

    # ---------------- overlays ----------------
    red = bpy.data.materials.new("AF_overlay_red")
    red.diffuse_color = (1.0, 0.05, 0.05, 1.0)
    red.use_nodes = True
    nt = red.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (1.0, 0.05, 0.05, 1.0)
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], outn.inputs[0])

    def new_col(name, hide=True):
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        c.hide_render = True
        if hide:
            find_layer_col(bpy.context.view_layer.layer_collection, name).hide_viewport = True
        return c

    ov_cols = {}
    for k, label in (("BASE", "BASELINE"), ("CANDA", "CANDIDATE_A_unapproved")):
        ov_cols[(k, "surface")] = new_col("OVERLAY_%s_new_crossings" % label)
        ov_cols[(k, "xray")] = new_col("OVERLAY_%s_new_crossings_xray" % label)
    all_overlay_objs = []
    ov_report = {}
    for k, arm in models.items():
        prefix = BASE_PREFIX if k == "BASE" else CAND_PREFIX
        jsn = locs["CANDA" if k == "CANDA" else "BASE"]
        # the localization used for the baseline model is the one computed on ITS file (28fc7569)
        objs_names = [prefix + "Beeruz_Body", prefix + "LeftForearmCuff", prefix + "RightForearmCuff"]
        objs = [bpy.data.objects[n] for n in objs_names if n in bpy.data.objects]
        goff, tri_v, tri_f, gface = {}, None, None, {}
        n_faces = 0
        for o in objs:
            goff[o.name] = n_faces
            n_faces += len(o.data.polygons)
        for s in SIDES:
            for d in DEGS:
                fr = FRAME_OF[(s, d)]
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                pts_all, tris, tri_face = [], [], []
                voff = 0
                ev_meshes = {}
                for o in objs:
                    ev = o.evaluated_get(dg)
                    me = ev.to_mesh()
                    M = o.matrix_world
                    co = np.empty(len(me.vertices) * 3)
                    me.vertices.foreach_get("co", co)
                    co = co.reshape(-1, 3)
                    Mn = np.array(M)
                    w = co @ Mn[:3, :3].T + Mn[:3, 3]
                    me.calc_loop_triangles()
                    for t in me.loop_triangles:
                        tris.append([voff + v for v in t.vertices])
                        tri_face.append(goff[o.name] + t.polygon_index)
                    polys = [[voff + v for v in p.vertices] for p in me.polygons]
                    ev_meshes[o.name] = (w, [list(p.vertices) for p in me.polygons], voff)
                    pts_all.append(w)
                    voff += len(w)
                    ev.to_mesh_clear()
                pts = np.vstack(pts_all)
                tree = BVHTree.FromPolygons([tuple(p) for p in pts.tolist()], [tuple(t) for t in tris], all_triangles=True)
                ov = {(min(tri_face[x], tri_face[y]), max(tri_face[x], tri_face[y])) for x, y in tree.overlap(tree)
                      if tri_face[x] != tri_face[y]}
                rec = jsn["poses"]["authored:flex%d.%s" % (d, s)]["sides"][s]["pairs"]
                new = [p for p in rec if not p["pre_existing_at_neutral"]]
                pair_gid = []
                face_set = set()
                for p in new:
                    ga = goff[prefix + p["a"]["object"]] + p["a"]["local_index"]
                    gb = goff[prefix + p["b"]["object"]] + p["b"]["local_index"]
                    pair_gid.append((min(ga, gb), max(ga, gb)))
                    face_set.add((prefix + p["a"]["object"], p["a"]["local_index"]))
                    face_set.add((prefix + p["b"]["object"], p["b"]["local_index"]))
                confirmed = sum(1 for g in pair_gid if g in ov)
                ov_report["%s:%s%d" % (k, s, d)] = {"new_pairs_in_json": len(new), "faces": len(face_set),
                                                    "pairs_confirmed_by_bvh_in_this_scene": confirmed}
                if len(new) and confirmed != len(new):
                    report["refusals"].append("%s %s%d: only %d/%d recorded new pairs reproduce in this scene" %
                                              (k, s, d, confirmed, len(new)))
                if not face_set:
                    continue
                for mode, off_m, front in (("surface", 0.0005, False), ("xray", 0.0, True)):
                    verts, polys_out = [], []
                    for (oname, li) in sorted(face_set):
                        w, plist, _ = ev_meshes[oname]
                        vs = w[plist[li]]
                        n = np.cross(vs[1] - vs[0], vs[2] - vs[0])
                        ln = np.linalg.norm(n)
                        n = n / ln if ln > 1e-15 else n
                        b0 = len(verts)
                        for v in vs:
                            verts.append(tuple((v + n * off_m).tolist()))
                        polys_out.append(tuple(range(b0, b0 + len(vs))))
                    nm = "OVL_%s_%s_flex%d_%s" % (k, s, d, mode)
                    me = bpy.data.meshes.new(nm)
                    me.from_pydata(verts, [], polys_out)
                    ob = bpy.data.objects.new(nm, me)
                    ob.color = (1.0, 0.05, 0.05, 1.0)
                    ob.show_in_front = front
                    ob.data.materials.append(red)
                    ob["af_note"] = "new-vs-neutral face-pair crossings, %s, %s %d deg (localization json)" % (k, s, d)
                    ov_cols[(k, mode)].objects.link(ob)
                    ob.hide_select = True
                    all_overlay_objs.append((ob, {fr, FRAME_OF[("Both", d)]}))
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
    front = make_cam("CAM_front_both", (offset / 2, -8.0, 1.05), (offset / 2, 0.0, 1.05), True, max(offset + 1.9, 4.3))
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
    scene["AF_REVIEW_STATUS"] = ("REVIEW AID. BASELINE bfaf584b = Gary-approved arm v4 (prepared derivative 28fc7569). "
                                 "CANDIDATE A 6eac2ee9 = NOT approved, NOT runtime-certified, unresolved mechanical defects remain.")
    scene["AF_baseline_sha256"] = src_sha["BASE"]
    scene["AF_candidate_a_sha256"] = src_sha["CANDA"]
    scene["AF_frames"] = json.dumps([{"frame": i + 1, "pose": l} for i, (l, _, _) in enumerate(FRAMES)])
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.view_settings.view_transform = "Standard"
    for arm in models.values():
        arm.hide_render = True
        arm.data.display_type = "OCTAHEDRAL"
    txt = bpy.data.texts.new("AF_REVIEW_README")
    txt.write("AF ELBOW REVIEW (advisory; NOT an approval)\n"
              "Left model = BASELINE bfaf584b (approved arm v4). Right model = CANDIDATE A 6eac2ee9: NOT approved, "
              "NOT runtime-certified.\n\nTimeline (frame = pose, markers name them):\n" +
              "\n".join("%02d  %s" % (i + 1, l if s is None else "%s %d deg" % (s, d)) for i, (l, s, d) in enumerate(FRAMES)) +
              "\n\nOverlays: OVERLAY_* collections are hidden; enable the eye icon. Red = new-vs-neutral crossing face pairs, "
              "shown only on their pose frames.\nRun AF_review_ui.py (Text editor > Run Script) for the panel (N key > AF Review).\n")
    ui_src = (REPO / "blender_scripts" / "qa" / "review_pair_gui.py").read_text(encoding="utf-8")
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
    _stage_report.write_stage_report(out, stage="qa review_pair_checkpoint", extra={
        "script": "blender_scripts/qa/review_pair_checkpoint.py",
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
