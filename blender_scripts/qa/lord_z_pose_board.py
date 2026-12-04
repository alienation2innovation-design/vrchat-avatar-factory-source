"""WHAT THE DEFORMATION LOOKS LIKE, not what it measures.

`lord_z_digit_deform` states the amendment's item-9 defects as numbers
and says so in its own docstring: it never exports the posed shape and
renders nothing. So the half of item 9 that reads "validate using actual
deformation ... visually and technically" had no instrument at all, and
a fist reported as 448 edges outside a ratio bound could equally be a
torn palm or a knuckle doing what a knuckle does. A number cannot settle
that and a picture can.

  python -m tools.lb_qa lord_z_pose_board --source <blend> -- \
      --blend <blend> --deform <deform.json> --out <dir> \
      [--poses fist,relaxed,...] [--res 1400] [--light-scale 45] [--exposure 1.5]

THE POSES ARE REPLAYED, NOT RE-DERIVED. Every angle comes out of the
deform report's own `applied_degrees`, about the axes in its own
`derivation.axes`, through the same local-axis conversion. A board that
derived its own curl axes would be a picture of a different pose than
the one the findings are about, and the two would disagree without
either being wrong.

THE CAMERA IS DERIVED FROM THE REST HAND AND HELD FOR EVERY POSE, so the
frames are comparable across poses and across sides; only the near and
far clipping follow the posed points, because a hand hanging beside a
thigh is otherwise photographed through the thigh.

THIS BOARD APPROVES NOTHING and writes no blend. It opens the subject
read-only, poses it in memory, renders, and saves the pose nowhere.
Whether the deformation is acceptable is Gary's judgement.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
LINKS = ("Proximal", "Intermediate", "Distal")
DEFAULT_POSES = ("rest", "open", "relaxed", "fist", "curl_pip_dip",
                 "thumb_opposition", "wrist_flex", "wrist_rotate")
VIEWS = ("dorsal", "palmar", "radial")


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            out[key] = True
        elif key is not None:
            out[key] = token
            key = None
    return out


def main() -> int:
    import bpy
    from mathutils import Vector, Quaternion

    args = _args()
    for required in ("blend", "deform", "out"):
        if not isinstance(args.get(required), str):
            raise SystemExit("--%s is required" % required)
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(args.get("res") or 1400)
    light_scale = float(args.get("light-scale") or args.get("light_scale")
                        or 45.0)
    exposure = float(args.get("exposure") if args.get("exposure") is not None else 1.5)
    wanted = [p for p in str(args.get("poses")
                             or ",".join(DEFAULT_POSES)).split(",") if p]

    deform = json.loads(Path(args["deform"]).read_text(encoding="utf-8"))
    axes = deform["derivation"]["axes"]
    poses = deform["poses"]
    missing = [p for p in wanted if p not in poses]
    if missing:
        raise SystemExit(
            "REFUSED: the deform report carries no pose named %s. This "
            "board replays that report and does not invent a pose."
            % ", ".join(missing))

    bpy.ops.wm.open_mainfile(filepath=args["blend"], load_ui=False)
    body = bpy.data.objects[args.get("mesh") or "Beeruz_Body"]
    arm = bpy.data.objects[args.get("armature") or "Beeruz_Armature"]

    report = {
        "schema": "af-lord-z-pose-board/1",
        "subject": args["blend"],
        "deform_report": args["deform"],
        "deform_subject": deform.get("subject"),
        "deform_subject_sha256": deform.get("subject_sha256"),
        "light_scale": light_scale,
        "exposure_ev": exposure,
        "resolution": [res, res],
        "poses_rendered": wanted,
        "approves": ("NOTHING. It renders the poses the deform report "
                     "measured; whether they look right is Gary's."),
    }
    if deform.get("subject") and \
            Path(str(deform["subject"])).as_posix() != \
            Path(args["blend"]).as_posix():
        report["note_subject_mismatch"] = (
            "the deform report was written about %s and this board is "
            "rendering %s; the angles are still that report's."
            % (deform.get("subject"), args["blend"]))

    def clear_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    def local_axis(name, axis_arm):
        m = arm.data.bones[name].matrix_local.to_3x3()
        v = m.inverted() @ Vector(axis_arm)
        if v.length < 1e-9:
            raise SystemExit("degenerate rotation axis on %s" % name)
        return v.normalized()

    def rotate(name, axis_arm, deg):
        if abs(float(deg)) < 1e-12:
            return
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        q = Quaternion(local_axis(name, axis_arm), math.radians(float(deg)))
        pb.rotation_quaternion = pb.rotation_quaternion @ q

    def side_of(bone_name):
        return "Left" if bone_name.startswith("Left") else "Right"

    def digit_of(bone_name, side):
        rest = bone_name[len(side):]
        for d in DIGITS:
            if rest.startswith(d):
                return d
        return None

    def apply(pose_name):
        """Replay one pose's recorded degrees, in the recorded order.

        `set_rotation` in the deform stage POST-MULTIPLIES, so a bone
        carrying two rotations composes them in the order they were
        applied there: wrist flex then twist, curl then opposition then
        abduction. Replaying in any other order would give a different
        orientation for the same recorded numbers.
        """
        clear_pose()
        applied = poses[pose_name].get("applied_degrees") or {}
        for name, rec in sorted(applied.items()):
            side = side_of(name)
            sa = axes[side]
            if name.endswith("Hand"):
                rotate(name, sa["wrist_flex_axis"], rec.get("flex_deg", 0.0))
                rotate(name, sa["wrist_twist_axis"],
                       rec.get("twist_deg", 0.0))
                continue
            digit = digit_of(name, side)
            if digit is None:
                continue
            if "curl_deg" in rec:
                rotate(name, sa["digits"][digit]["curl_axis"],
                       rec["curl_deg"])
            if "oppose_deg" in rec:
                rotate(name, sa["palm_normal_armature"], rec["oppose_deg"])
            for k in ("abduct_deg", "spread_deg"):
                if k in rec:
                    rotate(name, sa["digits"][digit]["abduct_axis"], rec[k])
        bpy.context.view_layer.update()

    def evaluated_points():
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        me = ev.to_mesh()
        pts = [body.matrix_world @ v.co.copy() for v in me.vertices]
        ev.to_mesh_clear()
        return pts

    # ---- the frames, derived once from the REST hand ---------------------
    clear_pose()
    rest_pts = evaluated_points()
    frames = {}
    for side in SIDES:
        hb = arm.data.bones.get("%sHand" % side)
        if hb is None:
            raise SystemExit("no %sHand bone" % side)
        head = arm.matrix_world @ hb.head_local
        tail = arm.matrix_world @ hb.tail_local
        along = (tail - head).normalized()
        palm = Vector(axes[side]["palm_normal_armature"]).normalized()

        # WHICH WAY IS THE PALM. The rig report's normal is a direction
        # with no promise about its sign, and a board that guessed would
        # label the back of a hand "palmar" on one side and not on the
        # other -- the first run of this board did exactly that, and
        # every frame it called dorsal was a palm.
        #
        # THE FINGERTIP IS THE WRONG WITNESS. A fist moves the tips
        # mostly PROXIMALLY: they finish level with the middle of the
        # palm, and how much of that travel is palmward is a small
        # difference between large numbers. The PROXIMAL PHALANX is the
        # right one: the fist turns it eighty degrees and nothing else,
        # so the change in its direction is palmward by construction and
        # is nowhere near the ninety degrees that would make the sign
        # ambiguous. Four fingers vote and the margin is recorded.
        prox = ["%s%sProximal" % (side, d) for d in DIGITS[1:]]
        rest_dir = {}
        for b in prox:
            bb = arm.data.bones[b]
            rest_dir[b] = (bb.tail_local - bb.head_local).normalized()
        apply("fist" if "fist" in poses else wanted[0])
        swing = Vector()
        for b in prox:
            pb = arm.pose.bones[b]
            d = (pb.tail - pb.head)
            if d.length > 1e-9:
                swing = swing + (d.normalized() - rest_dir[b])
        closes_toward = swing.dot(palm)
        if abs(closes_toward) < 1.0e-4:
            raise SystemExit(
                "REFUSED: the fist swings the proximal phalanges %.6f "
                "along the palm normal, which is too small to name a "
                "side. A board that guessed here would label one hand's "
                "palm as its back." % closes_toward)
        if closes_toward < 0.0:
            palm = -palm
        clear_pose()

        thumb_tail = arm.matrix_world @ arm.data.bones[
            "%sThumbDistal" % side].tail_local
        lateral = palm.cross(along).normalized()
        if (thumb_tail - head).dot(lateral) < 0.0:
            lateral = -lateral

        pts = [p for p in rest_pts
               if (p - head).dot(along) > -0.010 and (p - head).length < 0.30]
        if not pts:
            raise SystemExit("no vertices distal of the %s wrist" % side)
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts),
                     min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts),
                     max(p.z for p in pts)))
        frames[side] = {
            "centre": (lo + hi) * 0.5,
            # a third past the rest extent, because a fist swings the
            # fingertips outside the box the open hand occupies and a
            # frame that clips them is not evidence about them
            "span": max(hi - lo) * 1.35,
            "dorsal": -palm,
            "palmar": palm,
            "radial": lateral,
            "along": along,
            "head": head,
        }
        report.setdefault("frames", {})[side] = {
            "centre_m": [round(float(c), 6) for c in frames[side]["centre"]],
            "span_m": round(float(frames[side]["span"]), 6),
            "palm_normal_m": [round(float(c), 6) for c in palm],
            "palm_sign_from": ("the fist swings the four proximal "
                               "phalanges toward it; summed direction "
                               "change along the normal %.6f"
                               % abs(closes_toward)),
            "radial_m": [round(float(c), 6) for c in lateral],
            "rest_vertices_in_frame": len(pts),
        }

    # ---- the render setup ------------------------------------------------
    scene = bpy.context.scene
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    eevee = None
    for ident in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = ident
        except TypeError:
            continue
        eevee = ident
        break
    if eevee is None:
        raise SystemExit(
            "REFUSED: this Blender (%s) offers neither BLENDER_EEVEE_NEXT "
            "nor BLENDER_EEVEE, and a deformation board rendered by "
            "Workbench would show base colour with no normal map -- which "
            "is the surface detail a fold is judged on."
            % bpy.app.version_string)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    # READABLE REVIEW LIGHT (Codex 2026-09-27: "the current hand boards are too
    # dark"): the +1.5 EV the review boards were ruled to use, and a mid-grey
    # world the skin reads against. Lighting only -- no material is touched.
    scene.view_settings.exposure = exposure
    world = bpy.data.worlds.new("pose_world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.22, 0.22, 0.24, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    scene.world = world
    # THE SAME THREE LIGHTS AND THE SAME EXPOSURE AS THE MATERIAL BOARD,
    # fixed in world space. A light parented to the lens lights every view
    # identically and hides exactly what a normal map is for.
    for lname, loc, energy in (("key", (2.0, -2.0, 2.4), 3.0),
                               ("fill", (-2.6, -1.6, 0.6), 1.1),
                               ("rim", (0.4, 2.8, 1.8), 2.0)):
        ld = bpy.data.lights.new("pose_" + lname, type="AREA")
        ld.energy = energy * light_scale
        ld.size = 1.6
        lo_ = bpy.data.objects.new("pose_" + lname, ld)
        lo_.location = Vector(loc)
        lo_.rotation_euler = (-Vector(loc)).to_track_quat(
            "-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo_)
    scene.render.engine = eevee

    cam_data = bpy.data.cameras.new("pose_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("pose_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    made, cameras = [], {}
    for pose_name in wanted:
        apply(pose_name)
        posed = evaluated_points()
        for side in SIDES:
            f = frames[side]
            target, span = f["centre"], f["span"]
            near = [p for p in posed if (p - target).length <= span]
            for view in VIEWS:
                direction = f[view]
                cam_data.ortho_scale = span
                cam.location = target + direction * max(1.4, span * 1.5)
                cam.rotation_euler = direction.to_track_quat(
                    "Z", "Y").to_euler()
                # THE NEAR PLANE GOES IN FRONT OF THE HAND, NOT IN FRONT
                # OF THE WORLD: Lord Z's palms rest against his thighs and
                # an ortho camera 1.4 m back otherwise photographs the
                # trouser leg. The range follows the POSED points, because
                # a fist occupies a different depth than an open hand.
                axis = (cam.location - target).normalized()
                ds = [(cam.location - q).dot(axis) for q in near]
                cam_data.clip_start = max(0.01, min(ds) - 0.020)
                cam_data.clip_end = max(cam_data.clip_start + 0.01,
                                        max(ds) + 0.020)
                name = "%s_%s_%s" % (pose_name, side.lower(), view)
                path = out_dir / (name + ".png")
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                if not path.is_file():
                    raise SystemExit(
                        "REFUSED: the render of %r did not land at %s."
                        % (name, path))
                made.append(path.name)
                cameras[name] = {
                    "pose": pose_name, "side": side, "view": view,
                    "ortho_scale": round(float(span), 9),
                    "clip": [round(float(cam_data.clip_start), 9),
                             round(float(cam_data.clip_end), 9)],
                    "location": [round(float(c), 9) for c in cam.location],
                    "target": [round(float(c), 9) for c in target],
                }
    clear_pose()

    report["images"] = sorted(made)
    report["image_count"] = len(made)
    report["cameras"] = cameras
    report["engine"] = eevee
    report["view_transform"] = scene.view_settings.view_transform
    (out_dir / "pose_board.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print("lord_z_pose_board: %d images -> %s" % (len(made), out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
