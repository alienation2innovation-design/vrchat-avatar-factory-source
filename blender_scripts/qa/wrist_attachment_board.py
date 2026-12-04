"""The ten views of the hand ACTUALLY CONNECTED to the arm.

Gary's ruling of 2026-09-09 names them: full arm and hand, palm,
dorsal, radial side, three-quarter, the seam close-up with the cuff
hidden and with it visible, and wrist flexion, extension and rotation.

WHAT THIS MAY NOT BE. `docs/r14/REGION-ATTACHMENT-CONTRACT.md` exists
because a detached placement was rendered and offered as progress
toward integration. So this REFUSES to render a subject that is not one
connected shell: the board is proof of an attachment, and a board made
from two shells near each other would be the same mistake with better
lighting.

The deformation views pose the ARMATURE. They do not edit geometry.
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

from factory.connector.mesh import Mesh   # noqa: E402
from factory.visualqa import rendercoverage as RC  # noqa: E402

#: name -> (direction in the LIMB frame, framing)
#: The frame is built at render time from the bones, so a view called
#: "palm" faces the palm on BOTH hands, rather than facing one world
#: axis that happens to suit the left.
VIEWS = {
    "full_arm": ("front", "arm"),
    "palm": ("palm", "hand"),
    "dorsal": ("dorsal", "hand"),
    "radial": ("radial", "hand"),
    "three_quarter": ("three_quarter", "hand"),
    "seam_cuff_hidden": ("radial", "seam"),
    "seam_cuff_visible": ("radial", "seam"),
}

#: The cameras a REVIEW of the adapter is held on, each rendered twice.
#:
#: MATCHED CLAY AND TEXTURED, because each hides what the other shows.
#: Clay reads form -- a ridge, a crease, a facet -- and hides where a
#: material boundary falls. Texture reads the material and flatters
#: form, which is how a collar that is the same colour as the arm it
#: sits on can look continuous in one treatment and stepped in the
#: other. A silhouette judgement taken on one of them alone is taken
#: on half the evidence.
#:
#: The four are the ones the wrist is actually argued about: the whole
#: limb for proportion, three-quarter for the form turning away, radial
#: for the profile against the background, and the seam close for the
#: transition itself.
REVIEW_VIEWS = {
    "full_arm": ("front", "arm"),
    "three_quarter": ("three_quarter", "hand"),
    "radial": ("radial", "hand"),
    "seam_close_up": ("radial", "seam"),
}

#: name -> (bone, axis, degrees). Rest is included so the deformation
#: views have something to be read against.
POSES = {
    "rest": (None, None, 0.0),
    "flexion": ("Hand", "x", 45.0),
    "extension": ("Hand", "x", -45.0),
    "rotation": ("LowerArm", "y", 60.0),
}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _topology(mesh):
    """The SAME proof the assembler and the positive control take.

    Not a second implementation. Two implementations of a topology
    count is how a candidate reports zero to one instrument and 1,081
    to another, and this board exists to be believed.
    """
    proof = Mesh([tuple(v.co) for v in mesh.vertices],
                 [tuple(p.vertices) for p in mesh.polygons])
    return proof.measure()


def main() -> int:
    import bpy
    from mathutils import Vector

    args = _args()
    subject = Path(args["subject"])
    # ABSOLUTE, BECAUSE BLENDER DOES NOT RESOLVE A RELATIVE RENDER PATH
    # THE WAY THE SHELL DOES.
    #
    # `board.json` is written by Python and lands relative to the shell's
    # cwd; `scene.render.filepath` is resolved by Blender, and after
    # `open_mainfile` a plain relative path resolved against the DRIVE
    # ROOT. A run given `--out builds/_lead/...` therefore wrote its
    # report into the repository and its fifteen images into
    # `C:\builds\_lead\...`, printed its success sentinel and exited 0.
    # The directory that had been silently collecting other lanes'
    # renders since 2026-09-08 is how this was found.
    out_dir = Path(args["out"]).resolve()
    side = args.get("side", "left")
    tag = side.capitalize()
    res = int(args.get("res", 1400))
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get("Beeruz_Body")
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")

    # THE REFUSAL. A board of a detached part is not evidence of an
    # attachment, and this campaign has already made that mistake once.
    topo = _topology(body.data)
    if topo["shells"] != 1:
        raise SystemExit(
            "REFUSED: the subject is %d shells, not one. A render of two "
            "surfaces near each other is not proof of an attachment -- "
            "see docs/r14/REGION-ATTACHMENT-CONTRACT.md" % topo["shells"])

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("the subject carries no armature")

    hand_head = arm.matrix_world @ arm.data.bones[tag + "Hand"].head_local
    hand_tail = arm.matrix_world @ arm.data.bones[tag + "Hand"].tail_local
    low_head = arm.matrix_world @ arm.data.bones[tag + "LowerArm"].head_local

    axis = (hand_tail - hand_head).normalized()
    limb = (hand_head - low_head).normalized()
    dorsal_n = axis.cross(Vector((0.0, 0.0, 1.0))).normalized()
    if side == "right":
        dorsal_n = -dorsal_n

    dirs = {
        "palm": -dorsal_n,
        "dorsal": dorsal_n,
        "radial": axis.cross(dorsal_n).normalized(),
        "three_quarter": (dorsal_n + axis.cross(dorsal_n)).normalized(),
        "front": Vector((0.0, -1.0, 0.0)),
    }
    # THE `arm` FRAMING IS SHOULDER-TO-FINGERTIP, and it was not.
    #
    # It used to centre on `(low_head + hand_tail) * 0.5` with a fixed
    # 0.42 span -- the LOWER arm's head, which is the elbow. Measured
    # against the live rig that camera covered X -0.909 to -0.489 while
    # the shoulder sits at -0.079 and the middle fingertip at -0.939: it
    # missed the shoulder by 410.4 mm and clipped the fingertip by 29.6.
    # A view called `full_arm` that contains neither end of the arm is
    # worse than no view at all, because the reviewer believes they have
    # seen the shoulder. It is now derived from the two ends it claims.
    shoulder_head = arm.matrix_world @ arm.data.bones[tag + "Shoulder"].head_local
    tips = [b for b in arm.data.bones if b.name.startswith(tag)
            and b.name.endswith("Distal")]
    fingertip = max(
        (arm.matrix_world @ b.tail_local for b in tips),
        key=lambda v: (v - shoulder_head).length,
        default=hand_tail)
    arm_span = (fingertip - shoulder_head).length

    centres = {
        "arm": (shoulder_head + fingertip) * 0.5,
        "hand": (hand_head + hand_tail) * 0.5,
        "seam": hand_head - limb * 0.023,
    }
    spans = {"arm": arm_span * 1.15, "hand": 0.26, "seam": 0.075}

    scene = bpy.context.scene
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"

    cam_data = bpy.data.cameras.new("board_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("board_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    cuffs = [o for o in bpy.data.objects
             if o.type == "MESH" and "cuff" in o.name.lower()]

    # WHAT THE CAMERA ACTUALLY WAS, per view.
    #
    # Every direction and centre here is recomputed from the subject's
    # OWN armature on every run. That is what makes a view called
    # "palm" face the palm on either hand -- and it also means a
    # before/after pair is only camera-matched if both subjects carry
    # the same bones in the same places. Nothing recorded that, so
    # "rendered from the same cameras" was a claim with no evidence
    # under it and a silently moved camera would have looked like a
    # silently changed shape. Recording the numbers makes the two
    # distinguishable afterwards.
    camera_record = {}
    view_landmarks = {}

    # THE LANDMARKS A VIEW NAME CLAIMS, so the claim can be CHECKED.
    # Without these on disk there is nothing a coverage gate could read,
    # and "the full arm view shows the full arm" stays an assertion.
    tip_bone = max(
        (b for b in arm.data.bones
         if b.name.startswith(tag) and b.name.endswith("Distal")),
        key=lambda b: ((arm.matrix_world @ b.tail_local)
                       - shoulder_head).length,
        default=arm.data.bones[tag + "Hand"])

    def current_landmarks():
        """Where the landmarks are RIGHT NOW, pose included.

        A POSED VIEW MUST BE CHECKED AGAINST POSED LANDMARKS. `flexion`
        rotates the Hand bone 45 degrees, and handing the coverage gate
        rest-pose points would let it pass a frame whose subject had
        swung out of it -- the gate would agree with a record instead of
        with the picture, which is the exact failure mode it exists to
        end. So this is evaluated per shot from the POSE bones, not read
        once from the rest armature.
        """
        pb = arm.pose.bones
        w = arm.matrix_world
        return {
            "shoulder": list(w @ pb[tag + "Shoulder"].head),
            "deltoid": list(w @ pb[tag + "UpperArm"].head),
            "elbow": list(w @ pb[tag + "LowerArm"].head),
            "wrist": list(w @ pb[tag + "Hand"].head),
            "fingertip": list(w @ pb[tip_bone.name].tail),
        }

    landmarks = current_landmarks()

    def shoot(name, direction, framing, clay=True):
        cam_data.ortho_scale = spans[framing]
        target = centres[framing]
        cam.location = target + direction * 1.4
        cam.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
        scene.display.shading.color_type = "SINGLE" if clay else "TEXTURE"
        scene.display.shading.single_color = (0.72, 0.70, 0.68)
        path = out_dir / (name + ".png")
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        # A RECEIPT IS NOT A WITNESS. `render()` reports nothing when it
        # writes somewhere else, so the file is checked where the board
        # says it is -- otherwise the sentinel and the exit code both
        # attest to images the report cannot point at.
        if not path.is_file():
            raise SystemExit(
                "REFUSED: the render of %r did not land at %s. Blender "
                "resolved the output path elsewhere, and a board whose "
                "images are not where its report says they are is not "
                "evidence of anything." % (name, path))
        view_landmarks[name] = current_landmarks()
        camera_record[name] = {
            "framing": framing,
            "ortho_scale": round(float(cam_data.ortho_scale), 9),
            "location": [round(float(c), 9) for c in cam.location],
            "rotation_euler": [round(float(c), 9) for c in cam.rotation_euler],
            "target": [round(float(c), 9) for c in target],
            "direction": [round(float(c), 9) for c in direction],
            "shading": "SINGLE" if clay else "TEXTURE",
            "resolution": [int(scene.render.resolution_x),
                           int(scene.render.resolution_y)],
        }
        return path.name

    # THERE MAY BE NO CUFF TO HIDE, and saying so beats rendering two
    # identical images under two names. Lord Z has no garment mesh at
    # all: PC1 delivered body, two eyes, two tooth strips and a tongue,
    # and `lb_matclass` names colour classes on ONE mesh -- a colour
    # class is not an item. So the cuff-hidden and cuff-visible views
    # would be the same picture, and the join has to stand entirely on
    # its own, which is the stricter case rather than the weaker one.
    concealment = {"cuff_meshes": [c.name for c in cuffs],
                   "available": bool(cuffs)}
    made = []
    for name, (which, framing) in VIEWS.items():
        if name in ("seam_cuff_hidden", "seam_cuff_visible") and not cuffs:
            concealment.setdefault("skipped", []).append(name)
            continue
        if name == "seam_cuff_hidden":
            for c in cuffs:
                c.hide_render = True
        elif name == "seam_cuff_visible":
            for c in cuffs:
                c.hide_render = False
        made.append(shoot(name, dirs[which], framing))
    if not cuffs:
        made.append(shoot("seam_close_up", dirs["radial"], "seam"))
        concealment["instead"] = (
            "one seam close-up. Concealment could not be demonstrated "
            "either way, so the join is shown unconcealed -- which is "
            "what the contract requires it to survive anyway.")
    made.append(shoot("textured_three_quarter", dirs["three_quarter"],
                      "hand", clay=False))

    # THE MATCHED TEXTURED HALF OF THE REVIEW SET. Same camera, same
    # framing, same subject, same run -- only `color_type` differs, so
    # a difference between the pair is the treatment and nothing else.
    # This is the trap `s9_board` fell into from the other side, where
    # clay was applied to the candidate while the master rendered
    # textured and the resulting "clay comparison" compared two
    # treatments of two subjects.
    for name, (which, framing) in REVIEW_VIEWS.items():
        made.append(shoot(name + "_textured", dirs[which], framing,
                          clay=False))

    # DEFORMATION. The armature is posed; no geometry is edited.
    bpy.context.view_layer.objects.active = arm
    for name, (bone, ax, deg) in POSES.items():
        bpy.ops.object.mode_set(mode="POSE")
        for pb in arm.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)
        if bone:
            pb = arm.pose.bones[tag + bone]
            rot = [0.0, 0.0, 0.0]
            rot["xyz".index(ax)] = math.radians(deg)
            pb.rotation_euler = rot
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        made.append(shoot(name, dirs["radial"], "hand"))

    # THE COVERAGE GATE. A numeric PASS is still not an appearance PASS,
    # but a view that does not contain the region its NAME claims is not
    # a matter of taste and it fails here rather than being explained in
    # a caption afterwards.
    coverage = {}
    for name, cam in camera_record.items():
        claims = RC.claims_for(name)
        if claims is None:
            coverage[name] = ["UNCLAIMED: no entry in VIEW_CLAIMS, so what "
                              "this view name promises is unstated"]
            continue
        coverage[name] = RC.coverage_refusals(
            name, cam, claims, view_landmarks.get(name, landmarks))
    report_coverage = {k: v for k, v in coverage.items() if v}

    report = {
        "schema": "af-wrist-attachment-board/1",
        "subject": subject.as_posix(),
        "side": side,
        "topology_at_render": topo,
        "concealment": concealment,
        "views": made,
        "review_pairs": {name: {"clay": name + ".png",
                                "textured": name + "_textured.png"}
                         for name in REVIEW_VIEWS},
        "cameras": camera_record,
        "landmarks": {k: [round(float(c), 6) for c in v]
                      for k, v in landmarks.items()},
        "landmarks_per_view": {
            view: {k: [round(float(c), 6) for c in v] for k, v in lm.items()}
            for view, lm in view_landmarks.items()},
        "landmarks_note": (
            "`landmarks` is the REST pose. `landmarks_per_view` is where they "
            "were when each frame was taken, and it is what the coverage gate "
            "used -- a posed view checked against rest points can pass a frame "
            "its subject has swung out of."),
        "coverage_refusals": report_coverage,
        "poses": {k: {"bone": v[0], "axis": v[1], "degrees": v[2]}
                  for k, v in POSES.items()},
        "what_this_is_not": (
            "not an approval. Gary judges appearance; this proves only "
            "that the views exist and were taken of ONE connected shell."),
    }
    (out_dir / "board.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"views": len(made), "topology": topo,
                      "coverage_refusals": len(report_coverage)}))
    if report_coverage:
        for name, reasons in sorted(report_coverage.items()):
            for reason in reasons:
                print("REFUSED: " + reason)
        raise SystemExit(
            "REFUSED: %d view(s) do not contain the region their name "
            "claims. A board whose `full_arm` holds no shoulder tells the "
            "reviewer they have seen one." % len(report_coverage))
    print("<<<ATTACHMENT_BOARD_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
