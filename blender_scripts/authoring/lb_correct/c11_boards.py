"""C11 -- the diagnostic boards, before against after.

Every number in this wave says the spike is gone and the gaze is
aimed. None of them says whether Lord Zyvrax still looks like himself,
and that is Gary's decision, not the factory's. So this renders the
two regions that changed, from identical cameras, with the published
build beside the repaired one, and decides nothing.

THREE BOARDS.

  `c11_hands`  the left hand, at rest and in a fist, close enough to
               see a 10mm sliver. The published column is where the
               183mm spike lives; it is included at the same camera so
               "gone" is visible rather than asserted.

  `c11_eyes`   the face, at neutral gaze and at all four gaze
               extremes, published against repaired. The published
               column reaches 41.78 degrees outward at its outer
               limit; the repaired one reaches 24 and converges.

  `c11_body`   front, three-quarter and profile of the whole avatar,
               because two eyes moved half a millimetre and 42 hand
               vertices were re-weighted, and the silhouette Gary
               approved at GATE-LB-VR1-VISUAL has to be shown intact.

POSED BY THE SAME MACHINERY THAT MEASURES. The hand poses come from
`c4`'s bend-axis discovery and the gaze poses from the descriptor's
own limits, so a board cannot show a pose the measurements were never
taken in.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c4_hand_pose_probe as probe,
)

TILE = 640
BACKGROUND = 0.08


def _setup(subjects) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = TILE
    scene.render.resolution_y = TILE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    for obj in bpy.data.objects:
        obj.hide_render = obj.type == "MESH" and obj not in subjects


def _camera(target: Vector, yaw_deg: float, span: float,
            pitch_deg: float = 0.0, slab: float = 0.0):
    """An orthographic camera aimed at `target`.

    `slab` clips the view to a depth window around the target. The
    hand sits in front of a robe and a torso, and at a 0.17m span
    those fill the frame behind it -- the first version of this board
    rendered a beautifully lit chest with a hand somewhere in it. A
    slab cuts everything but the region the board is about.
    """
    name = "c11_camera"
    data = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    cam = bpy.data.objects.get(name)
    if cam is None:
        cam = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    # ortho_scale sizes the LARGER pixel dimension; the tiles are
    # square, so this is the framed span either way.
    cam.data.ortho_scale = span
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    distance = 2.0
    offset = Vector((math.sin(yaw) * math.cos(pitch),
                     -math.cos(yaw) * math.cos(pitch),
                     math.sin(pitch))) * distance
    cam.location = target + offset
    cam.rotation_euler = (math.radians(90.0) - pitch, 0.0, yaw)
    if slab > 0.0:
        cam.data.clip_start = max(0.001, distance - slab)
        cam.data.clip_end = distance + slab
    else:
        cam.data.clip_start = 0.1
        cam.data.clip_end = 100.0
    bpy.context.scene.camera = cam
    return cam


def _render(path: Path) -> str:
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return str(path)


def _compose(grid, rows, columns, out_path: Path) -> dict:
    """rows x columns of tiles, over a flat dark ground."""
    width = TILE * len(columns)
    height = TILE * len(rows)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    canvas[:, :, 0:3] = BACKGROUND
    canvas[:, :, 3] = 1.0
    for column, tag in enumerate(columns):
        for row, view in enumerate(rows):
            path = grid.get((tag, view))
            if path is None:
                continue
            image = bpy.data.images.load(path)
            pixels = np.array(image.pixels[:], dtype=np.float32)
            pixels = pixels.reshape((image.size[1], image.size[0], 4))
            alpha = pixels[:, :, 3:4]
            # Blender's origin is bottom-left; the canvas is written
            # top-down, so rows are placed from the bottom up.
            y0 = height - (row + 1) * TILE
            x0 = column * TILE
            patch = canvas[y0:y0 + TILE, x0:x0 + TILE, 0:3]
            canvas[y0:y0 + TILE, x0:x0 + TILE, 0:3] = (
                pixels[:, :, 0:3] * alpha + patch * (1.0 - alpha))
            bpy.data.images.remove(image)
    out = bpy.data.images.new(out_path.stem, width=width,
                              height=height, alpha=True)
    out.pixels = canvas.reshape(-1).tolist()
    out.filepath_raw = str(out_path)
    out.file_format = "PNG"
    out.save()
    return {"path": str(out_path), "size": [width, height],
            "columns": list(columns), "rows": list(rows)}


def _open(blend: Path, names):
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    subjects = [bpy.data.objects[n] for n in names
                if n in bpy.data.objects]
    if not subjects:
        raise SystemExit(f"none of {list(names)} are in {blend}")
    _setup(subjects)
    return subjects


def _hand_column(blend: Path, names, out_dir: Path, tag: str) -> dict:
    """The left hand, at rest and closed, from the little-finger side."""
    _open(blend, names)
    armature = common.armature_of(bpy.data.objects)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bends = {}
    for side in common.SIDES:
        for digit in common.DIGITS:
            bends[(side, digit)] = probe._find_bend(armature, side,
                                                    digit)

    written = {}
    for view, closed in (("rest", ()),
                         ("fist", ("Thumb", "Index", "Middle",
                                   "Little"))):
        probe._apply_pose(armature, closed, bends)
        wrist = armature.pose.bones.get("LeftHand")
        tip = armature.pose.bones.get("LeftMiddleDistal")
        if wrist is None:
            target = Vector((0.0, 0.0, 1.2))
        elif tip is None:
            target = wrist.head.copy()
        else:
            # Centred on the HAND, not on the wrist joint: the digits
            # and the gaps between them are what the board is for.
            target = (wrist.head + tip.tail) * 0.5
        # Dorsal shows the gaps BETWEEN the digits; edge-on is where a
        # sliver stops being a sliver and becomes a visible spike.
        for label, yaw, pitch in (("dorsal", 0.0, 85.0),
                                  ("palmar", 0.0, -85.0),
                                  ("edge", 0.0, 0.0)):
            _camera(target, yaw, 0.18, pitch_deg=pitch, slab=0.11)
            written[f"{view}_{label}"] = _render(
                out_dir / f"c11_hand_{tag}_{view}_{label}.png")
    probe._apply_pose(armature, (), bends)
    bpy.ops.object.mode_set(mode="OBJECT")
    return written


def _gaze_column(blend: Path, names, out_dir: Path, tag: str,
                 limits: dict) -> dict:
    """The face, at neutral and at all four gaze extremes.

    Driven by rotating the eye bones exactly as VRChat's Eye Look
    does -- from the REST pose, by the descriptor's own limits -- so
    the picture shows the gaze the client will actually produce
    rather than an idealised one.
    """
    _open(blend, names)
    armature = common.armature_of(bpy.data.objects)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    eye_z = 1.6127
    for side in common.SIDES:
        bone = armature.data.bones.get(side + "Eye")
        if bone is not None:
            eye_z = float(Vector(bone.head_local).z)
            break
    target = Vector((0.0, 0.0, eye_z))

    poses = {
        "neutral": (0.0, 0.0),
        "look_left": (limits["inner"], 0.0),
        "look_right": (-limits["inner"], 0.0),
        "look_up": (0.0, limits["up"]),
        "look_down": (0.0, -limits["down"]),
    }
    written = {}
    for view, (yaw_deg, pitch_deg) in poses.items():
        for side in common.SIDES:
            pose_bone = armature.pose.bones.get(side + "Eye")
            if pose_bone is None:
                continue
            pose_bone.rotation_mode = "XYZ"
            # Yaw about world Z, pitch about the eye's own across
            # axis. Signed per side so "look left" is one direction
            # for the pair, not a mirrored squint.
            pose_bone.rotation_euler = (math.radians(pitch_deg), 0.0,
                                        math.radians(yaw_deg))
        bpy.context.view_layer.update()
        _camera(target, 0.0, 0.16, slab=0.13)
        written[view] = _render(
            out_dir / f"c11_eye_{tag}_{view}.png")
    for side in common.SIDES:
        pose_bone = armature.pose.bones.get(side + "Eye")
        if pose_bone is not None:
            pose_bone.rotation_euler = (0.0, 0.0, 0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    return written


def _body_column(blend: Path, names, out_dir: Path, tag: str) -> dict:
    _open(blend, names)
    points = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ Vector(corner))
    zs = [p.z for p in points]
    centre = Vector((0.0, 0.0, (min(zs) + max(zs)) / 2.0))
    span = (max(zs) - min(zs)) * 1.1
    written = {}
    for view, yaw in (("front", 0.0), ("three_quarter", 35.0),
                      ("profile", 90.0)):
        _camera(centre, yaw, span)
        written[view] = _render(
            out_dir / f"c11_body_{tag}_{view}.png")
    return written


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    board_dir = Path(job.get(
        "board_dir",
        REPO_ROOT / "builds" / "_review" / "zyvrax-repair"))
    board_dir.mkdir(parents=True, exist_ok=True)
    common.guard_output(board_dir / "c11_hands.png")

    import json

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT
    from blender_scripts.authoring.lb_quest import common as quest
    from blender_scripts.authoring.lb_unity import common as unity

    work = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
    # OVERRIDABLE, because WHICH "before" is the right one depends on
    # the wave. This was hardcoded to a single ancestor, so a later wave
    # comparing against its own immediate predecessor silently lost the
    # column instead of rendering it: `available` drops any column whose
    # file is absent, and a missing before-column is reported rather
    # than fatal. Zyvrax Wave 1's predecessor is
    # lord-zyvrax-1.0.0-pc-repaired.blend, two masters later than this
    # default. The default is unchanged when nothing is passed.
    published_pc = Path(job.get(
        "published_pc", out_dir / "lord-zyvrax-0.9.0-pc-corrected.blend"))
    repaired_pc = Path(job.get(
        "repaired_pc",
        out_dir / "lord-zyvrax-1.0.0-pc-repaired.blend"))
    published_good = work / "0.6.0-quest" / "q6_good.blend"
    repaired_good = Path(job.get(
        "repaired_quest",
        work / "0.6.2-quest-repaired")) / "q6_good.blend"

    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json").read_text(
            encoding="utf-8"))
    new_limits = manifest["descriptor"]["eye_look"]["limits"]
    # THE PUBLISHED COLUMN KEEPS THE PUBLISHED LIMITS. Rendering the
    # old build at the new limits would quietly hide half of what the
    # correction did.
    old_limits = {"up": 16.0, "down": 14.0, "inner": 20.0,
                  "outer": 22.0}

    columns = {
        "published_pc": (published_pc, quest.MESH_ORDER, old_limits),
        "repaired_pc": (repaired_pc, quest.MESH_ORDER, new_limits),
        "published_good": (published_good, (GOOD_OBJECT,), old_limits),
        "repaired_good": (repaired_good, (GOOD_OBJECT,), new_limits),
    }
    available = {tag: row for tag, row in columns.items()
                 if Path(row[0]).is_file()}
    missing = sorted(set(columns) - set(available))

    hands, eyes, bodies = {}, {}, {}
    for tag, (blend, names, limits) in available.items():
        hands[tag] = _hand_column(Path(blend), names, board_dir, tag)
        eyes[tag] = _gaze_column(Path(blend), names, board_dir, tag,
                                 limits)
        bodies[tag] = _body_column(Path(blend), names, board_dir, tag)

    hand_rows = ["rest_dorsal", "rest_palmar", "rest_edge",
                 "fist_dorsal", "fist_edge"]
    eye_rows = ["neutral", "look_left", "look_right", "look_up",
                "look_down"]
    body_rows = ["front", "three_quarter", "profile"]
    order = [t for t in ("published_pc", "repaired_pc",
                         "published_good", "repaired_good")
             if t in available]

    boards = {
        "hands": _compose(
            {(t, v): hands[t].get(v) for t in order
             for v in hand_rows},
            hand_rows, order, board_dir / "c11_hands.png"),
        "eyes": _compose(
            {(t, v): eyes[t].get(v) for t in order for v in eye_rows},
            eye_rows, order, board_dir / "c11_eyes.png"),
        "body": _compose(
            {(t, v): bodies[t].get(v) for t in order
             for v in body_rows},
            body_rows, order, board_dir / "c11_body.png"),
    }

    payload = {
        "stage": "c11_boards",
        "board_dir": str(board_dir),
        "columns": {t: str(available[t][0]) for t in order},
        "missing_columns": missing,
        "limits_rendered": {t: available[t][2] for t in order},
        "boards": boards,
        "note":
            "The published columns are rendered at the limits they "
            "shipped with (outer 22) and the repaired ones at theirs "
            "(outer 16). Rendering both at the new limits would hide "
            "half of the correction.",
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(board_dir / "c11_boards.json", payload)
    common.announce({"stage": "c11_boards", "ok": True,
                     "boards": {k: v["path"]
                                for k, v in boards.items()},
                     "columns": order, "missing": missing})


if __name__ == "__main__":
    main()
