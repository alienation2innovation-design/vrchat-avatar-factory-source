"""Posed comparison boards on a camera that cannot hide the change.

Consumes `factory.motion.poseboards` for the rendering vocabulary and
the fixed matched camera. Reuses `c11_boards` for Workbench settings /
ortho camera / tile compose, `arm_sweep` for arm posing (so the board
strikes the same poses the measuring harness measures), and
`rigboards` for bone-overlay projection. A third independent renderer
would be a defect.

Blender is capacity 1 and belongs to the Lead: this module is written
so the pure vocabulary stays testable without `bpy`, and the Lead runs
the real renders.

Run (Lead only):
    blender -b <blend> -P blender_scripts/authoring/motion/posed_boards.py \\
        -- --set columns_file=<json> --set out_dir=<dir> ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.motion import poseboards as vocab  # noqa: E402

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = None
    Vector = None

# Re-exports so callers and the unit suite can pin the fixed window
# without importing c11.
STAGE = "posed_boards"
SPAN = vocab.BODY_ORTHO_SCALE_M
TARGET_Z = vocab.BODY_TARGET_Z_M
POSE_ROWS = vocab.BOARD_POSE_ROWS
VIEWS = dict(vocab.BODY_VIEWS)
HAND_VIEWS = {
    name: (angles["yaw_deg"], angles["pitch_deg"])
    for name, angles in vocab.HAND_CAMERA["views"].items()
}


def _fixed_body_camera(boards, yaw_deg: float, pitch_deg: float = 0.0):
    """The same orthographic window for every column and every pose."""
    return boards._camera(
        Vector((0.0, 0.0, TARGET_Z)), yaw_deg, SPAN, pitch_deg=pitch_deg)


def _fixed_hand_camera(boards, target, view: str):
    cam = vocab.camera_for_hand(view)
    return boards._camera(
        target, cam["yaw_deg"], cam["ortho_scale_m"],
        pitch_deg=cam["pitch_deg"], slab=cam["slab_m"])


def _apply_arm_pose(arm_sweep, anatomy, armature, sweep_id: str,
                    mirror, reference: str):
    """Strike one named arm pose exactly as `arm_sweep.run` strikes it."""
    moves = arm_sweep.POSES[sweep_id]
    for side in anatomy.sides:
        chain = anatomy.arm(side)
        for role, axis, degrees in moves:
            bone = arm_sweep._bone(armature, chain[role])
            if bone is None:
                continue
            if axis == "FLEXION":
                resolved = arm_sweep._flexion_move(anatomy, side, degrees)
                if resolved is not None:
                    arm_sweep._rotate_about(bone, resolved[0], resolved[1])
                continue
            if side == reference:
                arm_sweep._rotate(bone, axis, degrees)
                continue
            mirrored = mirror.get((side, role, axis))
            if mirrored is None:
                continue
            arm_sweep._rotate_about(bone, mirrored["axis"], -degrees)


def _apply_gesture(armature, closed_digits, bends, sides, joints,
                   full_curl):
    """Close named digits the way `c4_hand_pose_probe._apply_pose` does.

    Bend axes come from the probe's discovery; angles from FULL_CURL.
    Digits not in `closed_digits` stay at rest.
    """
    import math

    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "XYZ"
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)
    for side in sides:
        for digit in closed_digits:
            bend = bends.get((side, digit))
            if not bend or not bend.get("axis"):
                continue
            index = "XYZ".index(bend["axis"])
            for joint in joints:
                pose_bone = armature.pose.bones.get(side + digit + joint)
                if pose_bone is None:
                    continue
                euler = [0.0, 0.0, 0.0]
                euler[index] = (math.radians(full_curl[joint])
                                * bend["sign"])
                pose_bone.rotation_euler = euler
    bpy.context.view_layer.update()


def _hand_target(armature, side: str = "Left"):
    wrist = armature.pose.bones.get(f"{side}Hand")
    tip = armature.pose.bones.get(f"{side}MiddleDistal")
    if wrist is None:
        return Vector((0.0, 0.0, 1.2))
    if tip is None:
        return wrist.head.copy()
    return (wrist.head + tip.tail) * 0.5


def _overlay_bones(rigboards, shaded, rig, cam, extent, px):
    """Project the armature through the same camera the shaded pass used."""
    return rigboards.bone_overlay(shaded, rig, cam, extent, px)


def _column(boards, arm_sweep, motion_common, common, rigboards,
            blend: Path, names, out_dir: Path, tag: str, avatar_id: str,
            poses, views) -> dict:
    """Every pose × view for one candidate, on the fixed cameras."""
    subjects = boards._open(blend, names)
    armature = common.armature_of(bpy.data.objects)
    anatomy = motion_common.Anatomy.load(avatar_id, REPO_ROOT)
    reference = anatomy.sides[0]
    mirror = arm_sweep._mirror_plan(anatomy, armature, reference)

    # Bend-axis discovery for hand gestures — same machinery c4/c11 use.
    from blender_scripts.authoring.lb_correct import c4_hand_pose_probe as probe

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bends = {}
    for side in anatomy.sides:
        for digit in anatomy.digits:
            bends[(side, digit)] = probe._find_bend(armature, side, digit)

    written = {}
    for pose_id in poses:
        entry = vocab.resolve_pose(pose_id)
        arm_sweep._clear(armature)
        kind = entry["kind"]

        if kind in ("arm", "wrist"):
            if kind == "arm":
                _apply_arm_pose(arm_sweep, anatomy, armature,
                                entry["source"], mirror, reference)
            # wrist.neutral: clear only — no moves.
            bpy.context.view_layer.update()
            for view, (yaw, pitch) in views.items():
                cam = _fixed_body_camera(boards, yaw, pitch)
                path = out_dir / f"posed_{tag}_{pose_id}_{view}.png"
                written[(pose_id, view)] = boards._render(path)
                # Overlay is available to the Lead; not required for the
                # tile path itself. Kept as a named hook onto rigboards.
                _ = cam, rigboards

        elif kind in ("gesture", "opposition", "hand_view"):
            gesture = entry.get("gesture", "open")
            if kind == "opposition":
                closed = list(entry["probe"]["closed"])
                # Opposed-thumb probes still curl the named closed set;
                # real opposition angles are the hand lane's to author.
            else:
                closed = vocab.gesture_closed_digits(
                    gesture, anatomy.digits)
            _apply_gesture(armature, closed, bends, anatomy.sides,
                           probe.JOINTS, probe.FULL_CURL)
            target = _hand_target(armature, anatomy.sides[0])
            if kind == "hand_view":
                view_names = (entry["view"],)
            else:
                view_names = ("dorsal", "palmar", "edge")
            for view in view_names:
                _fixed_hand_camera(boards, target, view)
                path = out_dir / f"posed_{tag}_{pose_id}_{view}.png"
                written[(pose_id, view)] = boards._render(path)

        else:  # pragma: no cover — vocabulary is closed
            raise ValueError(f"unhandled pose kind {kind!r}")

    arm_sweep._clear(armature)
    bpy.ops.object.mode_set(mode="OBJECT")
    return written


def main() -> None:  # pragma: no cover - Lead runs this under Blender
    if bpy is None:
        raise SystemExit("REFUSED: bpy is required to render posed boards")

    from blender_scripts.authoring.lb_correct import c11_boards as boards
    from blender_scripts.authoring.lb_correct import common
    from blender_scripts.authoring.lb_rig import rigboards
    from blender_scripts.authoring.motion import arm_sweep
    from blender_scripts.authoring.motion import common as motion_common

    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    board_dir = common.guard_output(
        Path(job.get("board_dir", out_dir / "pose_boards")))
    board_dir.mkdir(parents=True, exist_ok=True)
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))

    columns = job.get("columns")
    if isinstance(columns, str):
        columns = json.loads(columns)
    if not columns and job.get("columns_file"):
        columns = json.loads(
            Path(job["columns_file"]).read_text(encoding="utf-8"))
    if not columns:
        raise SystemExit(
            "REFUSED: no columns. Pass --set columns_file=<path to a JSON "
            "object mapping tag -> blend path>. Expected tags include "
            f"{list(vocab.COMPARISON_COLUMNS)}.")

    poses = list(job.get("poses") or POSE_ROWS)
    view_names = list(job.get("views") or VIEWS)
    views = {v: VIEWS[v] for v in view_names if v in VIEWS}

    names = common.quest.MESH_ORDER
    grid, present, missing = {}, [], []
    for tag, path in columns.items():
        blend = Path(path)
        if not blend.is_file():
            missing.append({"tag": tag, "path": str(blend)})
            continue
        present.append(tag)
        for key, value in _column(
                boards, arm_sweep, motion_common, common, rigboards,
                blend, names, board_dir, tag, avatar_id, poses,
                views).items():
            grid[(tag, key[0], key[1])] = value

    # Body-pose sheets: one contact sheet per body view.
    body_poses = [p for p in poses
                  if vocab.resolve_pose(p)["subject"] == "body"]
    hand_poses = [p for p in poses
                  if vocab.resolve_pose(p)["subject"] == "hand"]

    sheets = {}
    for view in views:
        layout = vocab.sheet_layout(body_poses, present, view)
        cells = {(tag, pose): grid.get((tag, pose, view))
                 for tag in present for pose in body_poses}
        sheets[f"body_{view}"] = boards._compose(
            cells, body_poses, present,
            board_dir / f"posed_body_{view}.png")
        sheets[f"body_{view}"]["layout"] = layout

    for view in ("dorsal", "palmar", "edge"):
        layout = vocab.sheet_layout(hand_poses, present, view)
        cells = {(tag, pose): grid.get((tag, pose, view))
                 for tag in present for pose in hand_poses}
        # Skip empty sheets when no hand tile was written for this view.
        if not any(cells.values()):
            continue
        sheets[f"hand_{view}"] = boards._compose(
            cells, hand_poses, present,
            board_dir / f"posed_hand_{view}.png")
        sheets[f"hand_{view}"]["layout"] = layout

    vocabulary_path = board_dir / "pose_vocabulary.json"
    vocabulary_path.write_text(
        json.dumps(vocab.pose_vocabulary_document(), indent=2,
                   sort_keys=True) + "\n",
        encoding="utf-8")

    report = {
        "stage": STAGE,
        "wave": "AF-W2",
        "avatar_id": avatar_id,
        "board_dir": str(board_dir),
        "columns": {t: str(columns[t]) for t in present},
        "missing_columns": missing,
        "poses": poses,
        "views": list(views),
        "camera": vocab.camera_report(),
        "sheets": sheets,
        "tiles": len(grid),
        "vocabulary": str(vocabulary_path),
        "reuse": {
            "c11_boards": "render settings, camera, compose",
            "arm_sweep": "arm pose application + mirror/FLEXION",
            "rigboards": "bone_overlay projection hook",
            "c4_hand_pose_probe": "gesture bend axes + FULL_CURL",
            "factory.motion.poseboards": "vocabulary + fixed framing",
        },
        "approves": "Nothing. These are pictures. Whether the silhouette "
                    "is right is Gary's judgement, in person.",
    }
    common.write_json(board_dir / "posed_boards.json", report)
    common.announce({"stage": STAGE, "ok": True,
                     "board_dir": str(board_dir),
                     "columns": present, "missing": missing,
                     "poses": poses, "views": list(views),
                     "tiles": len(grid)})


if __name__ == "__main__":
    main()
