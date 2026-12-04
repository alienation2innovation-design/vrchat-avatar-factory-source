"""Posed comparison boards, on a camera that cannot hide the change.

THE GAP THIS CLOSES. Wave 1 could not deliver posed-arm renders and said
so: the pose names existed in the MEASURING harness
(`blender_scripts/authoring/motion/arm_sweep.py::POSES`) and in no
RENDERING vocabulary at all. `c11_boards` renders bodies, hands and eyes
but has no arm-pose vocabulary; `lb_rig/rigboards.py` has poses but
belongs to a different wave's harness. So the one thing Gary asked to
see -- the arm, posed, before and after -- was the one thing that could
not be produced.

REUSE, NOT A THIRD RENDERER. The render settings, the orthographic
camera, the tile compositor and the scene setup are imported from
`c11_boards`; the poses are applied by `arm_sweep`'s own machinery,
including its mirror plan and its `FLEXION` resolution through the
anatomy contract. A third independent renderer in this tree would be a
defect. More importantly, a board that posed the avatar DIFFERENTLY from
the harness that measures it would be showing a pose nobody measured.

THE CAMERA IS FIXED, AND THAT IS THE ENTIRE POINT OF THE MODULE.
`c11_boards._body_column` frames each column to that column's own mesh
bounds. For Wave 1 that was harmless only by luck -- the wave changed no
height, so the Z extent was identical and the columns happened to share
a camera. Wave 2 lengthens the arm by 141mm. A camera fitted per column
would quietly rescale each candidate until they looked the same size,
which is precisely the comparison being asked for and precisely what
auto-framing destroys.

So `SPAN` and `TARGET_Z` are CONSTANTS. Every column, every pose and
every candidate is rendered through the same orthographic window, and a
limb that got longer is drawn longer. The board records the camera it
used, so the claim is checkable rather than asserted.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import c11_boards as boards  # noqa: E402
from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.motion import arm_sweep  # noqa: E402
from blender_scripts.authoring.motion import common as motion_common  # noqa: E402

STAGE = "c14_pose_boards"

#: THE FIXED WINDOW. Metres. Wide enough for a T-posed Zyvrax with the
#: lengthened arm (fingertip reaches ~0.77m from the midline) and for
#: the full standing height (crown 1.74138m), with margin. It is a
#: CONSTANT so that no candidate can be silently rescaled to match
#: another.
SPAN = 2.10
TARGET_Z = 0.95

#: The poses this board shows, in row order. Every one is a key of
#: `arm_sweep.POSES`, so the board and the measurement harness cannot
#: drift apart.
POSE_ROWS = (
    "arm.tpose",
    "arm.rest",
    "arm.forward",
    "arm.overhead",
    "arm.cross_body",
    "arm.elbow_90",
)

# `back` was added for the Set B arm-length review: a stretched arm
# reads most obviously against the scapula and the hanging fingertip,
# and neither is visible from the three front-facing yaws.
VIEWS = {"front": (0.0, 0.0), "three_quarter": (35.0, 0.0),
         "profile": (90.0, 0.0), "back": (180.0, 0.0)}


def _fixed_camera(yaw_deg: float, pitch_deg: float = 0.0):
    """The same orthographic window for every column and every pose."""
    return boards._camera(Vector((0.0, 0.0, TARGET_Z)), yaw_deg, SPAN,
                          pitch_deg=pitch_deg)


def _apply_pose(anatomy, armature, sweep_id: str, mirror, reference: str):
    """Strike one named pose, exactly as `arm_sweep.run` strikes it."""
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


def _column(blend: Path, names, out_dir: Path, tag: str,
            avatar_id: str, poses, views) -> dict:
    """Every pose x view for one candidate, on the fixed camera."""
    subjects = boards._open(blend, names)
    armature = common.armature_of(bpy.data.objects)
    anatomy = motion_common.Anatomy.load(avatar_id, REPO_ROOT)
    reference = anatomy.sides[0]
    mirror = arm_sweep._mirror_plan(anatomy, armature, reference)

    written = {}
    for sweep_id in poses:
        arm_sweep._clear(armature)
        _apply_pose(anatomy, armature, sweep_id, mirror, reference)
        bpy.context.view_layer.update()
        for view, (yaw, pitch) in views.items():
            _fixed_camera(yaw, pitch)
            safe = sweep_id.replace(".", "_")
            written[(sweep_id, view)] = boards._render(
                out_dir / f"c14_{tag}_{safe}_{view}.png")
    arm_sweep._clear(armature)
    return written


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    board_dir = common.guard_output(
        Path(job.get("board_dir", out_dir / "pose_boards")))
    board_dir.mkdir(parents=True, exist_ok=True)
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))

    # A FILE RATHER THAN AN INLINE BLOB. The columns are a mapping of
    # tag -> blend path, which is far too long and too full of quoting
    # to survive a `--set key=value` round trip intact.
    columns = job.get("columns")
    if isinstance(columns, str):
        columns = json.loads(columns)
    if not columns and job.get("columns_file"):
        columns = json.loads(
            Path(job["columns_file"]).read_text(encoding="utf-8"))
    if not columns:
        raise SystemExit(
            "REFUSED: no columns. Pass --set columns_file=<path to a JSON "
            "object mapping tag -> blend path>. A comparison board with "
            "one column is not a comparison.")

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
        for key, value in _column(blend, names, board_dir, tag,
                                  avatar_id, poses, views).items():
            grid[(tag, key[0], key[1])] = value

    sheets = {}
    for view in views:
        cells = {(tag, pose): grid.get((tag, pose, view))
                 for tag in present for pose in poses}
        sheets[view] = boards._compose(
            cells, poses, present, board_dir / f"c14_poses_{view}.png")

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "avatar_id": avatar_id,
        "board_dir": str(board_dir),
        "columns": {t: str(columns[t]) for t in present},
        "missing_columns": missing,
        "poses": poses,
        "views": list(views),
        "camera": {
            "type": "ORTHO",
            "ortho_scale_m": SPAN,
            "target_z_m": TARGET_Z,
            "fixed": True,
            "why": "SPAN and TARGET_Z are constants, so every column and "
                   "every pose is drawn through the same window. Framing "
                   "each column to its own bounds -- which is what "
                   "c11_boards._body_column does -- would rescale a "
                   "longer arm back to the size of a shorter one and hide "
                   "the exact change this board exists to show.",
        },
        "sheets": sheets,
        "tiles": len(grid),
        "approves": "Nothing. These are pictures. Whether the silhouette "
                    "is right is Gary's judgement, in person.",
    }
    common.write_json(board_dir / "c14_pose_boards.json", report)
    common.announce({"stage": STAGE, "ok": True,
                     "board_dir": str(board_dir),
                     "columns": present, "missing": missing,
                     "poses": poses, "views": list(views),
                     "tiles": len(grid)})


if __name__ == "__main__":
    main()
