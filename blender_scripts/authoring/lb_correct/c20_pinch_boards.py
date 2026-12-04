"""Pinch / grip / object_hold silhouette boards on a camera that cannot hide θ.

Consumes `factory.motion.pinchboards` for the probe vocabulary, curl
tables and the fixed matched hand camera. Reuses `c11_boards` for
Workbench settings / ortho camera / tile compose. A third independent
renderer would be a defect.

Blender is capacity 1 and belongs to the Lead: this module is written
so the pure vocabulary stays testable without `bpy`, and the Lead runs
the real renders. Columns are per-θ blends (or any tagged blend map);
rows are the three opposition probes.

Run (Lead only):
    blender -b <any.blend> -P \\
        blender_scripts/authoring/motion/pinch_boards.py -- \\
        --set columns_file=<json tag->blend> --set out_dir=<dir> \\
        --set avatar_id=lord-zyvrax
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.motion import pinchboards as vocab  # noqa: E402

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = None
    Vector = None

STAGE = "c20_pinch_boards"
SPAN = vocab.HAND_ORTHO_SCALE_M
SLAB = vocab.HAND_SLAB_M
PROBE_ROWS = vocab.OPPOSITION_PROBES
HAND_VIEWS = {
    name: (angles["yaw_deg"], angles["pitch_deg"])
    for name, angles in vocab.HAND_VIEWS.items()
}


def _fixed_hand_camera(boards, target, view: str):
    """The same orthographic window for every θ column and every probe."""
    cam = vocab.camera_for_hand(view)
    return boards._camera(
        target, cam["yaw_deg"], cam["ortho_scale_m"],
        pitch_deg=cam["pitch_deg"], slab=cam["slab_m"])


def _clear(armature):  # pragma: no cover - needs bpy
    for bone in armature.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)


def _hand_target(armature, side: str = "Left"):
    wrist = armature.pose.bones.get(f"{side}Hand")
    tip = armature.pose.bones.get(f"{side}MiddleDistal")
    if wrist is None:
        return Vector((0.0, 0.0, 1.2))
    if tip is None:
        return wrist.head.copy()
    return (wrist.head + tip.tail) * 0.5


def _pose_digit(anatomy, armature, side, digit, curl_table, bend):
    """Apply one digit's curl table about the discovered bend axis."""
    if not bend or not bend.get("axis"):
        return
    index = "XYZ".index(bend["axis"])
    for joint in anatomy.joints(digit):
        bone = armature.pose.bones.get(
            anatomy.bone(side, digit, joint))
        if bone is None:
            continue
        degrees = float(curl_table.get(joint, 40.0))
        bone.rotation_mode = "XYZ"
        euler = [0.0, 0.0, 0.0]
        euler[index] = math.radians(degrees) * bend["sign"]
        bone.rotation_euler = euler


def _apply_opposition(anatomy, armature, side, probe, bends):
    """Strike one opposition probe with the board's curl tables.

    Matches the measuring harness shape (thumb + every finger on the
    side) so the silhouette shows the pose the sweep measures. Rest
    opposition θ lives in the blend the Lead authored at that θ —
    this stage does not re-author bones.
    """
    thumb_curl, finger_curl = vocab.probe_curl_table(probe)
    digits = list(anatomy.digits_on(side))
    if not digits:
        return
    thumb = digits[0]
    fingers = digits[1:]
    _pose_digit(anatomy, armature, side, thumb, thumb_curl,
                bends.get((side, thumb)))
    for digit in fingers:
        _pose_digit(anatomy, armature, side, digit, finger_curl,
                    bends.get((side, digit)))


def _column(boards, motion_common, common, probe_mod,
            blend: Path, names, out_dir: Path, tag: str,
            avatar_id: str, probes, views, side: str) -> dict:
    """Every probe × view for one θ/candidate column, fixed camera."""
    subjects = boards._open(blend, names)
    armature = common.armature_of(bpy.data.objects)
    anatomy = motion_common.Anatomy.load(avatar_id, REPO_ROOT)

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bends = {}
    for dig_side in anatomy.sides:
        for digit in anatomy.digits:
            bends[(dig_side, digit)] = probe_mod._find_bend(
                armature, dig_side, digit)

    written = {}
    for probe in probes:
        _clear(armature)
        _apply_opposition(anatomy, armature, side, probe, bends)
        bpy.context.view_layer.update()
        target = _hand_target(armature, side)
        for view in views:
            _fixed_hand_camera(boards, target, view)
            path = out_dir / f"pinch_{tag}_{probe}_{view}.png"
            written[(probe, view)] = boards._render(path)

    _clear(armature)
    bpy.ops.object.mode_set(mode="OBJECT")
    return written


def main() -> None:  # pragma: no cover - Lead runs this under Blender
    if bpy is None:
        raise SystemExit("REFUSED: bpy is required to render pinch boards")

    from blender_scripts.authoring.lb_correct import c11_boards as boards
    from blender_scripts.authoring.lb_correct import common
    from blender_scripts.authoring.lb_correct import (
        c4_hand_pose_probe as probe_mod,
    )
    from blender_scripts.authoring.motion import common as motion_common

    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    board_dir = common.guard_output(
        Path(job.get("board_dir", out_dir / "pinch_boards")))
    board_dir.mkdir(parents=True, exist_ok=True)
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))
    side = str(job.get("side", "Left"))

    columns = job.get("columns")
    if isinstance(columns, str):
        columns = json.loads(columns)
    if not columns and job.get("columns_file"):
        columns = json.loads(
            Path(job["columns_file"]).read_text(encoding="utf-8"))
    if not columns:
        raise SystemExit(
            "REFUSED: no columns. Pass --set columns_file=<path to a JSON "
            "object mapping tag -> blend path>. For the θ ablation, tags "
            f"are typically {list(vocab.ablation_columns())}.")

    probes = list(job.get("probes") or PROBE_ROWS)
    view_names = list(job.get("views") or HAND_VIEWS)
    views = [v for v in view_names if v in HAND_VIEWS]
    if not views:
        raise SystemExit(f"REFUSED: no valid views in {view_names!r}")

    names = common.quest.MESH_ORDER
    grid, present, missing = {}, [], []
    for tag, path in columns.items():
        blend = Path(path)
        if not blend.is_file():
            missing.append({"tag": tag, "path": str(blend)})
            continue
        present.append(tag)
        for key, value in _column(
                boards, motion_common, common, probe_mod,
                blend, names, board_dir, tag, avatar_id, probes,
                views, side).items():
            grid[(tag, key[0], key[1])] = value

    sheets = {}
    for view in views:
        layout = vocab.sheet_layout(probes, present, view)
        cells = {(tag, probe): grid.get((tag, probe, view))
                 for tag in present for probe in probes}
        if not any(cells.values()):
            continue
        sheets[view] = boards._compose(
            cells, probes, present,
            board_dir / f"pinch_silhouette_{view}.png")
        sheets[view]["layout"] = layout

    vocabulary_path = board_dir / "pinch_vocabulary.json"
    vocabulary_path.write_text(
        json.dumps(vocab.pinch_vocabulary_document(), indent=2,
                   sort_keys=True) + "\n",
        encoding="utf-8")

    plan_path = board_dir / "silhouette_sheet_plan.json"
    plan = vocab.silhouette_sheet_plan(
        probes=probes, views=views)
    # Record the columns that actually rendered, not only the ideal plan.
    plan["rendered_columns"] = list(present)
    plan["missing_columns"] = missing
    plan["silhouette_sheet_recorded"] = bool(sheets)
    plan_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    report = {
        "stage": STAGE,
        "wave": "zx-pinch-boards",
        "avatar_id": avatar_id,
        "side": side,
        "board_dir": str(board_dir),
        "columns": {t: str(columns[t]) for t in present},
        "missing_columns": missing,
        "probes": probes,
        "views": views,
        "camera": vocab.camera_report(),
        "sheets": {name: {"path": sheets[name].get("path",
                              str(board_dir / f"pinch_silhouette_{name}.png")),
                          "layout": sheets[name].get("layout")}
                   for name in sheets},
        "tiles": len(grid),
        "vocabulary": str(vocabulary_path),
        "silhouette_sheet_plan": str(plan_path),
        "silhouette_sheet_recorded": bool(sheets),
        "reuse": {
            "c11_boards": "render settings, camera, compose",
            "c4_hand_pose_probe": "bend-axis discovery",
            "factory.motion.pinchboards": "vocabulary + curl + framing",
        },
        "approves": "Nothing. These are pictures. Whether opposition "
                    "looks right is Gary's judgement, in person.",
    }
    common.write_json(board_dir / "pinch_boards.json", report)
    common.announce({"stage": STAGE, "ok": True,
                     "board_dir": str(board_dir),
                     "columns": present, "missing": missing,
                     "probes": probes, "views": views,
                     "tiles": len(grid),
                     "silhouette_sheet_recorded": bool(sheets)})


if __name__ == "__main__":
    main()
