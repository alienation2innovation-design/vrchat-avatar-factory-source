"""Posed-board vocabulary: rendering names, fixed cameras, sheet layout.

The Wave-1 Lead could measure arm poses but could not RENDER them:
`arm_sweep.POSES` existed and no rendering vocabulary did. These tests
pin the vocabulary, the matched-camera contract, and the contact-sheet
shape so a limb-length change cannot be hidden by auto-framing.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from factory.motion import poseboards
from factory.motion import sweep as sweep_mod

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Every name the Wave-2 brief requires on a posed board.
REQUIRED_BOARD_POSES = (
    "tpose",
    "neutral",
    "forward_reach",
    "overhead_reach",
    "cross_body_reach",
    "lateral_reach",
    "elbow_90",
    "wrist_neutral",
    "palm",
    "dorsal",
    "open_hand",
    "fist",
    "point",
    "pinch",
    "grip",
    "thumbs_up",
)


# --------------------------------------------------------------------
# Pose vocabulary
# --------------------------------------------------------------------

def test_every_required_pose_is_in_the_rendering_vocabulary():
    missing = [name for name in REQUIRED_BOARD_POSES
               if name not in poseboards.POSE_VOCABULARY]
    assert missing == [], (
        f"rendering vocabulary is missing {missing}; these names exist "
        f"in the brief and must resolve before the Lead can render")


def test_arm_poses_resolve_to_arm_sweep_keys():
    """A board that poses differently from the measuring harness shows
    a pose nobody measured."""
    for name in ("tpose", "neutral", "forward_reach", "overhead_reach",
                 "cross_body_reach", "lateral_reach", "elbow_90"):
        entry = poseboards.resolve_pose(name)
        assert entry["kind"] == "arm"
        assert entry["source"] in sweep_mod.ARM_SWEEPS + sweep_mod.WRIST_SWEEPS
        assert entry["source"] in (
            "arm.tpose", "arm.rest", "arm.forward", "arm.overhead",
            "arm.cross_body", "arm.lateral", "arm.elbow_90",
        )


def test_wrist_neutral_is_an_explicit_rest_wrist_not_a_missing_key():
    entry = poseboards.resolve_pose("wrist_neutral")
    assert entry["kind"] == "wrist"
    assert entry["source"] == "wrist.neutral"
    assert entry["moves"] == []


def test_hand_gestures_resolve_through_known_closed_sets():
    for name, gesture in (("open_hand", "open"), ("fist", "fist"),
                          ("point", "point"), ("thumbs_up", "thumbs_up")):
        entry = poseboards.resolve_pose(name)
        assert entry["kind"] == "gesture"
        assert entry["gesture"] == gesture
        closed = poseboards.gesture_closed_digits(gesture)
        assert isinstance(closed, (list, tuple))


def test_pinch_and_grip_are_opposition_probes_not_vrchat_gestures():
    """HAND-SPECIFICATION: grip/pinch are capability probes; folding
    them into VRChat's eight would lie about what VRChat drives."""
    for name in ("pinch", "grip"):
        entry = poseboards.resolve_pose(name)
        assert entry["kind"] == "opposition"
        assert entry["gesture"] not in sweep_mod.VRCHAT_GESTURES
        assert name in poseboards.OPPOSITION_PROBES


def test_palm_and_dorsal_are_fixed_hand_views_not_bone_poses():
    for name, view in (("palm", "palmar"), ("dorsal", "dorsal")):
        entry = poseboards.resolve_pose(name)
        assert entry["kind"] == "hand_view"
        assert entry["view"] == view
        assert entry["camera"]["fixed"] is True


def test_unknown_pose_raises():
    with pytest.raises(KeyError):
        poseboards.resolve_pose("arm.not_a_real_pose")


def test_vocabulary_document_lists_every_required_pose_and_sources():
    doc = poseboards.pose_vocabulary_document()
    assert doc["schema_version"] == "af-pose-vocabulary/1"
    assert doc["purpose"].startswith("Deterministic render")
    names = [row["id"] for row in doc["poses"]]
    assert names == list(REQUIRED_BOARD_POSES)
    assert doc["camera"]["body"]["fixed"] is True
    assert doc["camera"]["hand"]["fixed"] is True
    assert doc["comparison_columns"] == list(poseboards.COMPARISON_COLUMNS)


# --------------------------------------------------------------------
# Matched camera — the whole point
# --------------------------------------------------------------------

def test_body_camera_is_a_constant_window_not_mesh_bounds():
    cam = poseboards.BODY_CAMERA
    assert cam["fixed"] is True
    assert cam["type"] == "ORTHO"
    assert cam["ortho_scale_m"] == poseboards.BODY_ORTHO_SCALE_M
    assert cam["target_m"] == [0.0, 0.0, poseboards.BODY_TARGET_Z_M]
    assert "bounds" not in cam
    assert "auto" not in json.dumps(cam).lower()


def test_framing_is_identical_across_candidates_with_different_extents():
    """Auto-framing on Z extent is the c11 trap. A longer arm must not
    produce a different ortho_scale or target."""
    short = {"width_m": 0.55, "height_m": 1.74, "arm_reach_m": 0.63}
    long = {"width_m": 0.55, "height_m": 1.74, "arm_reach_m": 0.77}
    a = poseboards.camera_for_body(short)
    b = poseboards.camera_for_body(long)
    assert a == b
    assert poseboards.framing_invariant(a, b) is True
    assert a["ortho_scale_m"] == poseboards.BODY_ORTHO_SCALE_M


def test_framing_invariant_rejects_a_rescaled_camera():
    base = poseboards.camera_for_body({"arm_reach_m": 0.63})
    cheated = dict(base)
    cheated["ortho_scale_m"] = base["ortho_scale_m"] * 1.1
    assert poseboards.framing_invariant(base, cheated) is False


def test_hand_camera_reuses_c11_fixed_span_not_per_hand_bounds():
    cam = poseboards.HAND_CAMERA
    assert cam["fixed"] is True
    assert cam["ortho_scale_m"] == 0.18
    assert cam["slab_m"] == 0.11
    assert cam["views"]["dorsal"]["pitch_deg"] == 85.0
    assert cam["views"]["palmar"]["pitch_deg"] == -85.0


def test_camera_report_records_why_the_window_is_fixed():
    report = poseboards.camera_report()
    assert report["body"]["fixed"] is True
    assert report["hand"]["fixed"] is True
    assert "c11_boards._body_column" in report["why"]
    assert "rescale" in report["why"].lower() or "hidden" in report["why"].lower()


# --------------------------------------------------------------------
# Contact sheet layout
# --------------------------------------------------------------------

def test_comparison_columns_are_before_current_final():
    assert poseboards.COMPARISON_COLUMNS == (
        "before", "current_wave", "final_candidate")


def test_sheet_layout_is_rows_of_poses_by_columns_of_candidates():
    layout = poseboards.sheet_layout(
        poses=("tpose", "forward_reach"),
        columns=("before", "final_candidate"),
        view="front",
    )
    assert layout["rows"] == ["tpose", "forward_reach"]
    assert layout["columns"] == ["before", "final_candidate"]
    assert layout["view"] == "front"
    assert layout["tile_count"] == 4
    assert layout["cells"] == [
        {"column": "before", "row": "tpose"},
        {"column": "final_candidate", "row": "tpose"},
        {"column": "before", "row": "forward_reach"},
        {"column": "final_candidate", "row": "forward_reach"},
    ]


def test_body_views_match_c11_yaw_set():
    assert poseboards.BODY_VIEWS["front"] == (0.0, 0.0)
    assert poseboards.BODY_VIEWS["three_quarter"] == (35.0, 0.0)
    assert poseboards.BODY_VIEWS["profile"] == (90.0, 0.0)


def test_default_board_pose_rows_cover_the_brief():
    assert tuple(poseboards.BOARD_POSE_ROWS) == REQUIRED_BOARD_POSES


# --------------------------------------------------------------------
# Blender half stays import-safe and does not invent a third renderer
# --------------------------------------------------------------------

def test_posed_boards_script_reuses_c11_and_arm_sweep_by_name():
    """AST scan: the bpy half must call into the existing boards and
    measuring harness rather than grow a parallel camera stack."""
    path = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
            / "posed_boards.py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
    joined = "\n".join(sorted(imported)) + "\n" + source
    assert "c11_boards" in joined
    assert "arm_sweep" in joined
    assert "factory.motion.poseboards" in joined or "poseboards" in source
    assert "rigboards" in joined or "lb_rig.rigboards" in joined


def test_posed_boards_does_not_hardcode_a_per_column_z_extent_frame():
    path = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
            / "posed_boards.py")
    source = path.read_text(encoding="utf-8")
    # The c11 trap: centre/span from mesh Z bounds. The posed board
    # must not reintroduce it under another name.
    assert "max(zs)" not in source
    assert "min(zs)" not in source
    assert "bound_box" not in source


def test_posed_boards_module_exports_stage_and_reexports_fixed_camera():
    from blender_scripts.authoring.motion import posed_boards

    assert posed_boards.STAGE == "posed_boards"
    assert posed_boards.SPAN == poseboards.BODY_ORTHO_SCALE_M
    assert posed_boards.TARGET_Z == poseboards.BODY_TARGET_Z_M
    assert posed_boards.POSE_ROWS == poseboards.BOARD_POSE_ROWS
