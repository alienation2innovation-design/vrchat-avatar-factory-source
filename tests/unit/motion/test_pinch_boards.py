"""Pinch-board vocabulary: opposition probes, fixed camera, θ silhouette sheet.

HAND-SPECIFICATION's θ ablation needs a silhouette sheet whose framing
cannot hide an opposition change. These tests pin the vocabulary, the
matched-camera contract, the curl tables synced with the measuring
harness, and the sheet plan — without launching Blender.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from factory.motion import pinchboards

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Curl tables published by the sibling zx-pinch-sweep harness. Pinned
#: here so a silent drift between board and measure is a failure even
#: before that lane is merged onto this branch.
OPPOSITION_SWEEP_CURLS = {
    "PINCH_FINGER_CURL": {
        "Proximal": 35.0, "Intermediate": 45.0, "Distal": 30.0,
    },
    "GRIP_FINGER_CURL": {
        "Proximal": 50.0, "Intermediate": 70.0, "Distal": 45.0,
    },
    "THUMB_PINCH_CURL": {
        "Proximal": 10.0, "Intermediate": 40.0, "Distal": 35.0,
    },
    "THUMB_GRIP_CURL": {
        "Proximal": 15.0, "Intermediate": 55.0, "Distal": 40.0,
    },
}


# --------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------

def test_every_opposition_probe_is_in_the_rendering_vocabulary():
    missing = [name for name in pinchboards.OPPOSITION_PROBES
               if name not in pinchboards.PROBE_VOCABULARY]
    assert missing == [], (
        f"pinch-board vocabulary is missing {missing}; HAND-SPECIFICATION "
        f"names these as capability probes, not VRChat gestures")


def test_probes_are_not_vrchat_gesture_slots():
    """Folding pinch/grip/object_hold into hand.gestures would redefine
    that sweep. The board must keep them under hand.opposition."""
    for name in pinchboards.OPPOSITION_PROBES:
        entry = pinchboards.resolve_probe(name)
        assert entry["kind"] == "opposition"
        assert entry["source"].startswith("hand.opposition.")
        assert entry["opposed_thumb"] is True


def test_theta_ablation_matches_hand_specification_and_c15():
    assert pinchboards.THETA_ABLATION_DEG == (30, 40, 50, 60, 70)
    from blender_scripts.authoring.lb_correct import c15_hand_opposition as c15
    assert tuple(c15.THETA_ABLATION_DEG) == pinchboards.THETA_ABLATION_DEG


def test_unknown_probe_raises():
    with pytest.raises(KeyError):
        pinchboards.resolve_probe("wave")


def test_vocabulary_document_lists_probes_camera_and_sheet_plan():
    doc = pinchboards.pinch_vocabulary_document()
    assert doc["schema_version"] == "af-pinch-vocabulary/1"
    assert doc["sweep"] == "hand.opposition"
    names = [row["id"] for row in doc["probes"]]
    assert names == list(pinchboards.OPPOSITION_PROBES)
    assert doc["camera"]["hand"]["fixed"] is True
    assert doc["theta_ablation_deg"] == list(pinchboards.THETA_ABLATION_DEG)
    assert "silhouette_sheet" in doc
    assert doc["silhouette_sheet"]["silhouette_metric"] == "recordedness"


# --------------------------------------------------------------------
# Curl tables — must match the measuring harness
# --------------------------------------------------------------------

def test_curl_tables_match_opposition_sweep_magnitudes():
    assert pinchboards.PINCH_FINGER_CURL == OPPOSITION_SWEEP_CURLS[
        "PINCH_FINGER_CURL"]
    assert pinchboards.GRIP_FINGER_CURL == OPPOSITION_SWEEP_CURLS[
        "GRIP_FINGER_CURL"]
    assert pinchboards.THUMB_PINCH_CURL == OPPOSITION_SWEEP_CURLS[
        "THUMB_PINCH_CURL"]
    assert pinchboards.THUMB_GRIP_CURL == OPPOSITION_SWEEP_CURLS[
        "THUMB_GRIP_CURL"]


def test_probe_curl_table_returns_thumb_and_finger_for_each_probe():
    for probe in pinchboards.OPPOSITION_PROBES:
        thumb, finger = pinchboards.probe_curl_table(probe)
        assert set(thumb) >= {"Proximal", "Intermediate", "Distal"}
        assert set(finger) >= {"Proximal", "Intermediate", "Distal"}
        resolved = pinchboards.resolve_probe(probe)
        assert resolved["curl"]["thumb"] == thumb
        assert resolved["curl"]["finger"] == finger


def test_object_hold_reuses_grip_curl_magnitudes():
    """object_hold is a signed-enclosure test on the grip pose, not a
    third invented curl set."""
    thumb_g, finger_g = pinchboards.probe_curl_table("grip")
    thumb_o, finger_o = pinchboards.probe_curl_table("object_hold")
    assert thumb_o == thumb_g
    assert finger_o == finger_g


# --------------------------------------------------------------------
# Matched camera — the whole point
# --------------------------------------------------------------------

def test_hand_camera_is_a_constant_window_not_mesh_bounds():
    cam = pinchboards.HAND_CAMERA
    assert cam["fixed"] is True
    assert cam["type"] == "ORTHO"
    assert cam["ortho_scale_m"] == pinchboards.HAND_ORTHO_SCALE_M
    assert cam["slab_m"] == pinchboards.HAND_SLAB_M
    assert "bounds" not in cam
    assert "auto" not in json.dumps(cam).lower()


def test_hand_camera_matches_c11_and_poseboards_window():
    """Same numbers as c11 / poseboards, by design not by import."""
    from factory.motion import poseboards
    assert pinchboards.HAND_ORTHO_SCALE_M == poseboards.HAND_ORTHO_SCALE_M
    assert pinchboards.HAND_SLAB_M == poseboards.HAND_SLAB_M
    assert pinchboards.HAND_VIEWS["dorsal"]["pitch_deg"] == 85.0
    assert pinchboards.HAND_VIEWS["palmar"]["pitch_deg"] == -85.0


def test_framing_is_identical_across_theta_columns_with_different_extents():
    short = {"thumb_reach_m": 0.08, "span_m": 0.12}
    long = {"thumb_reach_m": 0.11, "span_m": 0.16}
    a = pinchboards.camera_for_hand("dorsal", short)
    b = pinchboards.camera_for_hand("dorsal", long)
    assert a == b
    assert pinchboards.framing_invariant(a, b) is True
    assert a["ortho_scale_m"] == pinchboards.HAND_ORTHO_SCALE_M


def test_framing_invariant_rejects_a_rescaled_camera():
    base = pinchboards.camera_for_hand("palmar")
    cheated = dict(base)
    cheated["ortho_scale_m"] = base["ortho_scale_m"] * 1.1
    assert pinchboards.framing_invariant(base, cheated) is False


def test_camera_report_records_why_the_window_is_fixed():
    report = pinchboards.camera_report()
    assert report["hand"]["fixed"] is True
    assert "rescale" in report["why"].lower() or "hide" in report["why"].lower()


# --------------------------------------------------------------------
# θ ablation silhouette sheet layout
# --------------------------------------------------------------------

def test_ablation_columns_are_stable_theta_tags():
    assert pinchboards.ablation_columns() == (
        "theta_30", "theta_40", "theta_50", "theta_60", "theta_70")


def test_silhouette_sheet_plan_is_probes_by_theta_by_view():
    plan = pinchboards.silhouette_sheet_plan()
    assert plan["thetas_deg"] == [30.0, 40.0, 50.0, 60.0, 70.0]
    assert plan["probes"] == list(pinchboards.OPPOSITION_PROBES)
    dorsal = plan["sheets"]["dorsal"]
    assert dorsal["tile_count"] == 3 * 5  # probes × θ
    assert dorsal["rows"] == list(pinchboards.OPPOSITION_PROBES)
    assert dorsal["columns"] == list(pinchboards.ablation_columns())
    assert plan["silhouette_metric"] == "recordedness"
    assert "pixel" not in plan["silhouette_metric_note"].lower() or \
           "no pixel" in plan["silhouette_metric_note"].lower()


def test_sheet_layout_is_rows_of_probes_by_columns_of_theta():
    layout = pinchboards.sheet_layout(
        rows=("pinch", "grip"),
        columns=("theta_30", "theta_50"),
        view="edge",
    )
    assert layout["tile_count"] == 4
    assert layout["cells"] == [
        {"column": "theta_30", "row": "pinch"},
        {"column": "theta_50", "row": "pinch"},
        {"column": "theta_30", "row": "grip"},
        {"column": "theta_50", "row": "grip"},
    ]


def test_silhouette_sheet_plan_refuses_unknown_probe():
    with pytest.raises(KeyError):
        pinchboards.silhouette_sheet_plan(probes=("pinch", "wave"))


# --------------------------------------------------------------------
# Blender half stays import-safe and does not invent a third renderer
# --------------------------------------------------------------------

def test_pinch_boards_script_reuses_c11_by_name():
    path = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
            / "pinch_boards.py")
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
    assert "pinchboards" in source or "factory.motion.pinchboards" in joined
    assert "c4_hand_pose_probe" in joined or "c4_hand_pose_probe" in source


def test_pinch_boards_does_not_hardcode_a_per_column_bounds_frame():
    path = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
            / "pinch_boards.py")
    source = path.read_text(encoding="utf-8")
    assert "max(zs)" not in source
    assert "min(zs)" not in source
    assert "bound_box" not in source


def test_pinch_boards_module_exports_stage_and_reexports_fixed_camera():
    from blender_scripts.authoring.motion import pinch_boards

    assert pinch_boards.STAGE == "pinch_boards"
    assert pinch_boards.SPAN == pinchboards.HAND_ORTHO_SCALE_M
    assert pinch_boards.SLAB == pinchboards.HAND_SLAB_M
    assert pinch_boards.PROBE_ROWS == pinchboards.OPPOSITION_PROBES


def test_pinch_boards_does_not_import_poseboards():
    """Path ownership: poseboards belongs to the posed-arm board lane."""
    path = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
            / "pinch_boards.py")
    source = path.read_text(encoding="utf-8")
    assert "poseboards" not in source
    pure = (REPO_ROOT / "factory" / "motion" / "pinchboards.py")
    pure_src = pure.read_text(encoding="utf-8")
    assert "from factory.motion import poseboards" not in pure_src
    assert "import poseboards" not in pure_src
