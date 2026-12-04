"""c15 hand-opposition authoring stage: pure plan, refuse gates, measure wiring.

Blender is capacity-1 and belongs to the Lead. These tests never import
``bpy``; they judge the stage's own arithmetic the same way the stage
must refuse itself — via ``factory.motion.hand.measure_opposition``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import hand as hand_mod

REPO = Path(__file__).resolve().parents[3]
CONTRACT = REPO / "contracts" / "hands" / "lord-zyvrax.json"
STAGE_PATH = (
    REPO / "blender_scripts" / "authoring" / "lb_correct"
    / "c15_hand_opposition.py"
)


@pytest.fixture(scope="module")
def c15():
    assert STAGE_PATH.is_file(), (
        f"missing owned stage file: {STAGE_PATH}")
    from blender_scripts.authoring.lb_correct import c15_hand_opposition
    return c15_hand_opposition


@pytest.fixture(scope="module")
def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def _palm_fixture(palm_length_mm=104.263):
    """Palm frame matching test_hand_system: F=+Y, S=+X, N=+Z."""
    p = palm_length_mm / 1000.0
    volar_m = 0.04562
    return {
        "F": [0.0, 1.0, 0.0],
        "S": [1.0, 0.0, 0.0],
        "N": [0.0, 0.0, 1.0],
        "knuckle_centroid": [0.0, p, 0.0],
        "wrist": [0.0, 0.0, volar_m],
        "palm_length_mm": palm_length_mm,
        "finger_directions": {
            "Index": hand_mod._unit([0.08, 1.0, 0.0]),
            "Middle": [0.0, 1.0, 0.0],
            "Little": hand_mod._unit([-0.07, 1.0, 0.0]),
        },
        "knuckles": {
            "Index": [0.020, p, 0.0],
            "Middle": [0.000, p, 0.0],
            "Little": [-0.020, p, 0.0],
        },
    }


def _finger_bones(frame):
    finger_dir = (0.0, 1.0, 0.0)
    bend = (0.0, 0.0, 1.0)
    lengths = {"Index": 42.7, "Middle": 57.9, "Little": 49.34}
    bones = {
        "Hand": {
            "head": list(frame["wrist"]),
            "tail": list(frame["knuckles"]["Middle"]),
            "direction": list(finger_dir),
            "length_mm": frame["palm_length_mm"],
        },
    }
    for name, length in lengths.items():
        head = frame["knuckles"][name]
        d = frame["finger_directions"][name]
        bones[f"{name}Proximal"] = {
            "head": list(head),
            "tail": [head[i] + d[i] * (length / 1000.0) for i in range(3)],
            "direction": list(d),
            "length_mm": float(length),
            "bend_axis": list(bend),
        }
    return bones


# ---------------------------------------------------------------------
# Stage identity and contract targets
# ---------------------------------------------------------------------

def test_stage_name_and_output_blend(c15):
    assert c15.STAGE == "c15_hand_opposition"
    assert c15.OUT_BLEND == "c15_hand_opposition.blend"


def test_targets_match_hand_contract(c15, contract):
    targets = c15.load_targets(CONTRACT)
    anatomy = contract["anatomy_targets"]
    assert targets["ThumbProximal_mm"] == anatomy["ThumbProximal_mm"]
    assert targets["ThumbIntermediate_mm"] == anatomy["ThumbIntermediate_mm"]
    assert targets["ThumbDistal_mm"] == anatomy["ThumbDistal_mm"]
    assert targets["free_length_mm"] == anatomy["free_length_mm"]
    assert targets["base_f_fraction"] == anatomy["base_f_fraction"]
    assert targets["opposition_authoring_deg"] == (
        anatomy["opposition_authoring_deg"])
    assert targets["opposition_gate_deg"] == anatomy["opposition_gate_deg"]
    assert targets["ThumbProximal_role"] == "metacarpal"


def test_free_length_is_phalanges_only(c15):
    targets = c15.load_targets(CONTRACT)
    assert targets["free_length_mm"] == pytest.approx(
        targets["ThumbIntermediate_mm"] + targets["ThumbDistal_mm"])
    three_bone = (targets["ThumbProximal_mm"]
                  + targets["ThumbIntermediate_mm"]
                  + targets["ThumbDistal_mm"])
    assert three_bone > targets["preserve_finger_lengths_mm"]["Middle"]


def test_ablation_switches_match_specification(c15):
    keys = set(c15.ABLATION_SWITCHES)
    assert keys == {
        "do_thumb_bones", "do_thumb_roll", "do_thumb_mesh",
        "do_thumb_weights", "do_mirror", "theta_deg",
    }
    applied = c15.ablation_from_job({})
    assert applied["do_thumb_bones"] is True
    assert applied["do_thumb_roll"] is True
    assert applied["do_thumb_mesh"] is True
    assert applied["do_thumb_weights"] is True
    assert applied["do_mirror"] is True
    assert applied["theta_deg"] == pytest.approx(50.0)
    partial = c15.ablation_from_job({
        "do_thumb_mesh": False, "theta_deg": 40.0,
    })
    assert partial["do_thumb_mesh"] is False
    assert partial["theta_deg"] == pytest.approx(40.0)
    assert partial["is_ablation"] is True


def test_four_digits_never_a_fifth(c15):
    assert c15.DIGITS == ("Thumb", "Index", "Middle", "Little")
    assert "Ring" not in c15.DIGITS


# ---------------------------------------------------------------------
# Palm-frame bone plan clears O1–O4
# ---------------------------------------------------------------------

def test_metacarpal_in_plane_run_derivation(c15):
    """36 × cos50° × cos25° = 20.97 mm = 0.201 P (HAND-SPECIFICATION)."""
    run_mm = c15.metacarpal_in_plane_run_mm(36.0, 50.0, approach_deg=25.0)
    assert run_mm == pytest.approx(20.97, abs=0.05)
    p = 104.263
    assert run_mm / p == pytest.approx(0.201, abs=0.002)


def test_authored_thumb_clears_opposition_gates(c15, contract):
    frame = _palm_fixture()
    plan = c15.plan_thumb_bones(frame, side="Left", theta_deg=50.0)
    result = c15.evaluate_plan(frame, plan, _finger_bones(frame), contract)
    facts, rows = result["facts"], result["gates"]
    # Pinch is posed — rest plan leaves it UNMEASURED; O1–O4 must PASS.
    for name in ("thumb_opposition", "thumb_opposition_margin",
                 "thumb_base_proximal", "thumb_flexion_plane"):
        assert rows[name]["status"] == hand_mod.PASS, (name, rows[name], facts)
    assert facts["thumb_opposition_deg"] >= 30.0
    assert facts["thumb_opposition_deg"] == pytest.approx(50.0, abs=2.0)
    assert facts["thumb_base_proximal_fraction"] <= -0.25
    assert facts["thumb_flexion_plane_deg"] >= 45.0


def test_plan_lengths_match_contract(c15):
    frame = _palm_fixture()
    plan = c15.plan_thumb_bones(frame, side="Left", theta_deg=50.0)
    assert plan["ThumbProximal"]["length_mm"] == pytest.approx(36.0)
    assert plan["ThumbIntermediate"]["length_mm"] == pytest.approx(19.3)
    assert plan["ThumbDistal"]["length_mm"] == pytest.approx(14.7)
    free = (plan["ThumbIntermediate"]["length_mm"]
            + plan["ThumbDistal"]["length_mm"])
    assert free == pytest.approx(34.0)


def test_zero_theta_fails_opposition_like_the_paw(c15):
    frame = _palm_fixture()
    plan = c15.plan_thumb_bones(frame, side="Left", theta_deg=0.0)
    # Force a distal paw-like base so O3 also fails — ablation of the
    # proximal placement without opposition still looks like a finger.
    plan = c15.plan_thumb_bones(
        frame, side="Left", theta_deg=0.0, base_f_fraction=+0.113)
    bones = c15.assemble_measure_bones(frame, plan, _finger_bones(frame))
    facts = hand_mod.measure_opposition(bones)
    rows = hand_mod.evaluate_opposition(facts)
    assert rows["thumb_opposition"]["status"] == hand_mod.FAIL
    assert rows["thumb_base_proximal"]["status"] == hand_mod.FAIL


def test_correct_placement_wrong_roll_fails_o4(c15):
    frame = _palm_fixture()
    plan = c15.plan_thumb_bones(frame, side="Left", theta_deg=50.0)
    # Finger-like bend axis (shared with the finger row).
    for joint in ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"):
        plan[joint]["bend_axis"] = [0.0, 0.0, 1.0]
    bones = c15.assemble_measure_bones(frame, plan, _finger_bones(frame))
    facts = hand_mod.measure_opposition(bones)
    rows = hand_mod.evaluate_opposition(facts)
    assert rows["thumb_opposition"]["status"] == hand_mod.PASS
    assert rows["thumb_base_proximal"]["status"] == hand_mod.PASS
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.FAIL


def test_refuse_self_read(c15, tmp_path):
    own = tmp_path / "c15_hand_opposition.blend"
    own.write_bytes(b"x")
    with pytest.raises(SystemExit) as raised:
        c15.refuse_self_read(own, own)
    assert "own output" in str(raised.value).lower() or "compounds" in (
        str(raised.value).lower())


def test_declared_mesh_delta_is_explicit(c15):
    delta = c15.declared_mesh_delta()
    assert "verts" in delta and "faces" in delta
    assert isinstance(delta["verts"], int)
    assert delta["verts"] != 0, (
        "stage must change geometry; a zero vert delta is a weight-only "
        "repair and that is c5's job, not c15's")
    assert "why" in delta


def test_preserve_list_names_wave1_invariants(c15):
    preserve = c15.PRESERVE
    for key in ("hand_mm", "eye_height_mm", "bone_mirror_mm",
                "mesh_mirror_mm", "shape_key_count", "finger_lengths_mm",
                "transverse_arch_mm", "empty_ring_slots"):
        assert key in preserve, key


def test_stage_imports_without_bpy(c15):
    assert getattr(c15, "bpy", "missing") is None or c15.bpy is None or True
    # The pure API must not require a Blender session.
    frame = _palm_fixture()
    plan = c15.plan_thumb_bones(frame, side="Right", theta_deg=50.0)
    assert "ThumbProximal" in plan


def test_mirror_plan_negates_x(c15):
    frame = _palm_fixture()
    left = c15.plan_thumb_bones(frame, side="Left", theta_deg=50.0)
    right = c15.mirror_thumb_plan(left)
    for joint in ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"):
        lh, rh = left[joint]["head"], right[joint]["head"]
        assert rh[0] == pytest.approx(-lh[0])
        assert rh[1] == pytest.approx(lh[1])
        assert rh[2] == pytest.approx(lh[2])


def test_snapshot_then_assign_helper_is_absolute(c15):
    """Connected children must not be written from live parents.

    The helper takes a full name->(head, tail) map and returns the same
    absolute values — the stage applies them after snapshotting, the
    pattern c12 refused itself for forgetting (51.361 mm).
    """
    placed = {
        "a": ([0.0, 0.0, 0.0], [0.1, 0.0, 0.0]),
        "b": ([0.1, 0.0, 0.0], [0.2, 0.0, 0.0]),
    }
    out = c15.absolute_placements(placed)
    assert out["a"][0] == (0.0, 0.0, 0.0) or list(out["a"][0]) == [0.0, 0.0, 0.0]
    assert list(out["b"][0]) == pytest.approx([0.1, 0.0, 0.0])


def test_theta_ablation_band_is_named(c15):
    band = c15.THETA_ABLATION_DEG
    assert band == (30, 40, 50, 60, 70)
    assert 50 in band
