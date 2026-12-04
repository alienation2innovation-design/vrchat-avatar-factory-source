"""`factory.avatar.humanoid_reference`: the reader of what the bridge built
the Humanoid skeleton FROM, joined against what the manifest asked for.

The positive fixture is the facts JSON `unity/bridge/TPoseSolver.cs`
itself emitted on the harness's synthetic e98e90a6 A-pose
(tests/fixtures/humanoid_reference/a-pose.solver.json, written by
tests/csharp/tpose_reference/Program.cs) -- not a hand-typed imitation of
it. The negative cases are `record_not_live` members: a manifest that
DECLARES computed_tpose, beside a report that would have been read as
satisfying it, asserted not to.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import humanoid_reference as hr
from factory.motion import rigpose_facts as rp

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "tests" / "fixtures" / "humanoid_reference" / "a-pose.solver.json"


def solver_facts():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def computed_block(**over):
    block = {
        "mode": "computed_tpose",
        "declared": "computed_tpose",
        "default_when_absent": "modelled",
        "scene_transforms_changed": False,
        "mesh_bind_changed": False,
        "rig_pose_measures": "rig_pose.* is measured on the LIVE scene transforms",
        "solver": solver_facts(),
        "solver_exception": None,
        "applied": True,
        "skeleton_supplied": "computed T-pose LOCAL ROTATIONS for 14 arm/leg chain bones",
        "rotations_replaced": 14,
        "live_transforms_after_solve": {"transforms": 60, "changed": False,
                                        "worst_local_position_change_m": 0,
                                        "worst_local_rotation_change_deg": 0},
        "live_transforms_after_build": {"transforms": 60, "changed": False,
                                        "worst_local_position_change_m": 0,
                                        "worst_local_rotation_change_deg": 0},
    }
    block.update(over)
    return block


def report(block):
    out = {"schema": "af-assemble-report/1", "result": "PASS",
           "import": {"digests": {"Assets/x/y.fbx": "f" * 64}},
           "rig_pose": {"checked": True, "measured_on": "live scene transforms"}}
    if block is not None:
        out["humanoid_reference"] = block
    return out


def manifest(mode=None, digits=("Index", "Middle", "Ring", "Little")):
    slots = ["Hips", "Spine", "Chest", "Neck", "Head"]
    for side in ("Left", "Right"):
        slots += [side + s for s in ("Shoulder", "UpperArm", "LowerArm", "Hand",
                                     "UpperLeg", "LowerLeg", "Foot")]
        slots += [side + d + "Proximal" for d in digits]
    rig = {"animation_type": "Humanoid",
           "human_bones": [{"human": s, "bone": s} for s in slots]}
    if mode is not None:
        rig["humanoid_reference"] = mode
    return {"manifest_version": "0.1.0", "avatar": {"id": "x"}, "rig": rig}


# --------------------------------------------------------------------
# the fixture is what the C# wrote, and it verifies in Python
# --------------------------------------------------------------------

def test_the_fixture_is_solver_output_and_its_tpose_verifies_in_python():
    facts = solver_facts()
    assert facts["solver_version"] == "2026-09-29.tpose-reference-2"
    assert facts["ok"] is True and facts["refusals"] == []
    verdict = hr.verify_tpose_geometry({"solver": facts})
    assert verdict["ok"], verdict["failures"]
    for side in ("Left", "Right"):
        row = verdict["per_side"][side]
        assert row["upper_arm_from_lateral_deg"] < 1e-3
        assert row["lower_arm_from_lateral_deg"] < 1e-3
        assert row["hand_from_lateral_deg"] < 1e-3
        assert row["palm_normal_from_down_deg"] < 1e-3
        assert row["mcp_digits"] == ["Index", "Middle", "Ring", "Little"]


def test_the_modelled_pose_in_the_fixture_is_the_a_pose_the_harness_built():
    modelled = hr.measure_arms(solver_facts()["modelled_world_positions_m"])
    for side in ("Left", "Right"):
        # -30.6 / -46.7 from horizontal -> 30.6 / 46.7 from the lateral axis
        assert abs(modelled[side]["upper_arm_from_lateral_deg"] - 30.6) < 0.01
        assert abs(modelled[side]["lower_arm_from_lateral_deg"] - 46.7) < 0.01
        assert abs(modelled[side]["elbow_flexion_deg"] - 16.1) < 0.01
        # an A-pose hand's palm normal is nowhere near down
        assert modelled[side]["palm_normal_from_down_deg"] > 50


def test_python_and_csharp_agree_on_the_modelled_palm_normal():
    facts = solver_facts()
    modelled = hr.measure_arms(facts["modelled_world_positions_m"])
    for side in ("Left", "Right"):
        claimed = facts["arms"][side]["modelled"]["palm_normal_from_down_deg"]
        assert abs(modelled[side]["palm_normal_from_down_deg"] - claimed) < 0.01


def test_check_matches_a_computed_manifest_against_a_computed_report():
    out = hr.check(report(computed_block()), manifest("computed_tpose"))
    assert out["result"] == "MATCH", out["reasons"]
    assert out["geometry"]["ok"]


def test_check_matches_a_modelled_manifest_against_a_modelled_report():
    block = computed_block(mode="modelled", declared=None, applied=False)
    out = hr.check(report(block), manifest())
    assert out["manifest_mode"] == "modelled"
    assert out["result"] == "MATCH"


# --------------------------------------------------------------------
# record != live
# --------------------------------------------------------------------

@pytest.mark.record_not_live
def test_a_report_without_the_block_is_unmeasured_not_modelled():
    """A report that predates the field says NOTHING about its skeleton."""
    out = hr.check(report(None), manifest("computed_tpose"))
    assert out["result"] == "UNMEASURED"
    assert out["report"]["mode"] is None
    assert hr.check(report(None), manifest())["result"] == "UNMEASURED"


@pytest.mark.record_not_live
def test_a_declaration_is_not_a_build():
    """The manifest asks for computed_tpose; the report was built modelled."""
    block = computed_block(mode="modelled", declared=None, applied=False)
    out = hr.check(report(block), manifest("computed_tpose"))
    assert out["result"] == "MISMATCH"
    assert any("built with 'modelled'" in r for r in out["reasons"])


@pytest.mark.record_not_live
def test_a_refused_solve_is_not_applied():
    facts = solver_facts()
    facts["ok"] = False
    facts["refusals"] = ["Left hand: a palm frame needs at least two non-thumb digit MCP heads, got 1"]
    block = computed_block(solver=facts, applied=False, skeleton_supplied=None)
    out = hr.check(report(block), manifest("computed_tpose"))
    assert out["result"] == "MISMATCH"
    assert any("NOT applied" in r and "two non-thumb" in r for r in out["reasons"])


@pytest.mark.record_not_live
def test_the_bridges_claim_is_checked_against_its_own_positions():
    """The positions say the Left UpperArm droops 5 deg; the claim says 0."""
    facts = solver_facts()
    pos = facts["tpose_world_positions_m"]
    upper = pos["LeftUpperArm"]
    lower = pos["LeftLowerArm"]
    length = lower["x"] - upper["x"]
    import math
    lower["y"] = upper["y"] - length * math.tan(math.radians(5.0))
    out = hr.check(report(computed_block(solver=facts)), manifest("computed_tpose"))
    assert out["result"] == "MISMATCH"
    assert any("Left upper_arm_from_lateral_deg" in r and "exceeds" in r for r in out["reasons"])
    assert any("the bridge claims 0" in r for r in out["reasons"])


@pytest.mark.record_not_live
def test_a_scene_that_moved_is_a_mismatch_even_with_a_perfect_skeleton():
    block = computed_block(live_transforms_after_build={"changed": True,
                                                        "worst_local_rotation_change_deg": 0.3})
    out = hr.check(report(block), manifest("computed_tpose"))
    assert out["result"] == "MISMATCH"
    assert any("live_transforms_changed_after_build" in r for r in out["reasons"])


@pytest.mark.record_not_live
def test_missing_positions_are_not_a_pass():
    facts = solver_facts()
    del facts["tpose_world_positions_m"]
    out = hr.verify_tpose_geometry({"solver": facts})
    assert not out["ok"] and "tpose_world_positions_m" in out["failures"][0]


# --------------------------------------------------------------------
# the manifest rules
# --------------------------------------------------------------------

def test_absent_defaults_to_modelled_with_no_rules():
    assert hr.declared_mode(manifest()) == "modelled"
    assert hr.manifest_problems(manifest()) == []
    assert hr.manifest_problems(manifest("modelled")) == []


def test_computed_tpose_needs_two_row_digits_per_hand():
    assert hr.manifest_problems(manifest("computed_tpose")) == []
    assert hr.manifest_problems(manifest("computed_tpose", digits=("Index", "Little"))) == []
    problems = hr.manifest_problems(manifest("computed_tpose", digits=("Index",)))
    assert len(problems) == 2
    assert all("at least 2" in p and "Proximal" in p for p in problems)


def test_computed_tpose_needs_the_arm_and_leg_chains():
    m = manifest("computed_tpose")
    m["rig"]["human_bones"] = [b for b in m["rig"]["human_bones"]
                               if b["human"] not in ("RightHand", "LeftLowerLeg")]
    problems = hr.manifest_problems(m)
    assert any("RightHand mapped" in p for p in problems)
    assert any("LeftLowerLeg mapped" in p for p in problems)
    m["rig"]["animation_type"] = "Generic"
    assert any("Humanoid" in p for p in hr.manifest_problems(m))


# --------------------------------------------------------------------
# rigpose_facts says which pose it read and which the skeleton was built with
# --------------------------------------------------------------------

def test_rigpose_provenance_carries_the_reference_mode_and_measured_on():
    fbx = "f" * 64
    rep = report(computed_block())
    rep["rig_pose"] = {"checked": False, "reason": "x",
                       "measured_on": "live scene transforms as imported"}
    out = rp.facts_from_assemble_report(rep, export_sha256=fbx)
    prov = out["provenance"]["rigpose"]
    assert prov["measured_on"].startswith("live scene transforms")
    assert prov["humanoid_reference"]["mode"] == "computed_tpose"
    assert prov["humanoid_reference"]["applied"] is True
    # the gated rest facts read the SUPPLIED REFERENCE; the bind's own
    # readings are the bind_* diagnostics (R3 2026-09-29)
    note = prov["humanoid_reference"]["note"]
    assert "read the SUPPLIED REFERENCE" in note and "bind_* diagnostics" in note


@pytest.mark.record_not_live
def test_rigpose_provenance_on_an_old_report_says_unrecorded():
    fbx = "f" * 64
    rep = report(None)
    rep["rig_pose"] = {"checked": False, "reason": "x"}
    prov = rp.facts_from_assemble_report(rep, export_sha256=fbx)["provenance"]["rigpose"]
    assert prov["measured_on"].startswith("UNRECORDED")
    assert prov["humanoid_reference"]["present"] is False
    assert prov["humanoid_reference"]["mode"] is None


# --------------------------------------------------------------------
# reference-2: which way is left (2026-09-29, verify-365a8304-20260929T004513Z)
# --------------------------------------------------------------------

FIXTURES = FIXTURE.parent


def test_the_first_unity_computed_tpose_is_refused_it_folded_both_arms_across_the_chest():
    """record_not_live NEGATIVE. The block Unity wrote on the first
    computed_tpose run of 365a8304 (reference-1): the avatar's left is -X,
    the solver assumed +X, and supplied a "T-pose" with each arm across the
    chest. This reader shared the convention and would have reported every
    arm on its lateral axis; it now measures left from the MODELLED
    positions and refuses."""
    block = json.loads((FIXTURES / "unity-reference-1-lord-z-365a8304.block.json").read_text(encoding="utf-8"))
    out = hr.check(report(block), manifest("computed_tpose"))
    assert out["result"] == "MISMATCH"
    assert any("no left_sign" in r for r in out["reasons"])
    geometry = out["geometry"]["per_side"]
    assert geometry["Left"]["upper_arm_from_lateral_deg"] > 170.0          # pointing at the other side


def test_the_real_rig_solved_by_reference_2_verifies_with_left_at_minus_x():
    facts = json.loads((FIXTURES / "lord-z-365a8304.solver.json").read_text(encoding="utf-8"))
    assert hr.left_sign(facts["modelled_world_positions_m"]) == -1.0
    verdict = hr.verify_tpose_geometry({"solver": facts})
    assert verdict["ok"], verdict["failures"]
    assert all(row["thumb_on_palm_side"] > 0 for row in verdict["per_side"].values())


def test_a_bridge_claiming_the_wrong_left_sign_is_a_mismatch():
    facts = json.loads((FIXTURES / "lord-z-365a8304.solver.json").read_text(encoding="utf-8"))
    facts["left_sign"] = 1
    verdict = hr.verify_tpose_geometry({"solver": facts})
    assert not verdict["ok"] and any("claims left_sign" in f for f in verdict["failures"])
