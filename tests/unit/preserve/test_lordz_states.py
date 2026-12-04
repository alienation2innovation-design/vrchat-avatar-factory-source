# tests/unit/preserve/test_lordz_states.py
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PRODUCT = REPO_ROOT / "contracts/components/lord-z/product-states.json"
INSPECTION = REPO_ROOT / "contracts/components/lord-z/inspection-states.json"


def _pose_specs():
    from factory.motion import poseproof
    return poseproof.POSE_SPECS


def test_the_committed_declaration_loads_and_every_state_is_evaluable():
    """load_product_states applies Task 1's evaluability rules; a committed
    declaration that fails them cannot exist."""
    from factory.preserve import states
    ps = states.load_product_states("lord-z", PRODUCT)
    doc = ps.document
    assert doc["garment_toggles"] == []                              # 2.1.1: the vest is not removable
    assert {pb["id"] for pb in doc["physbones"]} == {"tail", "sash"}
    assert {p["id"] for p in doc["poses"]} >= {"rest", "motion:Hips", "motion:Chest", "motion:Tail1",
                                                "pose:arms_down", "pose:pinch"}
    tail = next(pb for pb in doc["physbones"] if pb["id"] == "tail")
    assert tail["chain"] == ["Tail1", "Tail2", "Tail3", "Tail4"] and tail["authored_by"] == "lead"
    assert tail["applies_to"] == ["tail"]                                                # Option A
    assert next(pb for pb in doc["physbones"] if pb["id"] == "sash")["applies_to"] == ["trousers-sash-panels"]
    assert next(p for p in doc["poses"] if p["id"] == "motion:Tail1")["applies_to"] == ["tail"]
    assert doc["review"]["status"] in ("PROPOSED", "REVIEWED")                          # never inferred"
    chest = next(p for p in doc["poses"] if p["id"] == "motion:Chest")
    axis = chest["bone_rotations"]["Chest"]
    assert abs(sum(a * a for a in axis[:3]) - 1.0) < 1e-9 and axis[3] == 30.0
    assert chest["source"].startswith("body_core.sample_motion")
    fp = next(v for v in doc["views"] if v["kind"] == "first_person")
    assert len(fp["origin"]) == 3 and fp["origin_source"] == "probe eye-class centroid"
    # every POSE_SPECS entry that is not rest-equivalent (a rest-equivalent
    # spec IS the rest pose and is recorded on it, never emitted as a pose
    # with no rotation, which Task 1 refuses); the count is READ from
    # poseproof, never typed
    specs = _pose_specs()
    posable = [k for k, s in specs.items() if not s.rest_equivalent]
    assert sum(1 for p in doc["poses"] if p["id"].startswith("pose:")) == len(posable)
    rest = next(p for p in doc["poses"] if p["id"] == "rest")
    for k, s in specs.items():
        if s.rest_equivalent:
            assert k in rest["source"]


def test_the_declaration_is_bound_to_a_review_or_refused():
    """PROPOSED refuses in production; REVIEWED must verify against the
    canonical chronicle. Either way this test asserts the typed refusal or
    the binding — it never skips."""
    from factory.preserve import states, refusals
    doc = json.loads(PRODUCT.read_text("utf-8"))
    if doc["review"]["status"] == "PROPOSED":
        with pytest.raises(refusals.Refused) as info:
            states.declare_product_states("lord-z", PRODUCT, repo_root=REPO_ROOT)
        assert info.value.code == "PRODUCT_STATE_UNEVALUABLE" and "PROPOSED" in info.value.why
    else:
        ps = states.declare_product_states("lord-z", PRODUCT, repo_root=REPO_ROOT)
        assert ps.review is not None and ps.review.event_id == doc["review"]["chronicle_event_id"]


def test_inspection_states_are_the_diagnostic_views():
    from factory.preserve import states
    i = states.declare_inspection_states("lord-z", INSPECTION)
    assert {s["kind"] for s in i.document["states"]} >= {"body_alone", "garment_alone", "exploded", "diagnostic"}
    diag = next(s for s in i.document["states"] if s["id"] == "diagnostic_hidden_body")
    assert "upper-garments" in diag["hide"]


def test_the_pose_library_is_read_from_poseproof_and_every_entry_is_evaluable():
    """The generator's POSE_SPECS half needs no probe: a cardinal axis is a
    bone_rotations entry per side, a contract axis is a channel, and a
    rest-equivalent spec is recorded on `rest` rather than emitted empty."""
    from factory.motion import poseproof
    from tools.af import preserve_states as PS
    rest, poses = PS.pose_library()
    specs = poseproof.POSE_SPECS
    assert {p["id"] for p in poses} == {f"pose:{k}" for k, s in specs.items() if not s.rest_equivalent}
    for p in poses:
        assert p["bone_rotations"] or p["channels"]
        assert p["applies_to"] == PS.ARM_COMPONENTS
        for ch in p["channels"]:
            assert ch["axis_ref"] in poseproof.CONTRACT_AXES
    overhead = next(p for p in poses if p["id"] == "pose:overhead")
    assert overhead["bone_rotations"] == {"LeftUpperArm": [0.0, 0.0, 1.0, 90.0], "RightUpperArm": [0.0, 0.0, 1.0, 90.0]}
    arms_down = next(p for p in poses if p["id"] == "pose:arms_down")
    assert arms_down["bone_rotations"] == {} and arms_down["channels"] == [
        {"role": "upper", "axis_ref": "ABDUCTION", "degrees": -90.0}]
    assert all(k in rest["source"] for k, s in specs.items() if s.rest_equivalent)
