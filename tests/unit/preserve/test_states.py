# tests/unit/preserve/test_states.py
import json
from pathlib import Path

import pytest


def _write(tmp_path: Path, name: str, doc: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    return p


def _product(**over):
    doc = {"schema": "af-preserve-product-states/1", "avatar_id": "synthetic",
           "poses": [{"id": "rest", "bone_rotations": {}, "applies_to": ["*"], "source": "rest"}],
           "deformations": [], "physbones": [], "garment_toggles": [],
           "views": [{"id": "first_person", "kind": "first_person", "direction": None,
                      "origin": [0.0, 0.0, 1.7], "min_distance_m": 0.0},
                     {"id": "close_front", "kind": "external", "direction": [0, -1, 0], "min_distance_m": 0.3}],
           "review": {"status": "PROPOSED"}}
    doc.update(over)
    return doc


def test_product_and_inspection_round_trip_with_distinct_digests(tmp_path: Path):
    from factory.preserve import states
    p = states.load_product_states("synthetic", _write(tmp_path, "p.json", _product()))
    i = states.declare_inspection_states("synthetic", _write(tmp_path, "i.json", {
        "schema": "af-preserve-inspection-states/1", "avatar_id": "synthetic",
        "states": [{"id": "body_alone", "kind": "body_alone", "show": ["torso-back-pelvis"], "hide": ["upper-garments"], "cameras": []}]}))
    assert len(p.digest) == 64 and len(i.digest) == 64 and p.digest != i.digest
    assert p.document["poses"][0]["id"] == "rest" and p.review is None


def test_the_digest_ignores_the_review_block(tmp_path: Path):
    from factory.preserve import states
    a = states.declaration_digest(_product())
    b = states.declaration_digest(_product(review={"status": "REVIEWED", "chronicle_event_id": "e", "response_receipt_path": "r"}))
    assert a == b and len(a) == 64


def test_inspection_kind_inside_a_product_declaration_is_a_kind_mismatch(tmp_path: Path):
    from factory.preserve import states, refusals
    doc = _product(views=[{"id": "x", "kind": "body_alone", "direction": None, "min_distance_m": 0}])
    with pytest.raises(refusals.Refused) as info:
        states.load_product_states("synthetic", _write(tmp_path, "p.json", doc))
    assert info.value.code == "STATE_KIND_MISMATCH"


def test_missing_first_person_view_or_rest_pose_is_invalid(tmp_path: Path):
    from factory.preserve import states, refusals
    with pytest.raises(refusals.Refused) as info:
        states.load_product_states("synthetic", _write(tmp_path, "p.json", _product(views=[])))
    assert info.value.code == "STATE_DECLARATION_INVALID"
    with pytest.raises(refusals.Refused) as info2:
        states.load_product_states("synthetic", _write(tmp_path, "p.json", _product(poses=[])))
    assert info2.value.code == "STATE_DECLARATION_INVALID"


@pytest.mark.parametrize("doc, needle", [
    (_product(poses=[{"id": "rest", "bone_rotations": {}, "applies_to": ["*"]},
                     {"id": "wave", "bone_rotations": {}, "applies_to": ["*"]}]), "wave"),
    (_product(poses=[{"id": "rest", "bone_rotations": {}, "applies_to": ["*"]},
                     {"id": "bad", "bone_rotations": {"Chest": [0, 0, 1]}, "applies_to": ["*"]}]), "bad"),
    (_product(poses=[{"id": "rest", "bone_rotations": {}, "applies_to": ["*"]},
                     {"id": "ch", "bone_rotations": {}, "channels": [{"role": "shoulder", "axis_ref": "no_such_axis", "degrees": 10}], "applies_to": ["*"]}]), "no_such_axis"),
    (_product(physbones=[{"id": "tail", "chain": ["Tail1"], "max_swing_deg": None, "max_stretch": 0.0, "applies_to": ["*"]}]), "tail"),
    (_product(physbones=[{"id": "sash", "chain": [], "max_swing_deg": 30.0, "max_stretch": 0.0, "applies_to": ["*"]}]), "sash"),
    (_product(views=[{"id": "first_person", "kind": "first_person", "direction": None, "min_distance_m": 0.0}]), "first_person"),
])
def test_a_state_nobody_can_pose_is_unevaluable_at_declaration(tmp_path: Path, doc, needle):
    """No pseudo-pose, no null limit, no flag: a declared state is evaluable or refused."""
    from factory.preserve import states, refusals
    with pytest.raises(refusals.Refused) as info:
        states.load_product_states("synthetic", _write(tmp_path, "p.json", doc))
    assert info.value.code == "PRODUCT_STATE_UNEVALUABLE" and needle in info.value.why


def test_avatar_mismatch_is_invalid(tmp_path: Path):
    from factory.preserve import states, refusals
    with pytest.raises(refusals.Refused):
        states.load_product_states("other", _write(tmp_path, "p.json", _product()))


def test_declare_refuses_proposed_and_forged_review_blocks(tmp_path: Path):
    from factory.preserve import states, refusals
    p = _write(tmp_path, "p.json", _product())
    with pytest.raises(refusals.Refused) as info:
        states.declare_product_states("synthetic", p, repo_root=tmp_path)
    assert info.value.code == "PRODUCT_STATE_UNEVALUABLE" and "PROPOSED" in info.value.why
    forged = _product(review={"status": "REVIEWED", "chronicle_event_id": "evt-forged",
                              "response_receipt_path": "chronicle/synthetic/states-evidence/x/response-APPROVE_STATES.json"})
    with pytest.raises(refusals.Refused) as info2:
        states.declare_product_states("synthetic", _write(tmp_path, "p.json", forged), repo_root=tmp_path)
    assert info2.value.code == "PRODUCT_STATE_UNEVALUABLE" and "no event" in info2.value.why
