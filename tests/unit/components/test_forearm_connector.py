# -*- coding: utf-8 -*-
"""The forearm connector contract, before any writer runs.

Gary's 2026-09-24 ruling: "Add host-side contract tests and negative tests
before the Blender writer." Most of these are NEGATIVE -- a record that WOULD
have been consumed, asserted to be refused. A positive-only suite passes just
as happily against a reader that believes everything it is handed, and the two
obsolete Lord Beeruz connectors are exactly the records a believing reader
would have accepted.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from factory.components import forearmconnector as FC
from factory.components.interfacecontract import loop_digest

REPO = Path(__file__).resolve().parents[3]
GEO = REPO / "contracts/components/lord-z/pre-authoring-geometry.json"


def interface(side):
    doc = json.loads(GEO.read_text(encoding="utf-8"))
    return doc["interfaces"][FC.INTERFACE_KEY[side]]


def ring_for(side):
    blk = interface(side)
    rc = blk.get("reconciled_into_candidate_frame") or blk["loop"]
    return np.asarray(rc["ordered_points_m"], dtype=np.float64)


def axis_for(side):
    return np.asarray(interface(side)["loop"]["normal"], dtype=np.float64)


def good(side="Left", **over):
    blk = interface(side)
    doc = FC.build_record(side, ring_for(side), "a" * 64, blk, axis_for(side),
                          {"max_mm": 0.0, "mean_mm": 0.0, "samples": 24,
                           "method": "nearest point on the candidate forearm surface"})
    doc.update(over)
    return doc


# ---------------------------------------------------------------- positive
def test_a_built_record_satisfies_its_own_contract():
    for side in ("Left", "Right"):
        doc = good(side)
        assert FC.refusals(doc, interface_block=interface(side)) == []
        assert doc["schema"] == FC.SCHEMA
        assert doc["source_component"] == "forearms-wrists"
        assert len(doc["ring_m"]) == interface(side)["loop"]["vertex_count"]


def test_the_ring_is_the_interfaces_own_points_carried_verbatim():
    for side in ("Left", "Right"):
        doc = good(side)
        assert np.allclose(np.asarray(doc["ring_m"]), ring_for(side), atol=0.0, rtol=0.0)


def test_the_pair_is_accepted_and_the_two_sides_are_not_the_same_curve():
    left, right = good("Left"), good("Right")
    assert FC.pair_refusals(left, right) == []
    assert left["ring_digest"] != right["ring_digest"]


def test_the_two_wrists_wind_oppositely_as_the_bound_record_measures_them():
    left, right = good("Left"), good("Right")
    assert left["winding"]["sense"] != right["winding"]["sense"]


# ---------------------------------------------------------------- negative
@pytest.mark.parametrize("field,value,needle", [
    ("schema", "af-lord-z-forearm-connector/2", "schema is"),
    ("side", "Middle", "side is"),
    ("lineage_id", "lord-beeruz-a2", "lineage_id is"),
    ("source_component", "hands-digits", "source_component is"),
    ("candidate_sha256", "abc123", "not a full lowercase sha256"),
])
def test_a_wrong_header_field_is_refused_by_name(field, value, needle):
    doc = good()
    doc[field] = value
    problems = FC.refusals(doc)
    assert any(needle in p for p in problems), problems


def test_a_missing_field_is_refused_rather_than_defaulted():
    for field in FC.REQUIRED_FIELDS:
        doc = good()
        doc.pop(field)
        assert any(field in p and "missing" in p for p in FC.refusals(doc)), field


def test_a_record_naming_the_old_hand4a_attachment_is_refused():
    doc = good()
    doc["provenance"] = {"from": "contracts/attachment/hand4a-left.json"}
    assert any("hand4a" in p for p in FC.refusals(doc))


def test_a_record_naming_an_obsolete_lord_beeruz_connector_is_refused():
    doc = good()
    doc["derived_from"] = "lord-beeruz-wrist-left-r1"
    assert any("Lord Beeruz" in p or "NEGATIVE_CONTROL" in p for p in FC.refusals(doc))


def test_a_record_carrying_a_collar_is_refused():
    doc = good()
    doc["collar"] = {"depth_mm": 46.0}
    assert any("collar" in p for p in FC.refusals(doc))


def test_an_edited_ring_no_longer_matches_its_digest():
    doc = good()
    ring = [list(p) for p in doc["ring_m"]]
    ring[3][0] += 1e-6
    doc["ring_m"] = ring
    assert any("ring_digest does not reproduce" in p for p in FC.refusals(doc))


def test_a_reordered_ring_is_a_different_seam():
    """Order is part of the identity. Same points, rotated by one, must refuse."""
    doc = good()
    doc["ring_m"] = doc["ring_m"][1:] + doc["ring_m"][:1]
    assert any("ring_digest does not reproduce" in p for p in FC.refusals(doc))


def test_a_perimeter_that_disagrees_with_its_own_ring_is_refused():
    doc = good()
    doc["perimeter_m"] = doc["perimeter_m"] * 1.01
    assert any("disagrees with the ring" in p for p in FC.refusals(doc))


def test_a_frame_carrying_a_reflection_is_refused_because_it_would_mirror_the_hand():
    doc = good()
    doc["frame"]["z"] = [-c for c in doc["frame"]["z"]]
    assert any("reflection" in p and "mirror" in p for p in FC.refusals(doc))


def test_a_frame_that_is_not_orthonormal_is_refused():
    doc = good()
    doc["frame"]["y"] = [2.0 * c for c in doc["frame"]["y"]]
    assert any("orthonormal" in p for p in FC.refusals(doc))


def test_a_ring_that_never_met_the_candidate_surface_is_UNMEASURED_and_refused():
    doc = good()
    doc["fit_to_candidate"] = {"method": "none"}
    assert any("UNMEASURED" in p for p in FC.refusals(doc))


def test_a_ring_standing_off_the_candidate_surface_is_refused():
    doc = good()
    doc["fit_to_candidate"] = {"max_mm": 4.0, "samples": 24}
    assert any("opens a ledge" in p for p in FC.refusals(doc))


def test_a_non_numeric_fit_is_not_a_measurement():
    doc = good()
    doc["fit_to_candidate"] = {"max_mm": "fine"}
    assert any("not a number" in p for p in FC.refusals(doc))


def test_winding_inherited_from_the_other_side_is_refused():
    doc = good()
    doc["winding"]["copied_or_mirrored_from_the_other_side"] = True
    assert any("copied or mirrored" in p for p in FC.refusals(doc))


def test_winding_that_was_never_measured_on_this_side_is_refused():
    doc = good()
    doc["winding"]["measured_on_this_side"] = False
    assert any("measured on this side" in p for p in FC.refusals(doc))


def test_a_ring_of_a_different_length_than_the_interface_is_refused():
    side = "Left"
    blk = interface(side)
    doc = good(side)
    ring = doc["ring_m"][:-1]
    doc["ring_m"] = ring
    doc["ring_digest"] = loop_digest(ring)
    doc["perimeter_m"] = FC.perimeter_m(np.asarray(ring))
    problems = FC.refusals(doc, interface_block=blk)
    assert any("stitching to different curves" in p for p in problems), problems


def test_a_record_bound_to_the_wrong_interface_is_refused():
    doc = good("Left")
    problems = FC.refusals(doc, interface_block=interface("Right"))
    assert any("different seam" in p for p in problems), problems


def test_the_same_ring_on_both_sides_is_refused_as_a_copy():
    left = good("Left")
    right = copy.deepcopy(left)
    right["side"] = "Right"
    assert any("SAME ring digest" in p for p in FC.pair_refusals(left, right))


def test_two_sides_from_different_candidates_are_refused():
    left, right = good("Left"), good("Right")
    right["candidate_sha256"] = "b" * 64
    assert any("different candidates" in p for p in FC.pair_refusals(left, right))


def test_two_sides_winding_the_same_way_mean_one_sense_was_inherited():
    left, right = good("Left"), good("Right")
    right["winding"]["sense"] = left["winding"]["sense"]
    assert any("inherited" in p for p in FC.pair_refusals(left, right))


def test_the_builder_refuses_to_emit_a_record_without_fit_evidence():
    with pytest.raises(FC.ForearmConnectorError) as e:
        FC.build_record("Left", ring_for("Left"), "a" * 64, interface("Left"),
                        axis_for("Left"), {"samples": 24})
    assert "UNMEASURED" in str(e.value)


def test_the_builder_refuses_a_ring_that_is_not_a_ring():
    with pytest.raises(FC.ForearmConnectorError):
        FC.build_record("Left", np.zeros((2, 3)), "a" * 64, interface("Left"),
                        axis_for("Left"), {"max_mm": 0.0})


def test_the_builder_refuses_an_unknown_side():
    with pytest.raises(FC.ForearmConnectorError):
        FC.build_record("Middle", ring_for("Left"), "a" * 64, interface("Left"),
                        axis_for("Left"), {"max_mm": 0.0})


# ------------------------------------------------- against the live contract
def test_the_bound_interface_record_still_carries_both_wrists():
    doc = json.loads(GEO.read_text(encoding="utf-8"))
    for key in ("wrist-left", "wrist-right"):
        blk = doc["interfaces"][key]
        assert blk["loop"]["vertex_count"] == 24
        assert blk["loop"]["closed"] is True
        assert blk["loop"]["self_intersecting"] is False


def test_the_bound_interface_digests_still_reproduce():
    doc = json.loads(GEO.read_text(encoding="utf-8"))
    for key in ("wrist-left", "wrist-right"):
        blk = doc["interfaces"][key]
        assert loop_digest(blk["loop"]["ordered_points_m"]) == blk["loop"]["digest"]
        rc = blk["reconciled_into_candidate_frame"]
        assert loop_digest(rc["ordered_points_m"]) == rc["digest"]


def test_the_consumer_would_accept_what_this_producer_emits():
    """The point of the whole module: hands_digits.require_connectors has never
    had a producer, so this asserts the two actually meet."""
    pytest.importorskip("numpy")
    from blender_scripts.authoring.lord_z import hands_digits
    records = {side: good(side) for side in ("Left", "Right")}
    out = hands_digits.require_connectors(records)
    assert set(out) == {"Left", "Right"}
    for side in ("Left", "Right"):
        assert out[side].side == side
        assert out[side].source_component == "forearms-wrists"
        assert out[side].ring.shape == (24, 3)
