"""The rejected column: routed by region, or refused by name.

The brief's warning is the whole test file: "there is no single 'the
rejected build' — route by region from the committed records, or a hand
defect ends up beside a shoulder candidate."
"""

from __future__ import annotations

import pytest

from factory.packet import routing
from factory.packet.contracts import (
    BriefRegion,
    PacketDriverError,
    Refusal,
    Subject,
)


def test_a_hand_cell_routes_to_exactly_one_artefact():
    """All five hand regions record the same rejection, so a hand cell
    needs no narrowing."""
    route = routing.route(Subject.HAND)
    assert route["granted"] is True
    assert route["leg_id"] == "collapsed_hand"
    assert sorted(route["covers_regions"]) == [
        "index", "little", "middle", "palm", "thumb"]
    assert route["rigged"] is True


def test_an_unfocused_body_cell_refuses_rather_than_picking_one():
    """The body spans regions owned by TWO rejected artefacts. Picking
    either puts one region's defect beside another region's candidate."""
    route = routing.route(Subject.BODY)
    assert route["granted"] is False
    assert route["refusal"] == Refusal.AMBIGUOUS_REJECTED_ROUTE.value
    assert route["candidates"] == ["low_shoulder", "tube_arm"]
    assert set(route["would_have_been"]) == {"low_shoulder", "tube_arm"}
    assert "narrowing the cell to one region" in route["unblocked_by"]


def test_the_two_body_artefacts_own_disjoint_region_sets():
    """Which is why the ambiguity is real and not a lookup bug."""
    route = routing.route(Subject.BODY)
    shoulder = set(route["would_have_been"]["low_shoulder"]["regions"])
    arm = set(route["would_have_been"]["tube_arm"]["regions"])
    assert shoulder == {"shoulder", "deltoid", "axilla"}
    assert arm == {"bicep", "tricep", "elbow", "forearm"}
    assert shoulder & arm == set()


@pytest.mark.parametrize("region,expected", [
    (BriefRegion.SHOULDER, "low_shoulder"),
    (BriefRegion.DELTOID, "low_shoulder"),
    (BriefRegion.AXILLA, "low_shoulder"),
    (BriefRegion.BICEP, "tube_arm"),
    (BriefRegion.TRICEP, "tube_arm"),
    (BriefRegion.ELBOW, "tube_arm"),
    (BriefRegion.FOREARM, "tube_arm"),
])
def test_narrowing_a_body_cell_to_a_region_routes_it(region, expected):
    route = routing.route(Subject.BODY, region=region)
    assert route["granted"] is True
    assert route["leg_id"] == expected
    assert route["region_focus"] == region.value


def test_the_wrist_refuses_differently_from_the_ambiguous_case():
    """`wrist` has no recorded rejection at all. "More than one answer"
    and "no answer was ever recorded" are different facts and the packet
    reports them differently."""
    route = routing.route(Subject.BODY, region=BriefRegion.WRIST)
    assert route["granted"] is False
    assert route["refusal"] == Refusal.NO_REJECTED_ARTEFACT.value
    assert route["refusal"] != Refusal.AMBIGUOUS_REJECTED_ROUTE.value
    assert "legs.json" in route["unblocked_by"]


def test_routing_a_hand_cell_through_an_arm_region_raises():
    """It is the same mistake as not routing at all, so it is not a soft
    refusal."""
    with pytest.raises(PacketDriverError) as exc:
        routing.route(Subject.HAND, region=BriefRegion.DELTOID)
    assert "does not contain" in str(exc.value)


def test_an_unfocused_body_route_names_the_region_it_could_not_cover():
    route = routing.route(Subject.BODY)
    unrecorded = [r["region"]
                  for r in route["regions_with_no_recorded_rejection"]]
    assert unrecorded == ["wrist"]


def test_focus_options_lists_the_unusable_entries_too():
    """A menu that silently omits its refusals is how somebody concludes
    `wrist` was never asked about."""
    options = {o["region"]: o for o in routing.focus_options(Subject.BODY)}
    assert set(options) == {"shoulder", "deltoid", "axilla", "bicep",
                            "tricep", "elbow", "forearm", "wrist"}
    assert options["wrist"]["routes_to"] is None
    assert options["wrist"]["refusal"] == \
        Refusal.NO_REJECTED_ARTEFACT.value
    assert options["deltoid"]["routes_to"] == "low_shoulder"


def test_a_granted_route_carries_what_it_was_rejected_for_and_by_whom():
    route = routing.route(Subject.HAND)
    assert "interpenetration" in route["rejected_for"]
    assert "Gary Barrios" in route["rejected_by"]
    assert route["do_not_conclude"].startswith("anything about the shoulder")


def test_the_plans_world_lock_label_names_an_artefact_that_does_not_exist():
    """The fact `board_render.lock_verdict` rests on, re-derived: the
    seven views the plan uses are backed by THREE different rejected
    artefacts, so `camera_locked_to: "rejected"` is under-specified."""
    audit = routing.route_audit()
    assert audit["distinct_rejected_artefacts_across_primary_views"] == [
        "collapsed_hand", "low_shoulder", "tube_arm"]
    per_view = audit["primary_views_to_rejected_artefact"]
    assert per_view["shoulder_coronal_l"] == ["low_shoulder"]
    assert per_view["arm_anterior_l"] == ["tube_arm"]
    assert per_view["hand_palmar_l"] == ["collapsed_hand"]
    assert "no `rejected` singular" in \
        audit["why_the_plan_label_is_underspecified"]


def test_the_route_audit_is_deterministic():
    assert routing.route_audit()["route_digest"] == \
        routing.route_audit()["route_digest"]
