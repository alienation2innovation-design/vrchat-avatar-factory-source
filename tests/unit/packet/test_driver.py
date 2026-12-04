"""The ninety panels, and the five refusals that are the actual product."""

from __future__ import annotations

import pytest

from factory.motion import deformharness as dh
from factory.packet import driver
from factory.packet.contracts import (
    Comparability,
    PacketDriverError,
    PanelKind,
    PanelState,
    PoseId,
    Refusal,
)


@pytest.fixture(scope="module")
def packet():
    return driver.packet()


@pytest.fixture(scope="module")
def focused():
    return driver.packet(region_focus="deltoid")


# ---------------------------------------------------------------------
# the shape
# ---------------------------------------------------------------------

def test_thirty_cells_and_ninety_leg_panels(packet):
    census = packet["census"]
    assert census["cells"] == 30
    assert census["leg_panels"] == 90
    assert census["authority_panels"] == 30
    assert sum(census["panel_states"].values()) == 90


def test_every_cell_id_and_every_board_filename_is_unique(packet):
    ids = [row["cell_id"] for row in packet["rows"]]
    boards = [f"{row['region']}__{row['pose']}" for row in packet["rows"]]
    assert len(set(ids)) == 30
    assert len(set(boards)) == 30


def test_no_board_filename_contains_a_character_windows_refuses(packet):
    """`board_id` becomes a filename. A colon is legal in the cell id and
    is not legal in a Windows path, which is why the two differ."""
    for row in packet["rows"]:
        name = f"{row['region']}__{row['pose']}.png"
        assert not set(name) & set(':*?"<>|\\/')
        assert ":" in row["cell_id"]


def test_the_cells_are_the_harnesss_cells_in_the_harnesss_order(packet):
    expected = [f"{c.subject}:{c.view}:{c.pose}" for c in dh.matrix()]
    assert [row["cell_id"] for row in packet["rows"]] == expected


# ---------------------------------------------------------------------
# refusal 1 — the original is in every row and never certifiable
# ---------------------------------------------------------------------

def test_the_approved_original_appears_in_every_one_of_the_thirty_cells(
        packet):
    for row in packet["rows"]:
        panel = next(p for p in row["panels"]
                     if p["leg_id"] == "approved_master")
        assert panel["pose"] == PoseId.AS_AUTHORED.value
        assert panel["pose_mismatch"] is True
        assert panel["refusal"] == Refusal.IMPOSSIBLE_NO_ARMATURE.value
        assert panel["rigged"] is False


def test_the_original_is_never_marked_impossible_and_never_dropped(packet):
    """Shown and labelled beats absent. Marking it IMPOSSIBLE in every
    posed row and dropping it is the failure this packet exists to
    prevent."""
    for row in packet["rows"]:
        panel = next(p for p in row["panels"]
                     if p["leg_id"] == "approved_master")
        assert panel["state"] != PanelState.IMPOSSIBLE.value


def test_the_original_carries_its_measured_pose_in_every_cell(packet):
    for row in packet["rows"]:
        detail = next(p for p in row["panels"]
                      if p["leg_id"] == "approved_master"
                      )["pose_mismatch_detail"]
        assert detail["abduction_from_vertical_deg"] == {
            "L": 44.433, "R": 44.1915}
        assert detail["elbow_flexion_deg"] == {"L": 15.397, "R": 14.582}
        assert detail["row_pose"] == row["pose"]


def test_no_pair_involving_the_original_is_ever_certifiable(packet):
    for row in packet["rows"]:
        for pair in row["pairs"]:
            if "approved_master" in pair["between"]:
                assert pair["certifiable"] is False


def test_the_original_is_pose_confounded_wherever_a_second_render_exists(
        packet):
    """A confound needs two things. In the eight cells where every other
    render is IMPOSSIBLE there is nothing to be confounded WITH, and the
    only pair left is against drawn artwork, which is NOT_COMPARABLE for
    a reason about the medium."""
    confounded, alone = [], []
    for row in packet["rows"]:
        live = [p for p in row["panels"]
                if p["kind"] == PanelKind.MATCHED.value
                and p["state"] != PanelState.IMPOSSIBLE.value]
        target = confounded if len(live) > 1 else alone
        target.append(row["cell_id"])
    assert len(confounded) == 22
    assert len(alone) == 8
    for row in packet["rows"]:
        if row["cell_id"] not in confounded:
            continue
        assert any(
            p["intended_comparability"] ==
            Comparability.POSE_CONFOUNDED.value
            and "approved_master" in p["between"]
            for p in row["pairs"]), row["cell_id"]


# ---------------------------------------------------------------------
# refusal 2 — the rest frame is not a pass
# ---------------------------------------------------------------------

def test_the_three_rest_frame_poses_are_named_and_are_the_expected_three(
        packet):
    poses = {row["pose"] for row in packet["rows"]
             if row["cell_id"] in packet["census"]["rest_frame_cells"]}
    assert poses == {"tpose", "abduction_90", "open_hand"}
    assert len(packet["census"]["rest_frame_cells"]) == 10


def test_a_rest_frame_cell_refuses_to_be_asked_for_a_deformation(packet):
    for row in packet["rows"]:
        if row["reachability"]["state"] != dh.REST_EQUIVALENT:
            continue
        assert row["deformation"]["askable"] is False
        assert "1.000 BY CONSTRUCTION" in row["deformation"]["why"]
        assert row["deformation"]["expectations"] == []


def test_a_certifiable_pair_on_a_rest_frame_pose_says_so_in_the_pair(
        packet):
    """It is comparable as a PICTURE and is not evidence that the skin
    deforms. Both halves have to be on the pair, or the sheet presents a
    1.000 as a pass."""
    for row in packet["rows"]:
        rest = row["reachability"]["state"] == dh.REST_EQUIVALENT
        for pair in row["pairs"]:
            if not pair["certifiable"]:
                continue
            assert ("rest_frame_note" in pair) is rest


def test_a_strikeable_cell_carries_the_expectations_it_will_be_scored_by(
        packet):
    row = next(r for r in packet["rows"] if r["cell_id"] == "hand:palm:fist")
    assert row["deformation"]["askable"] is True
    assert row["deformation"]["expectations"]
    assert row["deformation"]["scored_by"].endswith("score_pose")


# ---------------------------------------------------------------------
# refusal 3 — the rejected column routes or refuses
# ---------------------------------------------------------------------

def test_twenty_body_panels_refuse_to_name_a_rejected_artefact(packet):
    census = packet["census"]
    assert len(census["ambiguous_route_cells"]) == 20
    assert census["panel_refusals"][
        Refusal.AMBIGUOUS_REJECTED_ROUTE.value] == 20
    assert all(c.startswith("body:") for c in census["ambiguous_route_cells"])


def test_narrowing_to_a_region_removes_every_ambiguous_route(focused):
    assert focused["census"]["ambiguous_route_cells"] == []
    assert Refusal.AMBIGUOUS_REJECTED_ROUTE.value not in \
        focused["census"]["panel_refusals"]


def test_narrowing_the_region_does_NOT_unblock_the_body_half(packet, focused):
    """The single most useful fact in the packet. The body cells stay
    uncertifiable after routing, because what blocks them is the missing
    whole-body camera and not the rejected column."""
    assert focused["census"]["certifiable_cell_count"] == \
        packet["census"]["certifiable_cell_count"] == 6
    assert all(c.startswith("hand:")
               for c in focused["census"]["cells_with_a_certifiable_pair"])


def test_a_hand_cell_routes_to_the_build_gary_wore(packet):
    row = next(r for r in packet["rows"]
               if r["cell_id"] == "hand:back_of_hand:point")
    rejected = next(p for p in row["panels"] if p["leg"] == "rejected")
    assert rejected["leg_id"] == "collapsed_hand"
    assert rejected["state"] == PanelState.PENDING_RENDER.value
    assert rejected["artefact_sha256"].startswith("9fae9b36")


# ---------------------------------------------------------------------
# refusal 4 — an unframeable row says so
# ---------------------------------------------------------------------

def test_all_twenty_body_cells_have_no_grounded_camera_recipe(packet):
    cells = packet["census"]["ungrounded_camera_cells"]
    assert len(cells) == 20
    assert all(c.startswith("body:") for c in cells)


def test_no_matched_comparable_pair_is_ever_drawn_on_an_ungrounded_view(
        packet, focused):
    for body in (packet, focused):
        for row in body["rows"]:
            if row["camera_recipe"]["grounded"]:
                continue
            assert not any(
                p["intended_comparability"] ==
                Comparability.MATCHED_COMPARABLE.value
                for p in row["pairs"]), row["cell_id"]


def test_an_ungrounded_pair_states_what_it_may_still_be_used_for(focused):
    """Not an over-refusal: gross silhouette and structure is a real
    thing a human can judge, and the pair says exactly that."""
    row = next(r for r in focused["rows"]
               if r["cell_id"] == "body:front:elbow_90")
    pair = next(p for p in row["pairs"]
                if set(p["between"]) == {"low_shoulder", "z3_candidates"})
    assert pair["refusal"] == Refusal.UNGROUNDED_CAMERA_RECIPE.value
    assert pair["board_render_row_verdict"] == "CAMERA_CONFOUNDED"
    assert "gross silhouette and structure" in pair["may_conclude"]


# ---------------------------------------------------------------------
# refusal 5 — three poses cannot be struck at all
# ---------------------------------------------------------------------

def test_the_three_blocked_poses_are_named_and_are_gary_s_required_two(
        packet):
    poses = {row["pose"] for row in packet["rows"]
             if row["cell_id"] in packet["census"]["blocked_contract_cells"]}
    assert poses == {"arms_down", "pinch", "opposition"}
    assert packet["opposition_conflict"]["consequence"].count("REQUIRED")


def test_a_blocked_cell_is_impossible_and_not_filled_with_the_rest_frame(
        packet):
    for row in packet["rows"]:
        if row["reachability"]["state"] != dh.BLOCKED_CONTRACT:
            continue
        for panel in row["panels"]:
            if panel["leg"] in ("rejected", "new"):
                assert panel["state"] == PanelState.IMPOSSIBLE.value
        assert row["deformation"]["askable"] is False


def test_a_blocked_cell_says_what_would_unblock_it(packet):
    row = next(r for r in packet["rows"]
               if r["cell_id"] == "hand:palm:opposition")
    new = next(p for p in row["panels"] if p["leg"] == "new")
    assert new["refusal"] == Refusal.BLOCKED_CONTRACT.value
    assert "opposition_axis" in (new["unblocked_by"] or "")


# ---------------------------------------------------------------------
# the hand-pose seam
# ---------------------------------------------------------------------

def test_a_hand_pose_is_not_decided_by_the_body_pose_registry(packet):
    """`legs.can_supply` returns False for every hand pose because
    `PoseId` has no hand member. Taking that at face value would mark all
    thirty hand panels IMPOSSIBLE."""
    row = next(r for r in packet["rows"] if r["cell_id"] == "hand:palm:fist")
    for leg in ("rejected", "new"):
        panel = next(p for p in row["panels"] if p["leg"] == leg)
        check = panel["registry_supplies_check"]
        assert check["answerable"] is False, leg
        assert check["supplies"] is None, leg
        assert "all BODY poses" in check["why"]
        assert panel["state"] == PanelState.PENDING_RENDER.value, leg


def test_a_body_pose_still_consults_the_registry(packet):
    row = next(r for r in packet["rows"]
               if r["cell_id"] == "body:front:elbow_90")
    new = next(p for p in row["panels"] if p["leg"] == "new")
    assert new["registry_supplies_check"]["answerable"] is True
    assert new["registry_supplies_check"]["supplies"] is True


# ---------------------------------------------------------------------
# the drawn authority
# ---------------------------------------------------------------------

def test_every_cell_carries_the_governing_artwork(packet):
    """A packet that omits the governing authority is not a QA packet."""
    for row in packet["rows"]:
        drawn = next(p for p in row["panels"]
                     if p["kind"] == PanelKind.AUTHORITY.value)
        assert drawn["state"] == PanelState.RENDERED.value
        assert drawn["sheet_views"]


def test_the_three_quarter_sheet_view_is_restricted_and_labelled(packet):
    """One of Gary's four body views has no citable drawn authority at
    all, and relabelling a restricted grant upward is criterion 7 of the
    reference-grounding gate."""
    rows = [r for r in packet["rows"] if r["view"] == "three_quarter"]
    assert len(rows) == 5
    for row in rows:
        drawn = next(p for p in row["panels"]
                     if p["kind"] == PanelKind.AUTHORITY.value)
        assert drawn["authority"] == "RESTRICTED_DIAGNOSTIC"
        assert drawn["refusal"] == Refusal.AUTHORITY_RESTRICTED.value
        assert "RESTRICTED_DIAGNOSTIC" in drawn["caveat"]


def test_the_palm_sheet_view_is_primary_and_the_dorsal_one_is_caveated(
        packet):
    """The sheet carries exactly one hand drawing, granted PRIMARY for
    `palm`. Nothing declares which FACE it draws."""
    palm = next(r for r in packet["rows"] if r["view"] == "palm")
    dorsal = next(r for r in packet["rows"] if r["view"] == "back_of_hand")
    palm_panel = next(p for p in palm["panels"]
                      if p["kind"] == PanelKind.AUTHORITY.value)
    dorsal_panel = next(p for p in dorsal["panels"]
                        if p["kind"] == PanelKind.AUTHORITY.value)
    assert palm_panel["authority"] == "PRIMARY"
    assert palm_panel["caveat"] is None
    assert dorsal_panel["sheet_views"] == palm_panel["sheet_views"]
    assert "which FACE" in dorsal_panel["caveat"]


def test_no_pair_against_the_artwork_is_ever_certifiable(packet):
    for row in packet["rows"]:
        drawn = next(p for p in row["panels"]
                     if p["kind"] == PanelKind.AUTHORITY.value)
        for pair in row["pairs"]:
            if drawn["leg_id"] in pair["between"]:
                assert pair["certifiable"] is False
                assert pair["intended_comparability"] == \
                    Comparability.NOT_COMPARABLE.value


# ---------------------------------------------------------------------
# the numbers the sheet may and may not carry
# ---------------------------------------------------------------------

def test_both_bideltoid_numbers_are_carried_and_neither_is_picked(packet):
    block = packet["bideltoid"]
    assert block["primary_target_mm"] == 534.2
    assert block["lower_acceptable_boundary_mm"] == 523.5
    assert block["pick"].startswith("NEITHER")
    assert block["midpointing"] == "FORBIDDEN"


def test_the_provenance_caveat_travels_with_the_numbers(packet):
    """Ruling 6: never present a station number as though the geometry
    should have chased it. The row it is measured on samples shoulder
    slope 186 mm above the joint, on a garment crest."""
    caveat = packet["bideltoid"]["provenance_caveat"]
    assert "186 mm" in caveat
    assert "garment" in caveat


def test_the_midpoint_is_computed_so_the_validator_can_look_for_it(packet):
    """Computed rather than typed, so the check cannot be defeated by
    somebody writing the number a different way."""
    from factory.packet.contracts import canonical_json

    midpoint = (packet["bideltoid"]["primary_target_mm"]
                + packet["bideltoid"]["lower_acceptable_boundary_mm"]) / 2.0
    assert midpoint == 528.85
    assert str(midpoint) not in canonical_json(packet)


def test_the_unresolved_cap_depth_is_quoted_nowhere_but_its_own_block(
        packet):
    from factory.packet.contracts import canonical_json

    scanned = {k: v for k, v in packet.items() if k != "unquotable"}
    assert "MASTER_DELTOID_CAP_DEPTH" not in canonical_json(scanned)
    assert packet["unquotable"]["names"] == ["MASTER_DELTOID_CAP_DEPTH"]


# ---------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------

def test_the_packet_validates_itself_before_it_is_returned(packet):
    assert packet["validation"]["verdict"] == "PACKET_HONEST"
    assert packet["validation"]["problems"] == 0
    assert "NOT a statement that the avatar is right" in \
        packet["validation"]["what_that_means"]


def test_no_field_anywhere_in_the_packet_reads_as_a_decision(packet):
    """Reused from `visualqa.packet`, matched EXACTLY on the last path
    segment: a substring rule reported `approved_master`, the packet's
    own subject, as a decision."""
    from factory.visualqa.packet import FORBIDDEN_KEYS

    offenders = sorted({
        key.rsplit("/", 1)[-1] for key in driver._walk_keys(packet)
        if key.rsplit("/", 1)[-1].lower() in FORBIDDEN_KEYS})
    assert offenders == []


def test_validation_catches_a_dropped_original(packet):
    import copy

    broken = copy.deepcopy(packet)
    broken["rows"][0]["panels"] = [
        p for p in broken["rows"][0]["panels"]
        if p["leg_id"] != "approved_master"]
    with pytest.raises(PacketDriverError) as exc:
        driver.validate(broken)
    assert "approved original is missing" in str(exc.value)


def test_validation_catches_a_certifiable_pair_on_an_ungrounded_view(
        packet):
    import copy

    broken = copy.deepcopy(packet)
    row, pair = next(
        (r, p) for r in broken["rows"]
        if not r["camera_recipe"]["grounded"]
        for p in r["pairs"]
        if set(p["between"]) == {"approved_master", "z3_candidates"})
    pair["intended_comparability"] = Comparability.MATCHED_COMPARABLE.value
    with pytest.raises(PacketDriverError) as exc:
        driver.validate(broken)
    assert "no grounded camera recipe" in str(exc.value)


def test_validation_catches_a_host_side_world_lock_grant(packet):
    import copy

    broken = copy.deepcopy(packet)
    row = next(r for r in broken["rows"]
               if any(p["certifiable"] for p in r["pairs"]))
    row["camera_lock"]["granted"] = True
    with pytest.raises(PacketDriverError) as exc:
        driver.validate(broken)
    assert "granted by measurement" in str(exc.value)


def test_validation_reports_every_problem_at_once_never_first_only(packet):
    import copy

    broken = copy.deepcopy(packet)
    broken["rows"] = broken["rows"][:5]
    broken["rows"][0]["panels"] = [
        p for p in broken["rows"][0]["panels"]
        if p["leg_id"] != "approved_master"]
    with pytest.raises(PacketDriverError) as exc:
        driver.validate(broken)
    assert str(exc.value).startswith("2 packet problem(s)")


def test_the_packet_is_deterministic():
    import datetime as dt

    stamp = dt.datetime(2026, 9, 4, tzinfo=dt.UTC)
    a = driver.packet(now=stamp)
    b = driver.packet(now=stamp)
    assert a["packet_digest"] == b["packet_digest"]


def test_the_packet_says_out_loud_that_it_is_not_a_decision(packet):
    assert "Gary is the visual gate" in packet["what_this_is_not"]
    assert "renders_nothing" in packet
