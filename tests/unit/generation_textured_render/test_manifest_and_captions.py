"""What a board must SAY about itself to count as evidence.

A textured board that does not state its lighting rig and its colour
management is not evidence: Filmic and Standard disagree about what
"the colours look right" means, and two boards from two different days
are not comparable unless both say which they used.
"""

from __future__ import annotations

import pytest

import afgen_textured_support as support

TR = support.TR


def test_the_six_caption_fields_are_all_present(synthetic_column):
    fields = TR.caption_fields(synthetic_column)
    assert set(fields) == {"candidate_id", "task_id_8", "policy",
                           "glb_sha256_8", "credit_cost",
                           "generation_wall_seconds"}


def test_an_unknown_cost_is_UNKNOWN_and_never_zero(synthetic_column):
    """`consumed_credits = None` means we do not know what we were
    charged. A board that printed 0 would have invented a fact about
    Gary's money."""
    fields = TR.caption_fields(synthetic_column)
    assert fields["credit_cost"] == "UNKNOWN"
    assert fields["generation_wall_seconds"] == "UNKNOWN"
    assert fields["task_id_8"] == "UNKNOWN"
    assert "0" != fields["credit_cost"]


def test_a_known_cost_is_printed_as_given():
    column = {"candidate_id": "c", "task_id": "0123456789abcdef",
              "policy_id": "p", "policy_version": "2",
              "glb_sha256": "a" * 64, "credit_cost": 12,
              "generation_wall_seconds": 41.5}
    fields = TR.caption_fields(column)
    assert fields["task_id_8"] == "01234567"
    assert fields["glb_sha256_8"] == "a" * 8
    assert fields["credit_cost"] == 12
    assert fields["generation_wall_seconds"] == 41.5
    assert fields["policy"] == "p 2"


def test_all_six_fields_reach_the_drawn_caption(synthetic_column):
    """In the pixels' own lines, not only in the JSON."""
    joined = " ".join(support.drawn_lines(
        TR.caption_lines(synthetic_column)))
    fields = TR.caption_fields(synthetic_column)
    assert str(fields["candidate_id"]).upper() in joined.upper()
    assert "TASK" in joined and "POLICY" in joined
    assert str(fields["glb_sha256_8"]).upper() in joined.upper()
    assert "CREDITS" in joined and "GEN SECONDS" in joined


def test_every_panel_reports_fits_in_frame(synthetic_column):
    """N2 shipped boards where 12% of the best candidate was outside
    the picture and Gary was choosing between heads he could not fully
    see."""
    for shot in synthetic_column["shots"]:
        assert "fits_in_frame" in shot["framing"]
        assert "vertices_in_frame_fraction" in shot["framing"]
        joined = " ".join(support.drawn_lines(
            TR.panel_lines(synthetic_column, shot, flavour="TEXTURED")))
        assert "IN FRAME" in joined


def test_every_panel_states_which_framing_rule_was_applied(
        synthetic_column):
    for shot in synthetic_column["shots"]:
        joined = " ".join(support.drawn_lines(
            TR.panel_lines(synthetic_column, shot, flavour="TEXTURED")))
        assert "FRAMING RULE" in joined
        assert shot["fit_region_applied"] in joined


def test_an_overflow_is_reported_as_an_overflow_not_cropped():
    """A subset fit overflows BY CONSTRUCTION and says so.

    The alternative -- crying wolf in amber on every full figure -- is
    how a real overflow gets ignored.
    """
    expected = {"vertices_in_frame_fraction": 0.28, "fits_in_frame":
                False, "overflow_expected": True}
    _colour, text = TR.ARB.framing_card_line(
        expected, TR.ARB.BAND_PER_CANDIDATE)
    assert "EXPECTED" in text
    surprise = {"vertices_in_frame_fraction": 0.88,
                "fits_in_frame": False}
    _colour, text = TR.ARB.framing_card_line(
        surprise, TR.ARB.BAND_ACCEPTED)
    assert "OFF THE PICTURE" in text


def test_the_header_tells_the_truth_about_shading():
    """The frozen header says 'flat grey Workbench, no materials'.

    That is true of the board it was written for and FALSE here, which
    is why this lane composes its own. If someone later swaps the
    frozen one back in, this test fails.
    """
    lines = " ".join(text for _colour, text in
                     TR.textured_header_lines("T", resolved={}))
    assert "FLAT GREY WORKBENCH, NO MATERIALS" not in lines
    assert TR.EEVEE_SETTINGS["engine"] in lines
    assert TR.LIGHTING_RIG_ID in lines
    assert "COLOUR MANAGEMENT" in lines

    frozen = " ".join(text for _colour, text in
                      TR.ARB.header_lines("T"))
    assert "FLAT GREY WORKBENCH" in frozen


def test_the_header_keeps_every_standing_disclaimer():
    lines = " ".join(text for _colour, text in
                     TR.textured_header_lines("T", resolved={}))
    assert "COMMERCIAL_USE_CLEARED = FALSE" in lines
    assert "NO RANKING, NO SCORE, NO RECOMMENDATION" in lines
    assert "VISUAL_PASS = PENDING" in lines
    assert "GARY IS THE VISUAL GATE" in lines
    assert "POSE_CAMERAS.JSON IS UNCHANGED" in lines
    assert "A PNG FILE HASH IS NOT PICTURE IDENTITY" in lines


def test_the_header_says_both_flavours_ship():
    lines = " ".join(text for _colour, text in
                     TR.textured_header_lines("T", resolved={}))
    assert "TEXTURE CAN HIDE A BAD SILHOUETTE" in lines


def test_the_lighting_rig_is_fixed_and_named():
    rig = TR.LIGHTING_RIGS[TR.LIGHTING_RIG_ID]
    assert rig["fixed_for_every_candidate"] is True
    assert rig["auto_exposure"] is False
    assert rig["hdri"] is None
    assert len(rig["lamps"]) == 3
    assert {lamp["name"] for lamp in rig["lamps"]} == {"KEY", "FILL",
                                                      "RIM"}


def test_the_colour_management_request_is_explicit():
    request = TR.COLOUR_MANAGEMENT_REQUEST
    assert request["view_transform"] == "Standard"
    assert request["look"] == "None"
    assert request["exposure"] == 0.0
    assert "Filmic" in request["why_standard"]


@pytest.mark.blender
def test_the_manifest_records_lighting_and_colour_management(rendered):
    manifest = rendered["manifest"]
    assert manifest["lighting"]["rig_id"] == TR.LIGHTING_RIG_ID
    colour = manifest["colour_management"]
    # Requested AND resolved, so a Blender that declined is visible.
    assert colour["requested"] == TR.COLOUR_MANAGEMENT_REQUEST
    assert colour["view_transform"]
    assert "look" in colour and "exposure" in colour


@pytest.mark.blender
def test_the_manifest_never_writes_a_verdict(rendered):
    manifest = rendered["manifest"]
    assert manifest["visual_pass"] == "PENDING"
    assert manifest["approves"] == "NOTHING."
    assert manifest["rights"]["commercial_use_cleared"] is False
    assert "ADVISORY" in manifest["machine_metrics_are"]
    text = str(manifest).upper()
    assert "VISUAL_PASS: PASS" not in text
    assert "APPROVED" not in text


@pytest.mark.blender
def test_the_manifest_does_not_claim_cross_machine_determinism(rendered):
    determinism = rendered["manifest"]["determinism"]
    assert "UNKNOWN" in determinism["textured_across_machines"]
    assert "NOT deterministic" in determinism["hosted_generation"]


@pytest.mark.blender
def test_every_panel_in_the_manifest_carries_fits_in_frame(rendered):
    panels = rendered["manifest"]["panels"]
    assert panels
    for panel in panels:
        assert isinstance(panel["fits_in_frame"], bool)
        assert panel["vertices_in_frame_fraction"] is not None
        assert panel["fit_region_applied"] in (
            TR.ARB.FIT_WHOLE_MESH, TR.ARB.FIT_HEAD_SUBSET)
