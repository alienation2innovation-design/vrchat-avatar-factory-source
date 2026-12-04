"""The four declared REFERENCE GAPS, and that they cannot quietly vanish.

Gary's ruling makes flagging them a CONDITION of authoring without a
reference. So the interesting tests here are the ones that try to
remove a gap and are refused.
"""

from __future__ import annotations

import copy

import pytest

from factory.limbref.authority import regions_with_no_primary_view
from factory.visualqa import gaps as G, regions as R
from factory.visualqa.contracts import GroundingState, PacketError


def test_the_brief_names_four_gaps_and_they_are_all_here():
    assert G.gap_ids() == ("axilla_shape", "anatomical_wrist_radius",
                           "thumb_trajectory",
                           "individual_finger_geometry")


def test_four_gaps_cover_six_regions_and_the_arithmetic_is_shown():
    """Four and six are both right and they are different counts: the
    fourth gap covers index, middle and little."""
    assert len(G.DECLARED_GAPS) == 4
    assert len(G.regions_covered()) == 6
    block = G.gaps_block()
    assert "4 declared gaps cover 6 regions" in block["arithmetic"]


def test_the_two_independent_lists_agree():
    """The brief's four gaps and the authority contract's six
    no-primary-view regions are different documents about the same
    subject. They land on the same six regions."""
    contract = {r.value for r in regions_with_no_primary_view()}
    assert set(G.regions_covered()) == contract
    assert set(G.gapped_regions()) == contract


def test_every_gap_states_a_measured_reason_and_a_prohibition():
    for gap in G.DECLARED_GAPS:
        assert gap["why"].strip()
        assert gap["what_gary_is_being_shown"].strip()
        assert gap["may_not_be_closed_by"].strip()
        assert gap["regions"]


def test_the_finger_gap_carries_the_measured_lengths_not_the_stale_ones():
    """42.7 / 57.9 / 49.34 are STALE, 1.16x below the rig."""
    text = G.gap_for_region("index")["what_gary_is_being_shown"]
    assert "49.5331" in text and "67.1665" in text and "57.2321" in text
    assert "42.7" in text and "NOT the stale" in text


def test_no_declared_gap_region_reports_itself_grounded():
    report = G.assert_no_silent_upgrade()
    assert report["verdict"] == "NO_SILENT_UPGRADE"
    assert set(report["states"]) == set(G.regions_covered())
    assert GroundingState.GROUNDED.value not in report["states"].values()


def test_a_packet_that_dropped_a_gap_is_refused():
    packet = {"reference_gaps": G.gaps_block()}
    assert G.assert_declared(packet)["declared"] == 4

    mangled = copy.deepcopy(packet)
    mangled["reference_gaps"]["declared_gaps"] = [
        g for g in mangled["reference_gaps"]["declared_gaps"]
        if g["id"] != "thumb_trajectory"]
    with pytest.raises(PacketError, match="thumb_trajectory"):
        G.assert_declared(mangled)


def test_a_packet_with_no_gaps_block_at_all_is_refused():
    with pytest.raises(PacketError, match="no reference_gaps block"):
        G.assert_declared({})


def test_a_packet_that_stopped_flagging_a_region_is_refused():
    mangled = {"reference_gaps": copy.deepcopy(G.gaps_block())}
    mangled["reference_gaps"]["flagged_regions"] = [
        r for r in mangled["reference_gaps"]["flagged_regions"]
        if r != "wrist"]
    with pytest.raises(PacketError, match="wrist"):
        G.assert_declared(mangled)


def test_the_silent_upgrade_check_fires_when_a_gap_turns_grounded(
        monkeypatch):
    """The guard has to be able to fail, or it proves nothing.

    A gate that has never failed has never been tested, so this drives
    it with a region map that has quietly promoted the thumb.
    """
    real = R.grounding_of

    def promoted(region):
        if str(region) == "thumb":
            return GroundingState.GROUNDED
        return real(region)

    monkeypatch.setattr(G.regionmap, "grounding_of", promoted)
    with pytest.raises(PacketError, match="thumb"):
        G.assert_no_silent_upgrade()


def test_the_prohibition_is_recorded_verbatim():
    block = G.gaps_block()
    assert "may not be silently upgraded" in block["absolute_prohibition"]
    assert "midpointing" in block["absolute_prohibition"]
    assert "ANATOMY_PRIOR" in block["absolute_prohibition"]


def test_a_region_with_no_gap_returns_none():
    assert G.gap_for_region("shoulder") is None
    assert G.gap_for_region("thumb")["id"] == "thumb_trajectory"
