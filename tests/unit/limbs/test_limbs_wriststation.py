"""factory.limbs.wriststation: the hand attaches at an ELECTED anatomical
wrist, and the join hides inside the cuff; the cuff never elects."""
from __future__ import annotations

import pytest

from factory.limbs import wriststation as WS


def _report(cue_st=139.0, extent=16.0, distal=(131.0, 133.5, 136.5), L=204.3):
    return {"frame": {"origin_m": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0], "forearm_length_mm": L},
            "source_wrist_cue": {"station_mm": cue_st, "mean_radius_mm": 38.0,
                                 "valley": {"extent_mm": extent}},
            "borders_summary_mm": {"distal": list(distal)}}


def test_two_agreeing_measured_cues_elect_the_wrist_and_the_join_hides_inside():
    got = WS.wrist_stations(_report(), [133.5, 0.0, 0.0], [0.0, 0.0, 0.0],
                            socket_inset_mm=8.0, rim_inset_mm=3.0)
    assert got["wrist_mm"] == pytest.approx(136.25)
    assert got["socket_mm"] == pytest.approx(123.0) and got["rim_mm"] == pytest.approx(128.0)
    assert got["wrist_at_mm"] == pytest.approx(13.25) and got["rim_at_mm"] == pytest.approx(5.0)
    # the rig's declared head is reported, never used
    assert got["rig_hand_head_minus_wrist_mm"] == pytest.approx(204.3 - 136.25)
    assert got["cuff_distal_border_mm"]["role"].startswith("hides the join")


def test_cues_that_disagree_beyond_the_source_uncertainty_refuse():
    with pytest.raises(WS.WristStationError, match="do not agree"):
        WS.wrist_stations(_report(cue_st=175.0, extent=6.0), [133.5, 0, 0], [0, 0, 0],
                          socket_inset_mm=8.0, rim_inset_mm=3.0)


def test_no_valley_measured_refuses_rather_than_guessing_a_tolerance():
    r = _report()
    r["source_wrist_cue"]["valley"] = {"extent_mm": None}
    with pytest.raises(WS.WristStationError, match="extent"):
        WS.wrist_stations(r, [133.5, 0, 0], [0, 0, 0], socket_inset_mm=8.0, rim_inset_mm=3.0)


def test_a_join_that_would_sit_outside_the_cuff_refuses():
    with pytest.raises(WS.WristStationError, match="inside the cuff"):
        WS.wrist_stations(_report(), [133.5, 0, 0], [0, 0, 0], socket_inset_mm=2.0, rim_inset_mm=3.0)


def test_the_registration_offset_moves_the_centreline_cue_into_the_subject():
    got = WS.wrist_stations(_report(), [130.0, 0, 0], [3.5, 0, 0], socket_inset_mm=8.0, rim_inset_mm=3.0)
    assert got["cues"][0]["along"] == pytest.approx(133.5)
