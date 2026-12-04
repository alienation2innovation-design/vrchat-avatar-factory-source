"""The whole-character board definition.

A diagnostic is a subset of the checkpoint, every row carries both
subjects, and no packet can carry a verdict or a claim that anyone saw
it.
"""
from __future__ import annotations

import pytest

from blender_scripts.authoring.lord_z import review_packet
from blender_scripts.authoring.lord_z import whole_character_boards as W


def test_eight_canonical_cameras_and_three_treatments():
    assert W.CANONICAL_CAMERAS == (
        "front", "back", "profile-left", "profile-right",
        "three-quarter-front-left", "three-quarter-front-right",
        "three-quarter-rear-left", "three-quarter-rear-right")
    assert W.TREATMENTS == ("clay", "textured", "wireframe")


def test_the_camera_set_matches_the_foundation_contract():
    """If these drift, a checkpoint asks for a view the renderer has no
    camera for, and the mismatch surfaces as a missing board."""
    from pathlib import Path
    from factory.components import contracts as C
    repo = Path(__file__).resolve().parents[3]
    declared = set(C.load_foundation(repo).document["review_cameras"])
    assert set(W.CANONICAL_CAMERAS) == declared - {"face"}


def test_every_checkpoint_row_carries_both_target_and_candidate():
    for row in W.checkpoint_boards("cand-1"):
        assert row["subjects"] == ("meshy-target", "candidate")


def test_every_row_is_the_complete_assembled_character():
    for row in W.checkpoint_boards("cand-1"):
        assert row["scope"] == "whole-character"


def test_checkpoint_is_every_camera_times_every_treatment():
    assert len(W.checkpoint_boards("cand-1")) == 8 * 3


def test_a_diagnostic_is_a_subset_of_the_checkpoint():
    checkpoint = {(r["camera_id"], r["treatment"])
                  for r in W.checkpoint_boards("cand-1")}
    for row in W.diagnostic_boards("cand-1"):
        assert (row["camera_id"], row["treatment"]) in checkpoint


def test_a_diagnostic_may_select_cameras_but_not_invent_them():
    rows = W.diagnostic_boards("cand-1", cameras=("front", "profile-left"))
    assert {r["camera_id"] for r in rows} == {"front", "profile-left"}
    with pytest.raises(review_packet.PacketError):
        W.diagnostic_boards("cand-1", cameras=("worms-eye",))


def test_a_diagnostic_may_not_invent_a_treatment():
    with pytest.raises(review_packet.PacketError):
        W.diagnostic_boards("cand-1", treatments=("toon",))


def test_a_packet_cannot_carry_a_verdict():
    with pytest.raises(review_packet.PacketError):
        W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                      remains=[], boards=[], kind="diagnostic",
                      verdict="APPROVE_VISUAL")


def test_no_packet_field_can_claim_anyone_saw_it():
    for banned in ("shown_to_gary", "shown", "seen_by", "acknowledged",
                   "displayed", "viewed"):
        with pytest.raises(review_packet.PacketError):
            W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                          remains=[], boards=[], kind="diagnostic",
                          **{banned: True})


def test_a_diagnostic_packet_is_not_binding_and_approves_nothing():
    packet = W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                           remains=[], boards=[], kind="diagnostic")
    assert packet["binding"] is False
    assert packet["approves"] == "NOTHING"


def test_a_checkpoint_packet_is_binding_and_uses_all_eight():
    packet = W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                           remains=[], boards=W.checkpoint_boards("c"),
                           kind="checkpoint")
    assert packet["binding"] is True
    assert len(packet["cameras"]) == 8
    assert "Gary" in packet["approves"]


def test_an_unknown_packet_kind_is_refused():
    with pytest.raises(review_packet.PacketError):
        W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                      remains=[], boards=[], kind="progress")
