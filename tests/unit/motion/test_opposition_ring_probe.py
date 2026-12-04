"""The opposition sweep closes Ring in a whole-hand probe.

`declared_digits_not_measured: ["Ring"]` on the arm-v4 candidate came
from `pinchboards.PROBE_VOCABULARY` naming "Index, Middle, Little" (a
four-digit hand) for the grip probes. `hand_sweep.closed_digits`
decides the set per hand; the vocabulary the boards render from is
untouched.
"""
from __future__ import annotations

import pytest

from blender_scripts.authoring.motion import hand_sweep
from factory.motion import pinchboards, sweep


def _spec(probe):
    return pinchboards.resolve_probe(probe)


FOUR = ["Index", "Middle", "Little"]
FIVE = ["Index", "Middle", "Ring", "Little"]


@pytest.mark.parametrize("probe", ["grip", "object_hold"])
def test_a_five_digit_hand_closes_ring_in_the_whole_hand_probes(probe):
    assert hand_sweep.closed_digits(probe, _spec(probe), FIVE) == FIVE


@pytest.mark.parametrize("probe", ["grip", "object_hold"])
def test_a_four_digit_hand_closes_exactly_what_it_always_did(probe):
    assert (sorted(hand_sweep.closed_digits(probe, _spec(probe), FOUR))
            == sorted(_spec(probe)["closed_fingers"]))


def test_the_pinch_still_closes_only_the_index():
    assert hand_sweep.closed_digits("pinch", _spec("pinch"), FIVE) == [
        "Index"]


def test_a_pinch_on_a_hand_without_the_named_finger_falls_back():
    assert hand_sweep.closed_digits(
        "pinch", _spec("pinch"), ["Middle", "Little"]) == ["Middle"]


def test_the_board_vocabulary_is_unchanged():
    assert pinchboards.PROBE_VOCABULARY["grip"]["closed_fingers"] == (
        "Index", "Middle", "Little")


def test_ring_in_the_samples_clears_declared_digits_not_measured():
    """The fact the certificate reads: with Ring in a sample's digits it
    is measured, without it it is named as not measured."""
    thumb_and_three = [{"digit": "Thumb",
                        "digits": ["Thumb", "Index", "Middle", "Little"]}]
    with_ring = [{"digit": "Thumb",
                  "digits": ["Thumb", "Index", "Middle", "Ring", "Little"]}]
    declared = ["Thumb", "Index", "Middle", "Ring", "Little"]
    assert sweep.analyse_hand_sweep(thumb_and_three, declared)[
        "declared_digits_not_measured"] == ["Ring"]
    assert sweep.analyse_hand_sweep(with_ring, declared)[
        "declared_digits_not_measured"] == []
