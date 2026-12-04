"""The arm landmark producer states its rule and refuses what it cannot name."""
from __future__ import annotations

import pytest

from factory.qa import armlandmarks as AL


def _side(minima, radius):
    stations = [{"along_mm": float(a), "arc_mm": float(a), "centre_mm": [a, 0.0, 0.0],
                 "equivalent_radius_smoothed_mm": radius(a)} for a in range(-20, 421, 2)]
    return {"axis": {"chord_mm": 421.0}, "stations": stations,
            "minima": [{"along_mm": float(m)} for m in minima]}


def _radius(a):
    # waists at 66, 220, 350; bellies between; a shoulder maximum near the start
    import math
    return 50 + 3 * math.cos((a - 20) / 30.0) if a < 66 else (
        52 - abs(a - 140) / 40 if a < 220 else (49 - abs(a - 240) / 30 if a < 350 else 42))


def test_three_inner_waists_and_the_extremes_between_them():
    got = AL.side_landmarks(_side([66, 220, 350], _radius))
    assert [got[n]["along_mm"] for n in ("proximal_waist", "elbow_waist", "wrist_waist")] == [66, 220, 350]
    order = [got[n]["along_mm"] for n in AL.ORDER]
    assert order == sorted(order)


def test_a_minimum_where_the_torso_meets_the_arm_is_not_a_waist():
    """The source's Right arm carries one at along 10 mm (22 mm prominence)."""
    got = AL.side_landmarks(_side([10, 66, 220, 350], _radius))
    assert got["proximal_waist"]["along_mm"] == 66


@pytest.mark.parametrize("minima", [[66, 220], [66, 150, 220, 350]])
def test_anything_but_three_inner_waists_is_refused(minima):
    with pytest.raises(AL.LandmarkError, match="exactly three waists"):
        AL.side_landmarks(_side(minima, _radius))


def test_the_historical_file_is_not_claimed_to_be_reproduced():
    """Its picks follow no single rule (FINDINGS 12-13.1); the producer's
    waists land within 0-14 mm of them, and it says it states its own rule."""
    assert "no single rule" in AL.__doc__
