"""The THUMB's own curl/gesture election: opposition flexion.

THE DEFECT. Under the anatomical finger driver the opposable digit kept the
legacy distance-to-wrist election (`driver_applies: false`). Measured on
arm-v4 (28fc7569) that moved the thumb tip DORSALLY (into-palm -26 mm Left,
-18 mm Right) and SIDEWAYS (lateral fraction 0.86 / 0.93), so the fist and
gesture thumbs were not thumbs. The thumb now elects by what its closing
motion IS: palmar AND toward the fingers' side. None qualifying -> UNMEASURED
with the reason, never a fallback. Reuses the numpy fake rig of
test_hand_curl_driver.py (the fake Rig's `roll_deg` mixes local X/Z so a
cardinal can carry both components).
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.motion import hand_sweep as hs
import test_hand_curl_driver as base

FRAME = {"F": (0.0, 1.0, 0.0), "S": (1.0, 0.0, 0.0), "N": (0.0, 0.0, 1.0)}
TO_FINGERS = (-1.0, 0.0, 0.0)


def _c(axis, sign, d, **kw):
    return dict({"axis": axis, "sign": sign, "displacement": d}, **kw)


@pytest.fixture()
def rig(monkeypatch):
    fake_bpy = type("B", (), {"context": type("C", (), {
        "view_layer": type("L", (), {"update": lambda self: None})()})()})()
    monkeypatch.setattr(hs, "bpy", fake_bpy)
    monkeypatch.setattr(hs, "Vector", lambda v: base.V(v), raising=False)
    monkeypatch.delenv(hs.DRIVER_ENV, raising=False)
    # `_clear` / `_pose_digit` iterate `pose.bones`, which the shared fake
    # never needed to support.
    monkeypatch.setattr(base.Bones, "__iter__",
                        lambda self: iter(self.d.values()), raising=False)
    return base.Rig


# ------------------------------------------------------------ pure parts
def test_finger_side_direction_points_from_the_thumb_across_the_palm():
    u = hs.finger_side_direction((0.05, 0.09, 0.0),
                                 [(0.02, 0.09, 0.0), (-0.04, 0.09, 0.0)],
                                 FRAME)
    assert u == pytest.approx((-1.0, 0.0, 0.0))


def test_finger_side_direction_drops_normal_and_along_components():
    u = hs.finger_side_direction((0.05, 0.0, 0.0),
                                 [(-0.01, 0.30, 0.20)], FRAME)
    assert u == pytest.approx((-1.0, 0.0, 0.0))
    assert hs.finger_side_direction((0, 0, 0), [], FRAME) is None
    assert hs.finger_side_direction((0, 0, 0), [(0, 0.1, 0.1)],
                                    FRAME) is None


def test_opposition_flexion_is_elected_over_a_dorsal_sideways_winner():
    cands = [
        _c("X", 1.0, (-0.020, -0.010, 0.030)),   # palmar + toward fingers
        _c("Z", 1.0, (0.049, 0.015, -0.026)),    # the legacy winner: dorsal,
        _c("Z", -1.0, (0.010, 0.0, 0.049)),      # away from the fingers
        _c("Y", 1.0, (0.0, 0.0, 0.0)),
    ]
    out = hs.elect_opposition_flexion(cands, FRAME, TO_FINGERS)
    win = out["elected"]
    assert (win["axis"], win["sign"]) == ("X", 1.0)
    assert win["into_palm_mm"] > 0 and win["finger_side_mm"] > 0
    assert [r["qualifies"] for r in out["candidates"]] == [
        True, False, False, False]


def test_a_dorsal_or_away_from_fingers_motion_is_never_elected():
    for d in [(-0.03, 0.0, -0.03),      # toward fingers but dorsal
              (0.03, 0.0, 0.03),        # palmar but away from fingers
              (0.0, 0.0, 0.04),         # palmar only
              (-0.04, 0.0, 0.0)]:       # toward fingers only
        out = hs.elect_opposition_flexion([_c("X", 1.0, d)], FRAME,
                                          TO_FINGERS)
        assert out["elected"] is None, d
        assert "opposition flexion" in out["reason"]


def test_share_thresholds_are_the_documented_ones_and_inclusive():
    assert hs.MIN_THUMB_PALMAR_FRACTION == 0.35
    assert hs.MIN_THUMB_FINGER_SIDE_FRACTION == 0.25

    def unit(side, pal):
        n = math.sqrt(side ** 2 + pal ** 2)
        return (-side / n * 0.04, 0.0, pal / n * 0.04)
    ok = unit(0.30, 0.40)               # both shares clear their minimum
    bad = unit(0.10, 0.40)              # finger-side share ~0.24 < 0.25
    assert hs.elect_opposition_flexion([_c("X", 1.0, ok)], FRAME,
                                       TO_FINGERS)["elected"] is not None
    assert hs.elect_opposition_flexion([_c("X", 1.0, bad)], FRAME,
                                       TO_FINGERS)["elected"] is None


def test_motion_floor_refuses_a_twist_that_barely_moves_the_tip():
    tiny = (-0.0006, 0.0, 0.0008)
    out = hs.elect_opposition_flexion([_c("Y", 1.0, tiny)], FRAME,
                                      TO_FINGERS, reach=0.076)
    assert out["elected"] is None


# --------------------------------------------------------- on a fake rig
def test_rolled_thumb_elects_the_axis_that_carries_both_components(rig):
    r = rig(roll_deg=45.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert not hs.is_unmeasured(b), b
    assert b["election"] == hs.DRIVER_THUMB and b["driver_applies"] is True
    assert (b["axis"], b["sign"]) == ("Z", 1.0)
    assert b["into_palm_mm"] > 0 and b["finger_side_mm"] > 0
    assert b["hinge_source"].startswith("search")
    assert b["posed_full_curl"] is not None
    rec = hs.driver_summary({("Left", "Thumb"): b}, "hand.curl_graded")
    row = rec["sweeps"]["hand.curl_graded"]["Left.Thumb"]
    for key in ("axis", "sign", "election", "driver_applies", "into_palm_mm",
                "finger_side_mm", "finger_side_fraction", "along_hand_mm",
                "finger_side_dir", "posed_full_curl", "hinge_source"):
        assert key in row, key


def test_unrolled_thumb_is_refused_not_defaulted(rig):
    r = rig(roll_deg=0.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert hs.is_unmeasured(b)
    assert b["election"] == hs.DRIVER_THUMB and b["driver_applies"] is True
    assert "opposition flexion" in b["reason"]
    rec = hs.driver_summary({("Left", "Thumb"): b}, "hand.gestures")
    assert "Left.Thumb" in rec["unmeasured"]
    assert "Left.Thumb" not in rec["sweeps"]["hand.gestures"]
    # ...and an unmeasured bend is never posed
    calls = []
    original = hs._drive
    hs._drive = lambda *a, **k: calls.append(1)
    try:
        hs._pose_digit(base.Anatomy(), r, "Left", "Thumb", 1.0, b)
    finally:
        hs._drive = original
    assert calls == []


def test_finger_driver_is_untouched_by_the_thumb_election(rig):
    r = rig(roll_deg=0.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Index",
                        driver=hs.DRIVER_ANATOMICAL)
    assert b["election"] == hs.DRIVER_ANATOMICAL
    assert b["axis"] == "X"


def test_declared_hinge_is_the_only_candidate_and_never_replaced(
        rig, monkeypatch):
    r = rig(roll_deg=0.0)
    declared = {"axis": "X", "sign": 1.0,
                "axis_local": {"LeftThumbProximal": (1.0, 0.0, 0.0)},
                "source": "contract:opposition_axis"}
    monkeypatch.setattr(hs, "_declared_bend",
                        lambda *a, **k: dict(declared))
    # posing a free hinge needs mathutils; it is not what this test is about
    monkeypatch.setattr(hs, "_posed_full_curl", lambda *a, **k: None)
    # declared hinge that OPPOSES: elected, source recorded
    monkeypatch.setattr(hs, "_probe_declared",
                        lambda *a, **k: (-0.02, -0.01, 0.03))
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert not hs.is_unmeasured(b), b
    assert b["hinge_source"].startswith("contract")
    assert b["axis_local"] == declared["axis_local"]
    # declared hinge that does NOT oppose: refused, no cardinal fallback
    monkeypatch.setattr(hs, "_probe_declared",
                        lambda *a, **k: (0.03, 0.0, -0.03))
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert hs.is_unmeasured(b)
    assert "opposition flexion" in b["reason"]


def test_a_refused_declaration_is_unmeasured_with_its_reason(rig,
                                                             monkeypatch):
    r = rig(roll_deg=45.0)

    def boom(*a, **k):
        raise ValueError("contract requires basis X")
    monkeypatch.setattr(hs, "_declared_bend", boom)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert hs.is_unmeasured(b) and "declared hinge was refused" in b["reason"]


def test_legacy_mode_still_reproduces_the_old_thumb(rig):
    r = rig(roll_deg=0.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Thumb",
                        driver=hs.DRIVER_LEGACY)
    assert b["election"] == hs.DRIVER_LEGACY
    assert not hs.is_unmeasured(b)
