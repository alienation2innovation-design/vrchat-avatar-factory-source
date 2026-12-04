# -*- coding: utf-8 -*-
"""Digit tip selection and naming, on synthetic hands with a known answer.

Every fixture here is NEGATIVE in the sense the repository means it: each one is
a hand that WOULD have fooled the previous instrument, asserted to no longer
fool it. A positive-only suite passes just as happily against a reader that
believes the first five maxima it meets.

The two defects these pin were both measured on the P-8k pair:

* `TIP_MERGE_M` merged tip candidates by EUCLIDEAN distance, so two maxima
  24 mm apart on one claw survived its 12 mm, took a slot in `merged[:5]` and
  pushed a real digit out. The evicted digit's vertices fell to a neighbour's
  basin, which then reported a 150 mm "little finger" beside an 18 mm stub.
* `name_digits` ordered the four fingers by projecting their palm-buried BASES
  onto `cross(hand_axis, palm_normal)`, and the palm normal came from an SVD
  axis whose sign is arbitrary. That named the LEFT hand backwards while the
  Right came out correct.
"""
import numpy as np
import pytest

from blender_scripts.authoring.lord_z import rig_correct_hands as RCH


# --------------------------------------------------------------------------
# a synthetic hand: a palm bar with five digit chains hanging off it
# --------------------------------------------------------------------------
PALM_Y = 0.020
STEP = 0.004


def build_hand(digit_x, digit_len, extra_bump=None):
    """(co, adj, region, wrist_ring) for a flat hand.

    `digit_x` places each digit across the palm and `digit_len` gives its length
    in metres. `extra_bump` is (digit_index, drop_m): a second chain grafted
    onto that digit `drop_m` below its tip, which is exactly the duplicate
    maximum the Euclidean merge could not see.
    """
    co, adj = [], []

    def add(p):
        co.append(np.asarray(p, dtype=float))
        adj.append([])
        return len(co) - 1

    def link(a, b):
        w = float(np.linalg.norm(co[a] - co[b]))
        adj[a].append((b, w))
        adj[b].append((a, w))

    # the palm: one row at y=0 (the wrist) and one at y=PALM_Y
    wrist_row, palm_row = [], []
    xs = sorted(digit_x)
    for x in xs:
        wrist_row.append(add((x, 0.0, 0.0)))
        palm_row.append(add((x, PALM_Y, 0.0)))
    for a, b in zip(wrist_row[:-1], wrist_row[1:]):
        link(a, b)
    for a, b in zip(palm_row[:-1], palm_row[1:]):
        link(a, b)
    for a, b in zip(wrist_row, palm_row):
        link(a, b)

    tips = []
    for i, (x, length) in enumerate(zip(digit_x, digit_len)):
        root = palm_row[xs.index(x)]
        prev, chain = root, []
        n = max(int(round(length / STEP)), 3)
        for k in range(1, n + 1):
            v = add((x, PALM_Y + k * STEP, 0.0))
            link(prev, v)
            chain.append(v)
            prev = v
        tips.append(prev)
        if extra_bump is not None and extra_bump[0] == i:
            drop = extra_bump[1]
            graft = chain[max(len(chain) - 1 - int(round(drop / STEP)), 0)]
            prev = graft
            for k in range(1, 4):
                v = add((x + 0.006 * k, co[graft][1] + 0.002 * k, 0.0))
                link(prev, v)
                prev = v
    region = list(range(len(co)))
    return np.array(co), adj, region, wrist_row


def five_finger_hand(**kw):
    # thumb short and at one end; middle longest; little shortest of the four
    return build_hand(digit_x=[0.000, 0.026, 0.052, 0.078, 0.104],
                      digit_len=[0.040, 0.090, 0.104, 0.092, 0.072], **kw)


def geodesic(co, adj, region, wrist):
    return RCH._dijkstra(adj, wrist, set(int(v) for v in region))


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------
def test_five_clean_digits_give_five_high_persistence_peaks():
    co, adj, region, wrist = five_finger_hand()
    g = geodesic(co, adj, region, wrist)
    tips, spectrum = RCH.select_digit_tips(g, adj, region, count=5)
    assert len(tips) == 5
    assert len(set(tips)) == 5
    finite = [p["persistence"] for p in spectrum[:5] if np.isfinite(p["persistence"])]
    assert all(p > 0.020 for p in finite), spectrum[:6]


def test_a_second_maximum_on_one_digit_is_not_a_sixth_digit():
    """The P-8k defect. The bump is 24 mm from its neighbour tip in space, so a
    12 mm Euclidean merge keeps it -- but it dies at a saddle just below itself."""
    co, adj, region, wrist = five_finger_hand(extra_bump=(2, 0.008))
    g = geodesic(co, adj, region, wrist)
    tips, spectrum = RCH.select_digit_tips(g, adj, region, count=5)
    assert len(tips) == 5
    # the bump is present in the spectrum but ranks below all five digits
    assert len(spectrum) >= 6
    weakest_kept = spectrum[4]["persistence"]
    strongest_rejected = spectrum[5]["persistence"]
    assert strongest_rejected < weakest_kept / RCH.PERSISTENCE_GAP_RATIO

    # and the Euclidean rule it replaced would NOT have separated them
    bump_tip = spectrum[5]["v"]
    nearest = min(float(np.linalg.norm(co[bump_tip] - co[t])) for t in tips)
    assert nearest > RCH.TIP_MERGE_M


def test_an_indecisive_spectrum_raises_instead_of_taking_the_top_five():
    """Six genuine lobes: there is no honest five, so nothing may be substituted."""
    co, adj, region, wrist = build_hand(
        digit_x=[0.000, 0.026, 0.052, 0.078, 0.104, 0.130],
        digit_len=[0.040, 0.090, 0.104, 0.092, 0.072, 0.086])
    g = geodesic(co, adj, region, wrist)
    with pytest.raises(RCH.DigitExtractionError) as e:
        RCH.select_digit_tips(g, adj, region, count=5)
    assert "not decisive" in str(e.value)


def test_too_few_digits_raises_rather_than_returning_what_it_found():
    co, adj, region, wrist = build_hand(digit_x=[0.000, 0.026, 0.052],
                                        digit_len=[0.040, 0.090, 0.104])
    g = geodesic(co, adj, region, wrist)
    with pytest.raises(RCH.DigitExtractionError) as e:
        RCH.select_digit_tips(g, adj, region, count=5)
    assert "required" in str(e.value)


# --------------------------------------------------------------------------
# naming
# --------------------------------------------------------------------------
def named_from(co, adj, region, wrist):
    g = geodesic(co, adj, region, wrist)
    tips, _spec = RCH.select_digit_tips(g, adj, region, count=5)
    digits = {}
    for tp in tips:
        digits[tp] = {"tip": int(tp), "g_tip": float(g[tp]),
                      "centreline": [co[tp], co[tp] - np.array([0.0, 0.01, 0.0])],
                      "base": co[tp] - np.array([0.0, 0.03, 0.0])}
    return RCH.name_digits(digits, adj, region)


def test_the_four_fingers_are_named_from_the_thumb_outward():
    co, adj, region, wrist = five_finger_hand()
    named = named_from(co, adj, region, wrist)
    assert set(named) == {"Thumb", "Index", "Middle", "Ring", "Little"}
    order = [named[k]["digit_axis_mm"] for k in ("Thumb", "Index", "Middle", "Ring", "Little")]
    assert order == sorted(order), order
    assert named["Thumb"]["digit_axis_mm"] == 0.0


def test_the_naming_is_unchanged_by_reflecting_the_hand():
    """A mirrored hand is the other side, not a differently-ordered one. The old
    lateral axis reversed here; a tip principal axis oriented by the thumb cannot."""
    co, adj, region, wrist = five_finger_hand()
    left = named_from(co, adj, region, wrist)
    mirrored = co.copy()
    mirrored[:, 0] *= -1.0
    right = named_from(mirrored, adj, region, wrist)
    for k in ("Thumb", "Index", "Middle", "Ring", "Little"):
        assert left[k]["tip"] == right[k]["tip"], k
        assert left[k]["digit_axis_mm"] == pytest.approx(right[k]["digit_axis_mm"], abs=1e-6)


def test_naming_does_not_depend_on_an_svd_sign():
    """Run it twice on inputs differing only by vertex order, which is what flips
    an SVD axis in practice. The answer must not move."""
    co, adj, region, wrist = five_finger_hand()
    a = named_from(co, adj, region, wrist)
    b = named_from(co, adj, list(reversed(region)), wrist)
    for k in ("Thumb", "Index", "Middle", "Ring", "Little"):
        assert a[k]["tip"] == b[k]["tip"], k


def test_a_thumb_that_is_not_at_an_extreme_raises():
    """Five tips that do not lie along one hand carry no finger order at all."""
    co, adj, region, wrist = five_finger_hand()
    g = geodesic(co, adj, region, wrist)
    tips, _spec = RCH.select_digit_tips(g, adj, region, count=5)
    digits = {}
    for tp in tips:
        digits[tp] = {"tip": int(tp), "g_tip": float(g[tp]),
                      "centreline": [co[tp]], "base": co[tp]}
    # make the SHORTEST digit -- the one picked as the thumb -- sit in the middle
    thumb = min(digits.values(), key=lambda d: d["g_tip"])
    xs = sorted(float(co[d["tip"]][0]) for d in digits.values())
    middle_x = xs[len(xs) // 2]
    moved = np.array([middle_x, co[thumb["tip"]][1], co[thumb["tip"]][2]])
    thumb["centreline"] = [moved]
    with pytest.raises(RCH.DigitExtractionError) as e:
        RCH.name_digits(digits, adj, region)
    assert "extreme" in str(e.value)


def test_two_fingers_at_the_same_place_raise_rather_than_pick_an_order():
    co, adj, region, wrist = five_finger_hand()
    g = geodesic(co, adj, region, wrist)
    tips, _spec = RCH.select_digit_tips(g, adj, region, count=5)
    digits = {}
    for tp in tips:
        digits[tp] = {"tip": int(tp), "g_tip": float(g[tp]),
                      "centreline": [co[tp].copy()], "base": co[tp]}
    ordered = sorted(digits.values(), key=lambda d: float(d["centreline"][0][0]))
    ordered[2]["centreline"] = [ordered[3]["centreline"][0].copy()]
    with pytest.raises(RCH.DigitExtractionError) as e:
        RCH.name_digits(digits, adj, region)
    assert "not decisive" in str(e.value)


def test_fewer_than_five_digits_names_nothing():
    co, adj, region, wrist = five_finger_hand()
    g = geodesic(co, adj, region, wrist)
    tips, _spec = RCH.select_digit_tips(g, adj, region, count=5)
    digits = {tp: {"tip": int(tp), "g_tip": float(g[tp]), "centreline": [co[tp]],
                   "base": co[tp]} for tp in tips}
    digits[tips[0]] = None
    assert RCH.name_digits(digits, adj, region) is None
