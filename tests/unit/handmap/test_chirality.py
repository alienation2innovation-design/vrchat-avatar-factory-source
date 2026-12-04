"""Chirality: per-side sign, opposite sides, expected Right (L2 §1.4)."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from factory.handmap import chirality as ch


def test_right_is_negative_and_left_is_positive_with_a_palmar_normal(bilateral_record):
    right = ch.side_sign_from_record(bilateral_record, "Right")
    left = ch.side_sign_from_record(bilateral_record, "Left")
    assert right["sign"] == ch.RIGHT_PALMAR_SIGN == -1.0
    assert left["sign"] == +1.0
    assert abs(right["raw"]) > ch.CHIRALITY_FLOOR and abs(left["raw"]) > ch.CHIRALITY_FLOOR


def test_bilateral_check_passes_and_reports_both(bilateral_record):
    report = ch.require_bilateral_chirality(bilateral_record)
    assert report["Right"]["sign"] == -report["Left"]["sign"]
    assert report["thumb_side"]["Left"]["thumb_offset_across_palm_m"] < 0.0
    assert report["thumb_side"]["Right"]["thumb_offset_across_palm_m"] < 0.0


def test_unmirrored_part_on_the_left_wrist_raises(bilateral_record):
    """H4-CONNECTOR-ASSEMBLY.md:80-81: a RIGHT hand went onto the left
    wrist unmirrored and passed every seam check. Here the Left side is
    the Right's landmarks relabelled -- the same mistake -- and the
    sign test is what catches it."""
    record = deepcopy(bilateral_record)
    right = deepcopy(record["sides"]["Right"])
    for row in right["landmarks"]:
        row["id"] = "Left" + row["id"][len("Right"):]
    record["sides"]["Left"] = right
    with pytest.raises(ch.ChiralityError, match="same sign"):
        ch.require_bilateral_chirality(record)


def test_right_not_matching_expected_raises(bilateral_record):
    with pytest.raises(ch.ChiralityError, match="does not match the expected"):
        ch.require_bilateral_chirality(bilateral_record, expected_right=+1.0)


def test_mirrored_mesh_flips_the_sign_and_a_coplanar_hand_decides_nothing():
    index, little = np.array([-0.03, 0.04, 0.0]), np.array([0.03, 0.04, 0.0])
    axis, palmar = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    sign, _raw = ch.chirality_sign(index, little, axis, palmar)
    assert sign == -1.0
    flip = np.diag([-1.0, 1.0, 1.0])
    sign_m, _raw = ch.chirality_sign(flip @ index, flip @ little, flip @ axis, flip @ palmar)
    assert sign_m == +1.0
    with pytest.raises(ch.ChiralityError, match="undecidable"):
        ch.chirality_sign(index, little, axis, np.array([1.0, 0.0, 0.0]))


def test_record_without_palm_frame_cannot_be_checked(bilateral_record):
    record = deepcopy(bilateral_record)
    del record["sides"]["Left"]["palm_frame"]
    with pytest.raises(ch.ChiralityError, match="palm_frame"):
        ch.side_sign_from_record(record, "Left")


def test_thumb_on_the_wrong_end_raises(bilateral_record):
    record = deepcopy(bilateral_record)
    rows = {r["id"]: r for r in record["sides"]["Right"]["landmarks"]}
    little = np.asarray(rows["Right.digit.Little.MCP"]["position_m"])
    index = np.asarray(rows["Right.digit.Index.MCP"]["position_m"])
    rows["Right.digit.Thumb.CMC"]["position_m"] = (little + (little - index) * 0.3).tolist()
    with pytest.raises(ch.ChiralityError, match="Index end"):
        ch.thumb_side_check(record, "Right")


def test_a_slanted_knuckle_row_does_not_move_a_radial_thumb_to_the_little_side(bilateral_record):
    """Replay R1: the P-8k Little MCP sits ~51 mm further up the limb than its
    Index MCP. Measured along that slanted row, a thumb well up the hand read
    as 'toward Little' (+2.5 mm) although it sits on the Index side across the
    palm. The check is taken across the palm, perpendicular to the fingers."""
    record = deepcopy(bilateral_record)
    rows = {r["id"]: r for r in record["sides"]["Right"]["landmarks"]}
    P = lambda k: np.asarray(rows["Right.digit." + k]["position_m"], dtype=np.float64)
    fingers = np.mean([(P(f + ".PIP") - P(f + ".MCP")) / np.linalg.norm(P(f + ".PIP") - P(f + ".MCP"))
                       for f in ("Index", "Middle", "Ring", "Little")], axis=0)
    fingers /= np.linalg.norm(fingers)
    for j in ("MCP", "PIP", "DIP", "TIP"):
        key = "Right.digit.Little." + j
        if key in rows:
            rows[key]["position_m"] = (P("Little." + j) - 0.051 * fingers).tolist()
    row = P("Little.MCP") - P("Index.MCP")
    across = row - (row @ fingers) * fingers
    across /= np.linalg.norm(across)
    rows["Right.digit.Thumb.CMC"]["position_m"] = (P("Index.MCP") - 0.070 * fingers - 0.004 * across).tolist()
    out = ch.thumb_side_check(record, "Right")
    assert out["thumb_offset_across_palm_m"] < 0.0
    assert out["thumb_offset_along_row_m"] > 0.0      # the old, slanted measure would have refused it
