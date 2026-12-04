"""The per-side CHIRALITY sign of a hand landmark record (L2 §1.4).

PROPOSED for factory/handmap/chirality.py (lane L2b; namespace copy
under builds/_lead/p1-ringchain/ until the Lead moves it).

    sign = dot(cross(across(Index -> Little), mean_finger_axis), palm_normal)

with palm_normal PALMAR (palmnormal.py:21-24). Right and Left must be
OPPOSITE and Right must match the expected convention; either failure
RAISES. The check exists because the part-side connector cannot see
handedness: hand4-a is a RIGHT hand and went onto the left wrist
unmirrored, passing every seam check
(docs/r14/H4-CONNECTOR-ASSEMBLY.md:80-81).

WHAT THE EXPECTED RIGHT SIGN IS, AND WHERE IT COMES FROM. Put a right
hand palm-down on a table: the fingers run forward (+F), the thumb
points LEFT, the palmar normal points DOWN. Index -> Little then runs
RIGHT, cross(right, forward) points UP, and its dot with a DOWNWARD
palmar normal is NEGATIVE. So RIGHT_PALMAR_SIGN = -1 and a left hand
gives +1. That is an anatomical derivation, not a measurement of the
existing rig: L2 §1.4 asks that Right match the rig's
`RightHand -> RightThumbProximal` convention, and this module can only
check the part of that convention a record expresses -- that the thumb
sits at the INDEX end of the row (`thumb_side_check`). The Blender
step must measure the shipped rig's own sign once (Index/Little
Proximal heads, Proximal directions, and the palm normal from
palmnormal.py on the body hand) and pass it as `expected_right`; the
default here is the anatomical value, stated so a disagreement with
the rig is a finding and not a silent override.
"""
from __future__ import annotations

import numpy as np

FINGERS = ("Index", "Middle", "Ring", "Little")
RIGHT_PALMAR_SIGN = -1.0
CHIRALITY_FLOOR = 0.05   # |triple product| below this decides nothing


class ChiralityError(ValueError):
    def __init__(self, message, measurement=None):
        super().__init__(message)
        self.measurement = dict(measurement or {})


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ChiralityError("cannot normalise a zero vector")
    return v / n


def chirality_sign(index_base, little_base, finger_axis, palm_normal):
    """The signed triple product and its sign; RAISES below the floor."""
    across = unit(np.asarray(little_base, dtype=np.float64)
                  - np.asarray(index_base, dtype=np.float64))
    raw = float(np.cross(across, unit(finger_axis)) @ unit(palm_normal))
    if abs(raw) < CHIRALITY_FLOOR:
        raise ChiralityError(
            "chirality undecidable: triple product %.4f is below the %.2f "
            "floor (across, finger axis and palm normal are nearly coplanar)"
            % (raw, CHIRALITY_FLOOR), {"raw": raw})
    return (1.0 if raw > 0.0 else -1.0), raw


def _rows(record, side):
    try:
        block = record["sides"][side]
    except (KeyError, TypeError):
        raise ChiralityError("record has no %s side" % side)
    rows = {row["id"]: row for row in block["landmarks"]}
    frame = block.get("palm_frame")
    if not frame or "normal_palmar" not in frame:
        raise ChiralityError(
            "%s carries no palm_frame.normal_palmar: the record must carry the "
            "palm frame it was measured in, or chirality cannot be checked" % side)
    return rows, frame


def side_sign_from_record(record, side):
    """Sign for one side from Index/Little MCP, the four fingers' MCP ->
    PIP directions, and the side's recorded palmar normal."""
    rows, frame = _rows(record, side)

    def pos(digit, joint):
        return np.asarray(rows[f"{side}.digit.{digit}.{joint}"]["position_m"],
                          dtype=np.float64)

    axes = [unit(pos(f, "PIP") - pos(f, "MCP")) for f in FINGERS]
    finger_axis = unit(np.mean(axes, axis=0))
    sign, raw = chirality_sign(pos("Index", "MCP"), pos("Little", "MCP"),
                               finger_axis, frame["normal_palmar"])
    return {"side": side, "sign": sign, "raw": raw,
            "finger_axis": finger_axis.tolist(),
            "palm_normal_palmar": list(frame["normal_palmar"])}


def thumb_side_check(record, side):
    """The thumb must sit at the Index end of the row: the part of the
    rig's Hand -> ThumbProximal convention a record can express."""
    rows, _frame = _rows(record, side)

    def pos(digit, joint):
        return np.asarray(rows[f"{side}.digit.{digit}.{joint}"]["position_m"],
                          dtype=np.float64)

    # ACROSS THE PALM, not along the row. On a hand whose knuckle row is
    # slanted -- the P-8k Little MCP sits ~51 mm further up the limb than its
    # Index MCP -- the raw Index -> Little vector runs mostly DOWN the hand, and
    # a thumb CMC that sits well proximal reads as "along the row" by its
    # along-limb offset alone: Replay R1 attempt 11 passed at -2.4 / -2.9 mm and
    # attempt 13 failed at +2.5 mm with the same hand. The row's direction
    # across the palm is its component perpendicular to the fingers' own
    # MCP -> PIP direction; the raw measure is still reported beside it.
    raw_row = unit(pos("Little", "MCP") - pos("Index", "MCP"))
    fingers = unit(np.mean([unit(pos(f, "PIP") - pos(f, "MCP")) for f in FINGERS], axis=0))
    across = unit(raw_row - (raw_row @ fingers) * fingers)
    delta = pos("Thumb", "CMC") - pos("Index", "MCP")
    offset = float(delta @ across)
    raw = float(delta @ raw_row)
    if offset >= 0.0:
        raise ChiralityError(
            "%s: the thumb CMC lies %.4f m across the palm from the Index MCP "
            "toward the Little side; the thumb belongs at the Index end" % (side, offset),
            {"side": side, "thumb_offset_across_palm_m": offset, "thumb_offset_along_row_m": raw})
    return {"side": side, "thumb_offset_across_palm_m": offset, "thumb_offset_along_row_m": raw}


def require_bilateral_chirality(record, expected_right=RIGHT_PALMAR_SIGN):
    """Both sides' signs; RAISES unless Right == expected and Left == -Right."""
    right = side_sign_from_record(record, "Right")
    left = side_sign_from_record(record, "Left")
    thumbs = {side: thumb_side_check(record, side) for side in ("Left", "Right")}
    report = {"Right": right, "Left": left, "thumb_side": thumbs,
              "expected_right": float(expected_right)}
    if right["sign"] == left["sign"]:
        raise ChiralityError(
            "CHIRALITY: Left and Right carry the same sign %+.0f -- one side "
            "is the other hand unmirrored, or a mirrored mesh was measured "
            "as its own side" % right["sign"], report)
    if right["sign"] != float(expected_right):
        raise ChiralityError(
            "CHIRALITY: Right sign %+.0f does not match the expected %+.0f"
            % (right["sign"], expected_right), report)
    return report
