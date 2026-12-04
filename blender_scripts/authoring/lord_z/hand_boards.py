"""The matched hand review packet: seven cameras, both sides, clay and
textured from the same camera. Pure; no operator, no bpy.

Every camera is defined RELATIVE TO THE SIDE'S OWN PALM FRAME (origin,
wrist->fingers axis, palmar normal, across), so Left and Right render
from the same camera in their own frames and a comparison between them
compares hands, not viewpoints. The packet names what changed and what
remains; it has no field for a verdict and refuses one, because a
renderer records nobody's decision.
"""
from __future__ import annotations

import numpy as np

PACKET_SCHEMA = "af-lord-z-hand-review-packet/1"
REQUIRED_CAMERAS = ("palm", "dorsal", "radial", "ulnar", "tip-oblique",
                    "wrist-seam", "arm-context")
TREATMENTS = ("clay", "textured")
FORBIDDEN_PACKET_KEYS = ("verdict", "decision", "approved", "approval",
                         "decided_by", "decision_by", "pass", "fail")


class BoardError(ValueError):
    """A packet or camera this module refuses."""


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise BoardError("a palm frame axis is zero")
    return v / n


def review_cameras(palm_frame: dict, side: str) -> dict:
    """The seven cameras for one side, in that side's own palm frame.
    `palm_frame` is the landmark record's block: origin_m, axis (wrist
    -> fingers), normal_palmar, across (Index -> Little)."""
    if side not in ("Left", "Right"):
        raise BoardError(f"side must be Left or Right, not {side!r}")
    origin = np.asarray(palm_frame["origin_m"], dtype=np.float64)
    axis = _unit(palm_frame["axis"])
    normal = _unit(palm_frame["normal_palmar"])
    across = _unit(palm_frame["across"])
    radial = -across                      # the thumb sits at the Index end
    # the Lord Z hand runs ~0.20 m from the Hand head to the claw tips
    # (measured on P-8k); the whole-hand cameras look at its middle from
    # far enough for an 85 mm lens to hold it with a margin (0.70 m ->
    # 0.30 m of coverage). The first cut, 0.45 m at the wrist, clipped
    # the fingers off every board.
    centre = origin + axis * 0.09
    fingers = origin + axis * 0.16
    wrist = origin - axis * 0.02

    def cam(position, look_at, focal):
        position = np.asarray(position, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        return {"position_m": [float(v) for v in position],
                "look_at_m": [float(v) for v in look_at],
                "focal_mm": float(focal),
                "distance_m": float(np.linalg.norm(position - look_at)),
                "side": side}

    return {
        "palm": cam(centre + normal * 0.70, centre, 85),
        "dorsal": cam(centre - normal * 0.70, centre, 85),
        "radial": cam(centre + radial * 0.70, centre, 85),
        "ulnar": cam(centre - radial * 0.70, centre, 85),
        "tip-oblique": cam(fingers + axis * 0.30 + normal * 0.30 + radial * 0.15,
                           fingers, 85),
        "wrist-seam": cam(wrist + normal * 0.22 + radial * 0.16, wrist, 100),
        "arm-context": cam(origin - axis * 0.15 + normal * 1.2, origin - axis * 0.15, 50),
    }


def required_boards(side: str) -> list[dict]:
    if side not in ("Left", "Right"):
        raise BoardError(f"side must be Left or Right, not {side!r}")
    rows = []
    for cam_id in REQUIRED_CAMERAS:
        for treatment in TREATMENTS:
            rows.append({"side": side, "camera_id": cam_id, "treatment": treatment,
                         "path": f"review/{side.lower()}-{cam_id}-{treatment}.png"})
    return rows


def packet_spec(*, candidate_id: str, defect_id, changed, remains, boards,
                **extra) -> dict:
    """What the iteration changed and what still remains, beside the
    boards that show it. A verdict is not a field this packet has."""
    bad = sorted(k for k in extra if k.lower() in FORBIDDEN_PACKET_KEYS)
    if bad:
        raise BoardError(
            f"a review packet carries no decision; refused keys {bad}. Gary's "
            f"decision is recorded only by the local-console ceremony")
    if extra:
        raise BoardError(f"unknown packet fields {sorted(extra)}")
    return {
        "schema": PACKET_SCHEMA,
        "candidate_id": str(candidate_id),
        "defect_id": defect_id,
        "changed": [str(v) for v in changed],
        "remains": [str(v) for v in remains],
        "boards": list(boards),
        "cameras": list(REQUIRED_CAMERAS),
        "treatments": list(TREATMENTS),
        "same_camera_both_treatments": True,
        "same_camera_both_sides": True,
    }
