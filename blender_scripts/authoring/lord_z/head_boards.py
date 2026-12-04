"""The head review packet: eight cameras in the head's own frame. Pure.

Iteration-zero captures: face front, both profiles, three-quarter, the
mouth, the eyes, the ears, and the assembled silhouette -- each clay
and textured from the same camera. Cameras are placed relative to a
HEAD FRAME (origin at the head centre, up, forward, side, height), so
the same packet renders any candidate and any assembly from the same
viewpoints.
"""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.lord_z import review_packet

PACKET_SCHEMA = "af-lord-z-head-review-packet/1"
REQUIRED_CAMERAS = ("face-front", "profile-left", "profile-right", "three-quarter",
                    "mouth", "eyes", "ears", "silhouette")
TREATMENTS = ("clay", "textured")


class BoardError(ValueError):
    """A frame this module cannot place cameras in."""


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise BoardError("a head frame axis is zero")
    return v / n


def review_cameras(head_frame: dict, landmarks: dict | None = None) -> dict:
    """`head_frame`: origin_m (head centre), up, forward, side (the
    character's left), height_m (neck seam to crown). `landmarks` may
    carry measured `eyes_m` and `mouth_m` points; the close-ups aim at
    them when measured and at head-fraction guesses otherwise (the ears
    lift the centroid, so a guessed eye line sits high on this head)."""
    landmarks = landmarks or {}
    origin = np.asarray(head_frame["origin_m"], dtype=np.float64)
    up = _unit(head_frame["up"])
    forward = _unit(head_frame["forward"])
    side = _unit(head_frame["side"])
    h = float(head_frame["height_m"])
    if h <= 0.0:
        raise BoardError("head height must be positive")
    # an 85 mm lens covers 0.423 x distance; frame the head with margin
    d = h * 3.2
    mouth = (np.asarray(landmarks["mouth_m"], dtype=np.float64)
             if landmarks.get("mouth_m") is not None
             else origin + forward * h * 0.45 - up * h * 0.30)
    eyes = (np.asarray(landmarks["eyes_m"], dtype=np.float64)
            if landmarks.get("eyes_m") is not None
            else origin + forward * h * 0.40 - up * h * 0.15)
    ears = origin + up * h * 0.35

    def cam(position, look_at, focal):
        position = np.asarray(position, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        return {"position_m": [float(v) for v in position],
                "look_at_m": [float(v) for v in look_at],
                "focal_mm": float(focal),
                "distance_m": float(np.linalg.norm(position - look_at))}

    return {
        "face-front": cam(origin + forward * d, origin, 85),
        "profile-left": cam(origin + side * d, origin, 85),
        "profile-right": cam(origin - side * d, origin, 85),
        "three-quarter": cam(origin + (forward + side) / np.sqrt(2) * d, origin, 85),
        "mouth": cam(mouth + forward * d * 0.45, mouth, 100),
        "eyes": cam(eyes + forward * d * 0.5, eyes, 100),
        "ears": cam(ears + forward * d * 0.7 + up * d * 0.25, ears, 85),
        "silhouette": cam(origin + forward * d * 2.2, origin, 50),
    }


def required_boards(prefix: str = "head") -> list[dict]:
    rows = []
    for cam_id in REQUIRED_CAMERAS:
        for treatment in TREATMENTS:
            rows.append({"camera_id": cam_id, "treatment": treatment,
                         "path": f"review/{prefix}-{cam_id}-{treatment}.png"})
    return rows


def packet_spec(*, candidate_id: str, defect_id, changed, remains, boards,
                **extra) -> dict:
    return review_packet.packet_spec(
        schema=PACKET_SCHEMA, cameras=REQUIRED_CAMERAS, treatments=TREATMENTS,
        candidate_id=candidate_id, defect_id=defect_id, changed=changed,
        remains=remains, boards=boards, **extra)
