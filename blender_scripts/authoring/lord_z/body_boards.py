"""The body component review packet: close-ups plus whole-body context.

Five component cameras in the component's own frame (front, back, both
profiles, three-quarter) and four whole-body context cameras, each
clay and textured from the same camera. A global silhouette never
substitutes for a joint close-up, and a close-up never shows how the
part sits on the character; the packet carries both. Pure.
"""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.lord_z import review_packet

PACKET_SCHEMA = "af-lord-z-body-review-packet/1"
REQUIRED_CAMERAS = ("front", "back", "profile-left", "profile-right", "three-quarter",
                    "context-front", "context-profile", "context-three-quarter",
                    "context-back")
TREATMENTS = ("clay", "textured")


class BoardError(ValueError):
    """A frame this module cannot place cameras in."""


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise BoardError("a frame axis is zero")
    return v / n


def review_cameras(component_id: str, frame: dict, *, body_extent_m: float,
                   body_centre_m=None) -> dict:
    """`frame`: origin_m (component centre), up, forward, side, extent_m
    (the component's bounding extent). The context cameras look at the
    whole body (`body_centre_m`, default the frame origin's x/y at mid
    height) from a distance that holds `body_extent_m`."""
    origin = np.asarray(frame["origin_m"], dtype=np.float64)
    up = _unit(frame["up"])
    forward = _unit(frame["forward"])
    side = _unit(frame["side"])
    extent = float(max(frame["extent_m"]))
    if extent <= 0.0:
        raise BoardError("component extent must be positive")
    d = extent * 3.0                        # 85 mm: 0.423 x d of coverage
    body_centre = (np.asarray(body_centre_m, dtype=np.float64)
                   if body_centre_m is not None else np.array([0.0, 0.0, 0.0]))
    bd = float(body_extent_m) * 2.2         # 50 mm: 0.72 x d of coverage

    def cam(position, look_at, focal):
        position = np.asarray(position, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        return {"position_m": [float(v) for v in position],
                "look_at_m": [float(v) for v in look_at],
                "focal_mm": float(focal),
                "distance_m": float(np.linalg.norm(position - look_at)),
                "component_id": component_id}

    diag = _unit(forward + side)
    return {
        "front": cam(origin + forward * d, origin, 85),
        "back": cam(origin - forward * d, origin, 85),
        "profile-left": cam(origin + side * d, origin, 85),
        "profile-right": cam(origin - side * d, origin, 85),
        "three-quarter": cam(origin + diag * d + up * d * 0.15, origin, 85),
        "context-front": cam(body_centre + forward * bd, body_centre, 50),
        "context-profile": cam(body_centre + side * bd, body_centre, 50),
        "context-three-quarter": cam(body_centre + diag * bd, body_centre, 50),
        "context-back": cam(body_centre - forward * bd, body_centre, 50),
    }


def required_boards(component_id: str) -> list[dict]:
    rows = []
    for cam_id in REQUIRED_CAMERAS:
        for treatment in TREATMENTS:
            rows.append({"component_id": component_id, "camera_id": cam_id,
                         "treatment": treatment,
                         "path": f"review/{component_id}-{cam_id}-{treatment}.png"})
    return rows


def packet_spec(*, candidate_id: str, defect_id, changed, remains, boards, **extra) -> dict:
    return review_packet.packet_spec(
        schema=PACKET_SCHEMA, cameras=REQUIRED_CAMERAS, treatments=TREATMENTS,
        candidate_id=candidate_id, defect_id=defect_id, changed=changed,
        remains=remains, boards=boards, **extra)
