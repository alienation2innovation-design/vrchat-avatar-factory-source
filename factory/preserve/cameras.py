# factory/preserve/cameras.py
"""Declared orthographic camera sets, digested once, used by the host
silhouette measure and by the Blender buffers stage alike."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed

CAMERA_SET_SCHEMA = "af-preserve-camera-set/1"


@dataclass(frozen=True, slots=True)
class Camera:
    name: str
    right: tuple
    up: tuple
    size_px: int


def camera_set(cameras: list[dict]) -> tuple:
    out = []
    for c in cameras:
        right = np.asarray(c["right"], dtype=np.float64); up = np.asarray(c["up"], dtype=np.float64)
        right /= np.linalg.norm(right); up /= np.linalg.norm(up)
        if abs(float(right @ up)) > 1e-9:
            raise ValueError(f"camera {c['name']!r}: right and up are not orthogonal")
        out.append(Camera(str(c["name"]), tuple(right.tolist()), tuple(up.tolist()), int(c["size_px"])))
    return tuple(out)


def camera_digest(cameras) -> str:
    return sealed.digest_of({"schema": CAMERA_SET_SCHEMA,
                             "cameras": [{"name": c.name, "right": list(c.right), "up": list(c.up),
                                          "size_px": c.size_px} for c in cameras]})


def view_direction(camera: Camera) -> np.ndarray:
    return -np.cross(np.asarray(camera.right), np.asarray(camera.up))
