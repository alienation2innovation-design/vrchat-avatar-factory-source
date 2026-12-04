# factory/preserve/skinning.py
"""Minimal host linear-blend skinning for coverage posing.

`factory/motion/lbs.py` is hand-specific (`frac`, `side`); this skinner is
general and small: bones are `{"head", "axis", "parent"}`, a pose rotates a
bone about its head by an axis-angle composed parent-to-child, and `skin`
blends with convex weights or refuses.
"""
from __future__ import annotations

import numpy as np

from factory.preserve.refusals import refuse


def _axis_angle(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64).copy()
    a /= max(float(np.linalg.norm(a)), 1e-12)
    th = np.radians(degrees)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def pose_matrices(bones: dict, pose: dict) -> dict:
    """`bones[name] = {"head": [x,y,z], "axis": [x,y,z], "parent": name | None}`;
    `pose[name] = [ax, ay, az, degrees]`. Returns a 4x4 world transform per bone."""
    order = []
    remaining = dict(bones)
    while remaining:
        progressed = False
        for name, b in list(remaining.items()):
            if b.get("parent") is None or b["parent"] in order:
                order.append(name)
                del remaining[name]
                progressed = True
        if not progressed:
            raise ValueError("bone parents do not form a tree")
    M = {}
    for name in order:
        b = bones[name]
        head = np.asarray(b["head"], dtype=np.float64)
        parent_M = M[b["parent"]] if b.get("parent") else np.eye(4)
        local = np.eye(4)
        if name in pose:
            ax, ay, az, deg = pose[name]
            R = _axis_angle([ax, ay, az], float(deg))
            local[:3, :3] = R
            local[:3, 3] = head - R @ head
        M[name] = parent_M @ local
    return M


def skin(V_rest, weights, bone_order, matrices) -> np.ndarray:
    V = np.asarray(V_rest, dtype=np.float64)
    W = np.asarray(weights, dtype=np.float64)
    if W.shape != (len(V), len(bone_order)) or not np.allclose(W.sum(axis=1), 1.0, atol=1e-6) or (W < 0).any():
        refuse("CANDIDATE_NOT_FINAL", "weights are not a convex partition over the bones",
               shape=list(W.shape))
    out = np.zeros_like(V)
    Vh = np.hstack([V, np.ones((len(V), 1))])
    for j, name in enumerate(bone_order):
        out += W[:, j:j + 1] * (Vh @ matrices[name].T)[:, :3]
    return out
