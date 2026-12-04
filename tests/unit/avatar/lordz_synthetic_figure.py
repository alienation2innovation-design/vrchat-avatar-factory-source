"""A synthetic full figure for the body component tests.

Capsule-and-tube figure in the master's raw frame (up +Z, forward -Y,
character's left +X, feet near z = -0.95, crown near +0.95): a torso
tube, a neck, a head sphere, two arms hanging outward and down from
the shoulders with a bend at the elbow, two legs fused by a trouser
block above the crotch, and a tail behind the pelvis. Every part is a
ring sweep with edges, and the parts are bridged so mesh connectivity
mirrors the master's: arms separate below the armpit, the tail
separate below its root, the legs separate below the crotch.

The design (stations, sides) is the tests' answer key; the region
rules under test read only points, edges and the foundation document.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SyntheticFigure:
    points: np.ndarray
    edges: np.ndarray
    labels: np.ndarray                # per-vertex design label (answer key)
    stations: dict = field(default_factory=dict)

    def where(self, label: str) -> np.ndarray:
        return np.nonzero(self.labels == label)[0]


def _tube(pts, edges, labels, label, start, end, radius, rings=12, segs=16,
          radius_end=None):
    start, end = np.asarray(start, float), np.asarray(end, float)
    axis = end - start
    length = np.linalg.norm(axis)
    axis = axis / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    first = len(pts)
    prev = None
    for i in range(rings):
        t = i / (rings - 1)
        r = radius if radius_end is None else radius * (1 - t) + radius_end * t
        centre = start + axis * length * t
        ring = []
        for j in range(segs):
            a = 2 * np.pi * j / segs
            ring.append(len(pts))
            pts.append(centre + u * r * np.cos(a) + v * r * np.sin(a))
            labels.append(label)
        for j in range(segs):
            edges.append([ring[j], ring[(j + 1) % segs]])
            if prev is not None:
                edges.append([prev[j], ring[j]])
        prev = ring
    return first, len(pts)


def _bridge(pts, edges, a_range, b_range, count=8):
    """Join two parts by their nearest vertex pairs."""
    a = np.arange(*a_range)
    b = np.arange(*b_range)
    pa, pb = np.asarray(pts)[a], np.asarray(pts)[b]
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    flat = np.argsort(d, axis=None)[:count]
    for k in flat:
        i, j = divmod(int(k), len(b))
        edges.append([int(a[i]), int(b[j])])


def build(neck_top=0.5515, neck_base=0.523, shoulder=0.266, elbow_z=0.0475,
          tail_root=-0.152, crotch=-0.503) -> SyntheticFigure:
    pts, edges, labels = [], [], []
    torso = _tube(pts, edges, labels, "torso", (0, -0.1, crotch + 0.05), (0, -0.1, neck_base), 0.20, rings=20)
    neck = _tube(pts, edges, labels, "neck", (0, -0.1, neck_base + 0.005), (0, -0.1, neck_top), 0.08, rings=4)
    head = _tube(pts, edges, labels, "head", (0, -0.1, neck_top + 0.005), (0, -0.1, 0.95), 0.17, rings=10)
    _bridge(pts, edges, torso, neck)
    _bridge(pts, edges, neck, head)
    sides = {}
    for sx, name in ((1.0, "left"), (-1.0, "right")):
        shoulder_pt = (sx * 0.30, -0.1, shoulder + 0.08)   # the arm joins the trunk ABOVE the armpit station
        elbow_pt = (sx * 0.52, -0.12, elbow_z)
        wrist_pt = (sx * 0.62, -0.13, -0.20)
        tip_pt = (sx * 0.68, -0.135, -0.30)
        upper = _tube(pts, edges, labels, f"upper-arm-{name}", shoulder_pt, elbow_pt, 0.06, rings=10)
        fore = _tube(pts, edges, labels, f"forearm-{name}", elbow_pt, wrist_pt, 0.05, rings=10)
        hand = _tube(pts, edges, labels, f"hand-{name}", wrist_pt, tip_pt, 0.04, rings=5, radius_end=0.01)
        _bridge(pts, edges, torso, upper)
        _bridge(pts, edges, upper, fore)
        _bridge(pts, edges, fore, hand)
        thigh = _tube(pts, edges, labels, f"thigh-{name}", (sx * 0.11, -0.1, crotch), (sx * 0.12, -0.1, -0.68), 0.09, rings=8)
        shin = _tube(pts, edges, labels, f"shin-{name}", (sx * 0.12, -0.1, -0.68), (sx * 0.12, -0.1, -0.95), 0.07, rings=8)
        _bridge(pts, edges, torso, thigh)
        _bridge(pts, edges, thigh, shin)
        sides[name] = (upper, fore, hand, thigh, shin)
    # the trouser block fuses the legs above the crotch: a wide tube
    trousers = _tube(pts, edges, labels, "trousers", (0, -0.1, crotch), (0, -0.1, crotch + 0.30), 0.24, rings=6)
    _bridge(pts, edges, torso, trousers, count=24)
    # the tail joins the pelvis ABOVE its root station; below it the contour is separate
    tail = _tube(pts, edges, labels, "tail", (0, 0.10, tail_root + 0.04), (0, 0.16, -0.80), 0.03, rings=12)
    _bridge(pts, edges, torso, (tail[0], tail[0] + 16))    # by its root ring only
    labels = np.asarray(labels)
    pts_arr = np.asarray(pts)
    # the arm above the armpit station is deltoid: the neck-shoulders
    # component authors the seam above it (foundation, shoulder station)
    for name in ("left", "right"):
        above = (labels == f"upper-arm-{name}") & (pts_arr[:, 2] > shoulder)
        labels[above] = f"deltoid-{name}"
    fig = SyntheticFigure(pts_arr, np.asarray(edges, dtype=np.int64), labels)
    fig.stations = {"neck_top": neck_top, "neck_base": neck_base, "shoulder": shoulder,
                    "elbow_z": elbow_z, "tail_root": tail_root, "crotch": crotch}
    return fig


def foundation_doc(fig: SyntheticFigure) -> dict:
    """A foundation carrying the measured stations of the figure, in the
    shape `body_core` reads (only the fields it reads)."""
    s = fig.stations
    interfaces = {
        "head-neck": {"station": {"z_m": s["neck_top"]}, "protected_band_m": 0.025},
        "neck-torso": {"station": {"z_m": s["neck_base"]}, "protected_band_m": 0.025},
        "tail-root": {"station": {"z_m": s["tail_root"],
                                  "centroid": [0.0, 0.10, s["tail_root"]],
                                  "width_m": 0.06}, "protected_band_m": 0.025},
    }
    for side, sx in (("left", 1.0), ("right", -1.0)):
        interfaces[f"shoulder-{side}"] = {
            "station": {"z_m": s["shoulder"], "centroid": [sx * 0.29, -0.1, s["shoulder"]],
                        "width_m": 0.14}, "protected_band_m": 0.025}
        ex, ez = sx * 0.52, s["elbow_z"]
        n = np.array([sx * -0.68, 0.24, 0.69])
        interfaces[f"elbow-{side}"] = {
            "station": {"z_m": ez, "centroid": [ex, -0.12, ez], "tangent": n.tolist()},
            "plane_normal": n.tolist(), "protected_band_m": 0.025}
        for name in ("wrist", "hip", "knee"):
            interfaces[f"{name}-{side}"] = {"station": {"z_m": "UNMEASURED"},
                                            "protected_band_m": 0.025}
    return {"interfaces": interfaces,
            "landmarks": {"legs": {"separate_from_t": 0.005, "separate_to_t": 0.235},
                          "full_body_extent_m": [1.38, 0.66, 1.9]},
            "scale": {"raw_height_m": 1.9, "scale_factor": 1.104}}
