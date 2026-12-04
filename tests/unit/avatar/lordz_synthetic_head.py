"""A synthetic head for the Lord Z head pipeline tests.

A UV sphere with a mouth slit (two lip rows a small gap apart), two eye
rims with an eyeball behind each, two ear cones on the crown, upper and
lower teeth blocks, a tongue, a jaw hinge and a chin, a neck seam
below. The design is the tests' answer key; the methods under test read
only points, edges and the named index sets.

Frame: up +Z, forward -Y, side +X (character's left).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SyntheticHead:
    points: np.ndarray
    edges: np.ndarray
    upper_lip: np.ndarray
    lower_lip: np.ndarray
    upper_lid_left: np.ndarray
    lower_lid_left: np.ndarray
    eyeball_left: np.ndarray
    eye_centre_left: np.ndarray
    eye_radius: float
    upper_teeth: np.ndarray
    lower_teeth: np.ndarray
    tongue: np.ndarray
    jaw_hinge: np.ndarray
    chin: np.ndarray
    crown_z: float
    ear_root_z: float
    neck_z: float
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    forward: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))
    side: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))

    @staticmethod
    def build(radius=0.11, ear_height=0.06, rings=40, segments=64):
        centre_z = 0.75
        pts = []
        edges = []
        index = {}
        # --- sphere rings (open at the bottom pole: the neck) ------------------
        for i in range(1, rings):
            phi = np.pi * i / rings
            for j in range(segments):
                theta = 2 * np.pi * j / segments
                index[(i, j)] = len(pts)
                pts.append([radius * np.sin(phi) * np.cos(theta),
                            radius * np.sin(phi) * np.sin(theta),
                            centre_z + radius * np.cos(phi)])
        for i in range(1, rings):
            for j in range(segments):
                a = index[(i, j)]
                edges.append([a, index[(i, (j + 1) % segments)]])
                if i + 1 < rings:
                    edges.append([a, index[(i + 1, j)]])
        pts = np.asarray(pts, dtype=np.float64)
        # --- mouth: two lip rows on the front (y < 0) near z = centre - 0.03 -----
        lip_z = centre_z - 0.03
        gap = 0.002
        xs = np.linspace(-0.02, 0.02, 9)
        upper, lower = [], []
        for x in xs:
            y = -np.sqrt(max(radius ** 2 - x ** 2 - (lip_z - centre_z) ** 2, 1e-6))
            upper.append(len(pts))
            pts = np.vstack([pts, [[x, y, lip_z + gap / 2]]])
            lower.append(len(pts))
            pts = np.vstack([pts, [[x, y, lip_z - gap / 2]]])
        upper, lower = np.asarray(upper), np.asarray(lower)
        for row in (upper, lower):
            for k in range(len(row) - 1):
                edges.append([int(row[k]), int(row[k + 1])])
        # --- left eye: rim rows and an eyeball -----------------------------------
        eye_c = np.array([0.04, -0.09, centre_z + 0.025])
        eye_r = 0.0115
        ulid, llid = [], []
        for x in np.linspace(-0.012, 0.012, 7):
            ulid.append(len(pts))
            pts = np.vstack([pts, [eye_c + [x, -0.003, 0.008]]])
            llid.append(len(pts))
            pts = np.vstack([pts, [eye_c + [x, -0.003, -0.008]]])
        ulid, llid = np.asarray(ulid), np.asarray(llid)
        for row in (ulid, llid):
            for k in range(len(row) - 1):
                edges.append([int(row[k]), int(row[k + 1])])
        ball = []
        for i in range(1, 8):
            phi = np.pi * i / 8
            for j in range(12):
                theta = 2 * np.pi * j / 12
                ball.append(eye_c + eye_r * np.array([np.sin(phi) * np.cos(theta),
                                                      np.sin(phi) * np.sin(theta),
                                                      np.cos(phi)]))
        ball = np.asarray(ball)
        # --- ears: two cones on the crown, meeting the sphere at ear_root_z -----
        root_z = centre_z + radius * 0.6
        ear_pts_start = len(pts)
        for sx in (+1.0, -1.0):
            base_r = 0.025
            cx = sx * radius * 0.6
            base_ring = []
            for j in range(16):
                theta = 2 * np.pi * j / 16
                base_ring.append(len(pts))
                pts = np.vstack([pts, [[cx + base_r * np.cos(theta),
                                        base_r * np.sin(theta), root_z]]])
            for k in range(16):
                edges.append([base_ring[k], base_ring[(k + 1) % 16]])
            prev = base_ring
            for level in range(1, 6):
                t = level / 5
                ring = []
                for j in range(16):
                    theta = 2 * np.pi * j / 16
                    ring.append(len(pts))
                    pts = np.vstack([pts, [[cx + base_r * (1 - t) * np.cos(theta),
                                            base_r * (1 - t) * np.sin(theta),
                                            root_z + ear_height * t]]])
                for k in range(16):
                    edges.append([ring[k], ring[(k + 1) % 16]])
                    edges.append([prev[k], ring[k]])
                prev = ring
            # bridge the base ring to the nearest sphere vertices so the
            # ear is CONNECTED to the head (components must merge below the root)
            for k in base_ring:
                d = np.linalg.norm(pts[:ear_pts_start] - pts[k], axis=1)
                edges.append([k, int(np.argmin(d))])
        # --- teeth and tongue ---------------------------------------------------------
        upper_teeth = np.array([[x, -0.095, lip_z + 0.006] for x in np.linspace(-0.015, 0.015, 5)])
        lower_teeth = np.array([[x, -0.095, lip_z - 0.006] for x in np.linspace(-0.015, 0.015, 5)])
        tongue = np.array([[x, -0.08 + y, lip_z - 0.004] for x in (-0.006, 0.0, 0.006)
                           for y in (0.0, 0.012)])
        hinge = np.array([0.0, -0.02, lip_z - 0.01])
        chin = np.array([0.0, -0.10, lip_z - 0.03])
        return SyntheticHead(
            points=pts, edges=np.asarray(edges, dtype=np.int64),
            upper_lip=upper, lower_lip=lower,
            upper_lid_left=ulid, lower_lid_left=llid,
            eyeball_left=ball, eye_centre_left=eye_c, eye_radius=eye_r,
            upper_teeth=upper_teeth, lower_teeth=lower_teeth, tongue=tongue,
            jaw_hinge=hinge, chin=chin,
            crown_z=centre_z + radius, ear_root_z=root_z,
            neck_z=centre_z - radius * 0.85)
