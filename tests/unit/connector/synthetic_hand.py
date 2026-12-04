"""A welded, closed synthetic hand for the palm-normal instrument.

Limb axis +x; the palm is a thin elliptical tube (wide in y, thin in z);
a thumb tube leaves the palm toward +y from station 0.07 m; four finger
tubes start at 0.165 m; their tips curl toward `claw_dir` (palmar). The
palm-down convention of the tests: palmar = -z. Every tube is a closed,
welded triangle surface, so a cutting plane yields one closed contour per
tube it crosses and the lobe test finds one component per finger.
"""
from __future__ import annotations

import numpy as np

AXIS = np.array([1.0, 0.0, 0.0])
U = np.array([0.0, 0.0, 1.0])      # like the extractor: world +Z
V = np.cross(AXIS, U)              # (0, -1, 0): right-handed (u, v, axis)


def tube(x0, x1, centre_yz, radii_yz, rings=24, around=24, curl=None):
    """Closed tube along +x; `curl(t)` returns an (dy, dz) offset at t."""
    verts, faces = [], []
    xs = np.linspace(x0, x1, rings)
    for k, x in enumerate(xs):
        t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
        off = curl(t) if curl else (0.0, 0.0)
        for j in range(around):
            a = 2.0 * np.pi * j / around
            verts.append((x, centre_yz[0] + off[0] + radii_yz[0] * np.cos(a),
                          centre_yz[1] + off[1] + radii_yz[1] * np.sin(a)))
    for k in range(rings - 1):
        for j in range(around):
            a, b = k * around + j, k * around + (j + 1) % around
            c, d = (k + 1) * around + j, (k + 1) * around + (j + 1) % around
            faces.append((a, b, d))
            faces.append((a, d, c))
    # caps: a centre vertex fanned to the end ring
    for k, x in ((0, xs[0]), (rings - 1, xs[-1])):
        t = 0.0 if k == 0 else 1.0
        off = curl(t) if curl else (0.0, 0.0)
        c = len(verts)
        verts.append((x, centre_yz[0] + off[0], centre_yz[1] + off[1]))
        for j in range(around):
            a, b = k * around + j, k * around + (j + 1) % around
            faces.append((c, a, b) if k == 0 else (c, b, a))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def build(claw_curl_m=0.02, thumb_y=0.06, thumb_z=-0.004, mirror=False,
          finger_lengths=(0.065, 0.085, 0.075, 0.055)):
    parts = []
    parts.append(tube(0.03, 0.163, (0.0, 0.0), (0.040, 0.012)))
    parts.append(tube(0.07, 0.14, (thumb_y, thumb_z), (0.010, 0.008)))
    for y, L in zip((-0.030, -0.010, 0.010, 0.030), finger_lengths):
        parts.append(tube(0.165, 0.165 + L, (y, 0.0), (0.0075, 0.006),
                          curl=lambda t, L=L: (0.0, -claw_curl_m * t * t)))
    pts, tris = [], []
    base = 0
    for v, f in parts:
        pts.append(v)
        tris.append(f + base)
        base += len(v)
    pts = np.vstack(pts)
    tris = np.vstack(tris)
    if mirror:
        pts = pts * np.array([1.0, -1.0, 1.0])
        tris = tris[:, ::-1]
    edges = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]],
                                         tris[:, [2, 0]]]), axis=1), axis=0)
    # crude vertex normals: outward from each tube's local axis line is
    # not needed by the primary; None is accepted by the instrument.
    return pts, tris, edges


def rotate(points, rot):
    return points @ np.asarray(rot).T


def rodrigues(axis, deg):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    phi = np.radians(deg)
    return np.eye(3) + np.sin(phi) * K + (1.0 - np.cos(phi)) * (K @ K)
