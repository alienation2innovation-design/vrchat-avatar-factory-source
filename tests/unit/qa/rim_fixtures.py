"""SYNTHETIC open-aperture worlds for the rim-gate tests (factory.qa.face_rim_gates).  Nothing here is Relay geometry.

A shallow spherical skin patch (R = 100 mm, +z outward) carrying two elliptical apertures (the 'eyes', at x = +-35 mm).  Each aperture is an annulus of 12 concentric vertex rings
(1 mm radial spacing, ring 0 = the rim loop = the topology's opening vertices) with NO faces inside, plus an optional detached interior disc 3 mm behind the rim surface.

The controls and their EXPECTED violations are DECLARED here as data, before any measurement: ``EXPECTED[name]`` is the exact set of gates that must fail (empty for the positive).  The
tests compare the measured result with this declaration; a fixture is repaired when it fails to realise its declaration, the declaration is never edited to match a measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF
from tests.unit.qa import fidelity_fixtures as X

R = 0.100
N_RIM = 48
RINGS = 12
A_MM, B_MM = 16.0, 7.0
CX = {"left": 0.035, "right": -0.035}

# PRODUCTION-LIKE profile: the SIZE, DENSITY and curvature of the real Relay eye apertures, measured from the reviewed eye-topology interface (13c7ab8d..., topology
# eye-topology-20261007T145716Z): opening extent 33.8 x 13.1 mm (left, 251 rim vertices) and 33.4 x 12.6 mm (right, 256) => semi-axes 16.9 x 6.5 mm at ~0.33 mm rim spacing; a head-scale
# skin radius (85 mm) instead of 100 mm; 0.85 mm radial ring spacing (the interface's MEDIAN edge length within 8 mm of the opening is 0.86 mm; p10 0.55, p90 1.65) out to a ~10 mm band.  Still SYNTHETIC skin: no
# Relay geometry, and a pass here is not a pass on any Relay candidate.  The same declared EXPECTED matrix must hold under both profiles.
PROFILES = {
    "baseline": {"R": 0.100, "N_RIM": 48, "RINGS": 12, "A_MM": 16.0, "B_MM": 7.0, "STEP_MM": 1.0, "CX": 0.035},
    "production_like": {"R": 0.085, "N_RIM": 252, "RINGS": 12, "A_MM": 16.9, "B_MM": 6.5, "STEP_MM": 0.85, "CX": 0.035},
}
_P = dict(PROFILES["baseline"])


def use_profile(name: str) -> None:
    """Select the geometry profile for subsequent build()/write_world() calls (module-level, tests restore 'baseline')."""
    global R, N_RIM, RINGS, A_MM, B_MM, CX
    _P.update(PROFILES[name])
    R, N_RIM, RINGS, A_MM, B_MM = _P["R"], _P["N_RIM"], _P["RINGS"], _P["A_MM"], _P["B_MM"]
    CX = {"left": _P["CX"], "right": -_P["CX"]}
GATES = ("closed_manifold_loop", "depth_profile", "outward_orientation", "reversed_triangles", "exposed_cap", "rim_to_skin_transition")

# DECLARED BEFORE MEASURING: control -> the set of gates that must FAIL
EXPECTED = {
    "P1_clean_rim_loop_with_interior_3mm_behind": set(),
    "N1_open_rim_loop": {"closed_manifold_loop"},
    "N2_nonmanifold_rim_edge": {"closed_manifold_loop"},
    "N3_zigzag_depth_profile": {"depth_profile"},
    "N4_inward_oriented_rim_faces": {"outward_orientation", "reversed_triangles"},
    "N5_reversed_triangles_beside_the_rim": {"reversed_triangles"},
    "N6_exposed_cap_flush_with_the_rim": {"exposed_cap"},
    "N7_rim_stepped_off_the_skin": {"rim_to_skin_transition"},
    "N8_crack_in_the_skin_band": {"rim_to_skin_transition"},
}


def _sag(x, y):
    return np.sqrt(R * R - x * x - y * y) - R


class Aperture:
    def __init__(self, cx, base):
        self.cx, self.base = cx, base
        self.verts, self.faces = [], []
        t = np.linspace(0, 2 * np.pi, N_RIM, endpoint=False)
        self.ring = []
        for k in range(RINGS):
            a, b = (A_MM + k * _P["STEP_MM"]) / 1000.0, (B_MM + k * _P["STEP_MM"]) / 1000.0
            idx = []
            for ti in t:
                x, y = cx + a * np.cos(ti), b * np.sin(ti)
                idx.append(base + len(self.verts))
                self.verts.append([x, y, _sag(x, y)])
            self.ring.append(idx)
        for k in range(RINGS - 1):
            for i in range(N_RIM):
                j = (i + 1) % N_RIM
                a0, a1, b0, b1 = self.ring[k][i], self.ring[k][j], self.ring[k + 1][i], self.ring[k + 1][j]
                self.faces += [(a0, b0, a1), (a1, b0, b1)]                      # counter-clockwise seen from +z for this ring orientation (checked in the tests)
        self.strip_faces = {k: list(range(k * N_RIM * 2, (k + 1) * N_RIM * 2)) for k in range(RINGS - 1)}


def build(name="P1_clean_rim_loop_with_interior_3mm_behind", *, interior=True):
    """-> dict(positions, faces, normals, opening_indices{side}, ...) for the named control."""
    P, F, ap = [], [], {}
    for side in ("left", "right"):
        a = Aperture(CX[side], len(P))
        ap[side] = a
        P += a.verts
        F += [(f[0], f[1], f[2]) for f in a.faces]
    P = np.array(P, float)
    F = np.array(F, np.int64)
    # a face's winding is fixed by construction; make sure strips face +z (flip the whole list once if not)
    g = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if (g[:, 2] < 0).mean() > 0.5:
        F = F[:, [0, 2, 1]]
    ring0 = {s: ap[s].ring[0] for s in ap}
    nfaces_per_aperture = len(ap["left"].faces)
    ex_faces, ex_pos = [], []

    def strip(side, k):
        off = 0 if side == "left" else nfaces_per_aperture
        return [off + i for i in ap[side].strip_faces[k]]

    def flip(idx):
        F[idx] = F[idx][:, [0, 2, 1]]

    N = _normals(P, F)                                                           # vertex normals of the CLEAN surface; later defects keep these (a defect must not repair its own evidence)
    if name.startswith("N1"):
        if N_RIM > 100:                                                            # production-like density: one missing triangle notches the loop by < the 1 mm bound, which the gates rightly
            F = np.delete(F, [strip("left", 0)[2 * i] for i in range(5, 9)], axis=0)   # tolerate - so the open loop is a GAP of four consecutive rim edges (1.3 mm) with no face on them
        else:
            F = np.delete(F, [strip("left", 0)[10]], axis=0)                       # the one face that carries rim edge 5-6 is missing: the rim loop is open there, every rim vertex is still used
    elif name.startswith("N2"):
        e0, e1 = ring0["left"][5], ring0["left"][6]
        ex_faces += [(e0, e1, ap["left"].ring[1][5]), (e0, e1, ap["left"].ring[1][6])]    # two more faces on the rim edge (e0, e1) that the strip already uses: three faces on one edge
    elif name.startswith("N3"):
        for s in ap:
            for i, v in enumerate(ring0[s]):
                if N_RIM > 100:                                                    # production-like density: a +-1.1 mm vertex-to-vertex zigzag over 0.33 mm folds triangles (a different gate), so
                    P[v, 2] += 0.0013 * np.sin(2 * np.pi * i / 24.0)               # the depth-profile defect is a 1.3 mm ripple of ~8 mm period
                else:
                    P[v, 2] += 0.0011 * (1 if i % 2 == 0 else -1)
    elif name.startswith("N4"):
        for s in ap:
            flip(strip(s, 0))
    elif name.startswith("N5"):
        for s in ap:
            flip(strip(s, 3))
    elif name.startswith("N6"):
        for s in ap:
            interior_depth = -0.0003                                              # 0.3 mm behind the rim surface: closer than the declared 1 mm minimum
            ex_pos.append((s, interior_depth))
    elif name.startswith("N7"):
        for s in ap:
            for v in ring0[s]:
                P[v, 2] += 0.0018
    elif name.startswith("N8"):
        F = np.delete(F, strip("left", 3)[20:24], axis=0)
    if interior and not name.startswith("N6"):
        ex_pos += [(s, -0.003) for s in ap]
    for s, depth in ex_pos:                                                        # a detached, front-facing interior disc (a fan around its own centre vertex)
        c = np.array([CX[s], 0.0, _sag(CX[s], 0.0) + depth])
        base = len(P)
        ring = []
        for ti in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            ring.append(base + 1 + len(ring))
        P = np.vstack([P, c[None], np.array([[CX[s] + 0.012 * np.cos(ti), 0.005 * np.sin(ti), _sag(CX[s] + 0.012 * np.cos(ti), 0.005 * np.sin(ti)) + depth] for ti in np.linspace(0, 2 * np.pi, 16, endpoint=False)])])
        N = np.vstack([N, np.tile([0.0, 0.0, 1.0], (17, 1))])
        F = np.vstack([F, np.array([(base, ring[i], ring[(i + 1) % 16]) for i in range(16)], np.int64)])
    if ex_faces:
        xf = np.array(ex_faces, np.int64)
        gz = np.cross(P[xf[:, 1]] - P[xf[:, 0]], P[xf[:, 2]] - P[xf[:, 0]])[:, 2]
        xf[gz < 0] = xf[gz < 0][:, [0, 2, 1]]                                      # the extra faces wind outward: only the edge count is the defect
        F = np.vstack([F, xf])
    if len(N) < len(P):
        N = np.vstack([N, np.tile([0.0, 0.0, 1.0], (len(P) - len(N), 1))])
    return {"positions": P, "faces": F, "normals": N, "opening": {s: list(ring0[s]) for s in ring0}}


def _normals(P, F):
    n = FF.smooth_normals(P, F)
    flip = n[:, 2] < 0
    n[flip] = -n[flip]
    return n


def write_world(root, name, *, interior=True):
    """Writes carrier.glb + eye-topology.json + opening-*.json under root for the named control.  Returns paths and the carrier sha256."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    w = build(name, interior=interior)
    sha = X.write_glb(root / "carrier.glb", [{"name": "Carrier", "positions": w["positions"], "faces": w["faces"], "normals": w["normals"],
                                              "materials": np.full(len(w["faces"]), "skin")}])
    topo = {"schema": "af-relay-eye-topology/1", "eyes": {}}
    for s, idx in w["opening"].items():
        (root / f"opening-{s}.json").write_text(json.dumps({"schema": "af-relay-eye-opening/1", "side": s, "mesh_vertex_indices": idx}), encoding="utf-8")
        topo["eyes"][s] = {"opening": {"polyline_file": f"opening-{s}.json"}, "views": {"source": {"front": [0.0, 0.0, 1.0], "up": [0.0, 1.0, 0.0], "axis": [1.0, 0.0, 0.0]}}}
    (root / "eye-topology.json").write_text(json.dumps(topo), encoding="utf-8")
    return {"root": root, "carrier": root / "carrier.glb", "topology": root / "eye-topology.json", "sha256": sha}
