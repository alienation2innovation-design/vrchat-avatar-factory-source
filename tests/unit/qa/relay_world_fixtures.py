"""SYNTHETIC head / neck / shoulder world with eye-aperture openings for the transition-mask, camera and capture-driver tests.
Nothing here is Relay geometry or Relay appearance evidence.

Source space: glTF Y-up metres, the avatar looks toward +Z, the avatar's LEFT is +X (as in the real source).  The 'interface' is the same head expressed in a
scaled/shifted 'interface space' (REG maps interface -> source), carrying the opening polylines the way eye-topology.json does."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF
from tests.unit.qa import fidelity_fixtures as X

R = 0.13
HEAD_C = np.array([0.0, 0.8, 0.0])
REG_SCALE = 0.95
REG_T = np.array([0.001, -0.002, 0.0015])
REG = np.eye(4)
REG[:3, :3] *= REG_SCALE
REG[:3, 3] = REG_T


def _cylinder(radius, y0, y1, n_seg=48, n_h=160):
    ys = np.linspace(y0, y1, n_h + 1)
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    P = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in ang])
    F = []
    for i in range(n_h):
        for j in range(n_seg):
            a, b = i * n_seg + j, i * n_seg + (j + 1) % n_seg
            c, d = (i + 1) * n_seg + j, (i + 1) * n_seg + (j + 1) % n_seg
            F += [(a, c, b), (b, c, d)]
    return P, np.array(F, np.int64)


def _merge(parts):
    P, F, base = [], [], 0
    for p, f in parts:
        P.append(p)
        F.append(f + base)
        base += len(p)
    return np.concatenate(P), np.concatenate(F)


def source_mesh(n_lat=72, n_lon=144):
    hp, hf, _ = X.uv_sphere(n_lat, n_lon, R, HEAD_C)
    np_, nf = _cylinder(0.03, 0.30, 0.70)
    sp, sf, _ = X.uv_sphere(24, 48, 0.3, (0.0, 0.25, 0.0))
    sp = (sp - np.array([0, 0.25, 0])) * np.array([1.0, 0.25, 1.0]) + np.array([0, 0.25, 0])
    P, F = _merge([(hp, hf), (np_, nf), (sp, sf)])
    return P, F, len(hp), len(hf)


def eye_centre_dir(side):
    sx = 1.0 if side == "left" else -1.0
    z = np.sqrt(R * R - 0.04 ** 2 - 0.02 ** 2)
    c0 = np.array([sx * 0.04, 0.82, z])
    n0 = (c0 - HEAD_C) / R
    return c0, n0


def opening_loop(side, n=32, half_w=0.016, half_h=0.007):
    c0, n0 = eye_centre_dir(side)
    up = np.array([0.0, 1.0, 0.0])
    ut = up - n0 * (up @ n0)
    ut /= np.linalg.norm(ut)
    at = np.cross(ut, n0)
    pts = []
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        q = c0 + at * (half_w * np.cos(t)) + ut * (half_h * np.sin(t))
        d = (q - HEAD_C)
        pts.append(HEAD_C + R * d / np.linalg.norm(d))
    return np.array(pts), n0, ut, at


def write_world(root, *, interface_in_source_space=False):
    """Writes source.glb, interface.glb, eye-topology.json, opening-{left,right}.json under root.  Returns a dict of paths + the source mesh."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    P, F, nh, nhf = source_mesh()
    N = FF.smooth_normals(P, F)
    src_sha = X.write_glb(root / "source.glb", [{"name": "Meshy_Source", "positions": P, "faces": F, "normals": N, "materials": np.full(len(F), "material_0")}])
    # interface = the HEAD only, with the opening loops appended as unused vertices (indices recorded in the opening files)
    HP, HF = P[:nh], F[:nhf]
    loops, idx = {}, {}
    extra = []
    base = len(HP)
    for side in ("left", "right"):
        pts, n0, ut, at = opening_loop(side)
        loops[side] = (pts, n0, ut, at)
        idx[side] = list(range(base + len(extra), base + len(extra) + len(pts)))
        extra += list(pts)
    allP = np.concatenate([HP, np.array(extra)])
    if not interface_in_source_space:
        allP = (allP - REG_T) / REG_SCALE
    allN = np.concatenate([FF.smooth_normals(HP, HF), np.tile([0.0, 0.0, 1.0], (len(extra), 1))])
    iface_sha = X.write_glb(root / "interface.glb", [{"name": "Interface", "positions": allP, "faces": HF, "normals": allN, "materials": np.full(len(HF), "budget")}])
    topo = {"schema": "af-relay-eye-topology/1", "eyes": {}}
    for side in ("left", "right"):
        pts, n0, ut, at = loops[side]
        (root / f"opening-{side}.json").write_text(json.dumps({"schema": "af-relay-eye-opening/1", "side": side, "mesh_vertex_indices": idx[side]}), encoding="utf-8")
        topo["eyes"][side] = {"opening": {"polyline_file": f"opening-{side}.json"},
                              "views": {"source": {"front": n0.tolist(), "up": [0.0, 1.0, 0.0], "axis": at.tolist()}}}
    (root / "eye-topology.json").write_text(json.dumps(topo), encoding="utf-8")
    return {"root": root, "source": root / "source.glb", "interface": root / "interface.glb", "topology": root / "eye-topology.json", "src_sha": src_sha,
            "iface_sha": iface_sha, "registration": None if interface_in_source_space else REG, "source_positions": P, "loops": loops}


def reg_file(root):
    p = Path(root) / "registration.json"
    p.write_text(json.dumps({"acceptance": {"normal_surface": {"target_to_source_gltf": REG.tolist()}}}), encoding="utf-8")
    return p


def hand_cameras(res=320):
    """Hand-written ortho cameras around the synthetic face (the cameras tool is tested separately)."""
    def cam(name, pos, expects):
        return {"name": name, "projection": "orthographic", "position": list(pos), "target": [0.0, 0.8, 0.0], "up": [0.0, 1.0, 0.0], "resolution": [res, res],
                "ortho_scale": 0.32, "length_scale": 0.26, "expects_eyes": expects}
    az = np.radians(80.0)
    return [cam("front", (0.0, 0.8, 1.0), ["left", "right"]),
            cam("side_left", (float(np.sin(az)), 0.8, float(np.cos(az))), ["left"])]
