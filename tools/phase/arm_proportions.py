"""Z1 arm_proportions instrument: segment lengths and girths of a bare arm, measured identically on any body mesh.

    python -m tools.phase.arm_proportions <mesh.npz|mesh.glb> [--up y|z] [--out table.json]

A mesh is a closed-ish skin (the ship body, or the bound generation's OUTPUT mesh from the vault).  Per side the centreline is marched from the hand tip back toward the shoulder: at every station a plane
perpendicular to the local tangent cuts the mesh, the polygon whose centroid is nearest the predicted centre is kept, its centroid is the next centre and sqrt(area/pi) its equivalent radius.  Landmarks are read from the
equivalent-radius profile r(s) (s = arc length from the tip) so the SAME definition runs on the built arm and on the reference:

  wrist   = the narrowest station between the hand and the forearm belly (global minimum of r over the first 55 % of the arm away from the tip, outside the hand lobe)
  forearm_belly = the widest station proximal to the wrist before the elbow
  elbow   = the narrowest station proximal to the forearm belly (the visible waist of the elbow)
  deltoid = the widest station proximal to the elbow (the shoulder cap)
  tip     = the farthest vertex of the hand from the wrist along the arm

Lengths are arc lengths along the centreline: hand = wrist -> tip, forearm = elbow -> wrist, upper = deltoid -> elbow.  Girths are the equivalent radius at the belly/waist stations.  Nothing here reads a plate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

STEP = 0.004


def load(path, up="z"):
    p = str(path)
    if p.endswith(".npz"):
        d = np.load(p)
        V, F = d["V"].astype(float), d["F"].astype(np.int64)
    else:
        s = trimesh.load(p, force="mesh")
        V, F = np.asarray(s.vertices, float), np.asarray(s.faces, np.int64)
    if up == "y":                                           # (x, y, z) y-up  ->  (x, -z, y) z-up; right-handed, the front stays toward -y
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    return V, F


def _section(mesh, origin, normal):
    """Closed loops of the plane cut: [(centroid, area, perimeter)], numpy only (no shapely)."""
    try:
        sec = mesh.section(plane_origin=origin, plane_normal=normal)
    except Exception:
        return []
    if sec is None:
        return []
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    out = []
    for loop in sec.discrete:
        P = np.asarray(loop, float)
        if len(P) < 4 or np.linalg.norm(P[0] - P[-1]) > 1e-6:
            continue
        x, y = (P - origin) @ u, (P - origin) @ w
        cr = x[:-1] * y[1:] - x[1:] * y[:-1]
        A = 0.5 * cr.sum()
        if abs(A) < 1e-7:
            continue
        cx = ((x[:-1] + x[1:]) * cr).sum() / (6 * A)
        cy = ((y[:-1] + y[1:]) * cr).sum() / (6 * A)
        out.append((origin + cx * u + cy * w, float(abs(A)), float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
    return out


def centreline(V, F, side):
    """Stations from the tip toward the shoulder: list of (centre, tangent_toward_tip, eq_radius, perimeter)."""
    sx = 1.0 if side == "Left" else -1.0
    mesh = trimesh.Trimesh(V, F, process=False)
    arm = V[sx * V[:, 0] > 0.30]
    tip = arm[np.argmax(sx * arm[:, 0])]
    shoulder = np.array([sx * 0.19, 0.0, float(V[:, 2].max()) - 0.30])
    t = tip - shoulder
    t /= np.linalg.norm(t)
    c = tip - t * 0.02
    stations = []
    n = int(0.90 / STEP)
    for _ in range(n):
        cands = _section(mesh, c, t)
        if not cands:
            break
        best = min(cands, key=lambda q: np.linalg.norm(q[0] - c))
        if np.linalg.norm(best[0] - c) > 0.06:
            break
        centre = best[0]
        stations.append([centre, t.copy(), float(np.sqrt(best[1] / np.pi)), best[2]])
        if len(stations) >= 4:                              # smooth the tangent over the last stations
            tt = stations[0][0] - stations[min(len(stations) - 1, 6)][0]
            tt = stations[max(0, len(stations) - 7)][0] - centre
            tt /= np.linalg.norm(tt) + 1e-12
            t = 0.5 * t + 0.5 * tt
            t /= np.linalg.norm(t)
        c = centre - t * STEP
        # stop where the section has merged with the torso (radius jumps) or the arm starts at the shoulder
        if sx * c[0] < 0.10:
            break
    return stations, tip


def landmarks(stations, tip):
    cen = np.array([s[0] for s in stations])
    r = np.array([s[2] for s in stations])
    seg = np.linalg.norm(np.diff(cen, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])           # arc from the first station (just inside the tip)
    k = np.ones(5) / 5.0
    rs = np.convolve(np.pad(r, 2, mode="edge"), k, mode="valid")
    return s, rs, cen


def bend_deg(cen, w=12):
    """Direction change of the centreline across +-w stations, per station (0 where undefined)."""
    out = np.zeros(len(cen))
    for i in range(w, len(cen) - w):
        a, b = cen[i] - cen[i - w], cen[i + w] - cen[i]
        out[i] = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1)))
    return out


def _idx(s, v):
    return int(np.searchsorted(s, v))


def measure_side(V, F, side):
    stations, tip = centreline(V, F, side)
    s, rs, cen = landmarks(stations, tip)
    n = len(s)
    bend = bend_deg(cen)
    # palm = widest station of the hand lobe; wrist = the narrowest station after it; elbow = the sharpest bend of the centreline a forearm-length beyond; deltoid = the widest station above the elbow
    from scipy.signal import find_peaks
    i10 = _idx(s, 0.10)
    pk, _ = find_peaks(rs[i10:], prominence=0.002)
    palm = i10 + int(pk[0])                                   # the first bump of the hand lobe: the knuckle/palm
    tr, _ = find_peaks(-rs[palm:], prominence=0.0015)
    wi = palm + int(tr[0])                                    # the first waist after it: the wrist
    lo, hi = _idx(s, s[wi] + 0.12), min(n - 1, _idx(s, s[wi] + 0.34))
    ei = lo + int(np.argmax(bend[lo:hi + 1]))
    d_hi = min(n, _idx(s, s[ei] + 0.24))
    seg = rs[ei:d_hi]
    near = np.nonzero(seg >= seg.max() - 0.5e-3)[0]
    dpk = ei + int(near[len(near) // 2])                      # centre of the deltoid plateau
    # belly of the forearm: the widest station between wrist and elbow
    fb = wi + int(np.argmax(rs[wi:ei + 1]))
    # biceps girth: the equivalent radius half-way between the elbow and the deltoid
    bi = (ei + dpk) // 2
    out = {"hand_mm": 1000 * float(s[wi] + 0.02), "forearm_mm": 1000 * float(s[ei] - s[wi]), "upper_mm": 1000 * float(s[dpk] - s[ei]),
           "palm_arc_mm": 1000 * float(s[palm] + 0.02),
           "r_palm_mm": 1000 * float(rs[palm]), "r_wrist_mm": 1000 * float(rs[wi]), "r_forearm_belly_mm": 1000 * float(rs[fb]), "r_biceps_mm": 1000 * float(rs[bi]), "r_deltoid_mm": 1000 * float(rs[dpk]),
           "elbow_bend_deg": float(bend[ei]),
           "stations": {"palm": int(palm), "wrist": int(wi), "forearm_belly": int(fb), "elbow": int(ei), "deltoid": int(dpk), "n": int(n)},
           "profile_mm": [[round(1000 * float(a), 1), round(1000 * float(b), 1)] for a, b in zip(s[::5], rs[::5])]}
    W, E = cen[wi], cen[ei]
    u = (W - E) / np.linalg.norm(W - E)
    sx = 1.0 if side == "Left" else -1.0
    dist = V[((V - W) @ u > 0) & (sx * V[:, 0] > 0.30)]
    out["forearm_chord_mm"] = 1000 * float(np.linalg.norm(W - E))
    out["hand_chord_mm"] = 1000 * float(np.linalg.norm(dist - W, axis=1).max())          # wrist -> farthest vertex of the hand: the chord, unaffected by finger wander of the centreline
    out["elbow_xyz"], out["wrist_xyz"] = [float(x) for x in E], [float(x) for x in W]
    out["wrist_to_deltoid_mm"] = out["forearm_mm"] + out["upper_mm"]
    out["hand_to_forearm"] = out["hand_mm"] / out["forearm_mm"]
    out["upper_to_forearm"] = out["upper_mm"] / out["forearm_mm"]
    out["elbow_fraction"] = out["upper_mm"] / out["wrist_to_deltoid_mm"]
    out["palm_girth_to_forearm_belly"] = out["r_palm_mm"] / out["r_forearm_belly_mm"]
    return out


def joint_points(V, F, side):
    """(visible elbow, visible wrist) of one side, metres."""
    m = measure_side(V, F, side)
    return np.array(m["elbow_xyz"]), np.array(m["wrist_xyz"])


def measure(V, F):
    return {side: measure_side(V, F, side) for side in ("Left", "Right")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--up", default="z")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    V, F = load(a.mesh, a.up)
    res = measure(V, F)
    for side, m in res.items():
        print(side, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items() if k not in ("profile_mm",)})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    main()
