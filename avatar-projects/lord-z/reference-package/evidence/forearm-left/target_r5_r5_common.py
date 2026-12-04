"""Forearm target R5, shared OFFLINE helpers (numpy only; no Blender; reads the archived z4m arrays; writes nothing outside this folder)."""
import importlib.util
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
AUD = Path("C:/Projects/vrchat-avatar-factory/builds/_audit/2026-11-12-pipeline-c112785d")
spec = importlib.util.spec_from_file_location("prep", AUD / "lead-c2-preparation" / "c2_reference_prep.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
SHOULDER = np.array([0.2555, -0.0031, 1.274])
ELBOW, WRIST = P.ELBOW, P.WRIST
SPAN = float(np.linalg.norm(WRIST - ELBOW))
A = P.unit(WRIST - ELBOW)
_u = P.unit(ELBOW - SHOULDER)
ANT = P.unit(A - _u * (A @ _u))
LAT = np.cross(ANT, A)
LAT = P.unit(LAT - A * (LAT @ A))
E1, E2 = LAT, np.cross(A, LAT)
_fwd = np.array([0.0, -1.0, 0.0])
FRONT = P.unit(-_fwd - ((-_fwd) @ A) * A)
SIDE = np.cross(A, FRONT)
VIEW = {"front": FRONT, "back": -FRONT, "outer": SIDE if SIDE[0] > 0 else -SIDE, "inner": -SIDE if SIDE[0] > 0 else SIDE}


def subdivide(V, T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    ue, inv = np.unique(e, axis=0, return_inverse=True)
    mid = len(V) + inv.reshape(3, -1).T
    V2 = np.concatenate([V, (V[ue[:, 0]] + V[ue[:, 1]]) / 2])
    a_, b_, c_ = T[:, 0], T[:, 1], T[:, 2]
    ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
    return V2, np.concatenate([np.stack([a_, ab, ca], 1), np.stack([ab, b_, bc], 1), np.stack([ca, bc, c_], 1), np.stack([ab, bc, ca], 1)]), ue


def arm_mesh():
    rest, tri, keep, pts = P.load_z4m()
    armtri = tri[keep[tri].all(1)]
    used = np.unique(armtri)
    remap = -np.ones(len(rest), int)
    remap[used] = np.arange(len(used))
    return rest[used], remap[armtri], used, rest, tri


def render_views(V, T, colour=(170, 170, 176), w=190, h=330, centre_s=0.55):
    centre = ELBOW + A * SPAN * centre_s
    out = {}
    for name, toward in VIEW.items():
        right = np.cross(-A, toward)
        out[name] = P.render(V, T, right, -A, toward, centre, w, h, colour=colour)
    return out
