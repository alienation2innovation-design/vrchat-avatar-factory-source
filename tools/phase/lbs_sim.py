"""Host-side linear-blend-skinning simulator in Unity space, validated against Unity's own solved geometry (PoseDump).

The weight-design loop needs seconds, not a four-minute Unity round trip.  `simulate` poses the body from the Unity bone transforms recorded in a PoseDump (`meta.json`: `bind` / per-pose `bones` + `rot` for
the shoulder, upper arm, lower arm and hand), skinning the Blender-dumped vertices with weights W.  Fingers ride the Hand transform; every bone the arm poses do not move is identity.
`validate` compares the simulation of a candidate that WAS evaluated in Unity with Unity's baked vertices, vertex by vertex (nearest rest vertex), and reports the worst and p99 error in mm.

Blender -> Unity: (x, y, z) -> (-x, z, -y) (the FBX import frame, verified against the joint positions).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MOVING = ("Shoulder", "UpperArm", "LowerArm", "Hand")


def to_unity(V):
    V = np.asarray(V, float)
    return np.stack([-V[:, 0], V[:, 2], -V[:, 1]], axis=1)


def quat_mat(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    x, y, z, w = (c / np.sqrt(n) for c in (x, y, z, w))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def bone_world(pos, rot):
    M = np.eye(4)
    M[:3, :3] = quat_mat(rot)
    M[:3, 3] = pos
    return M


def load_meta(dump):
    return json.loads((Path(dump) / "meta.json").read_text(encoding="utf-8"))


def pose_bones(meta, name):
    p = next(p for p in meta["poses"] if p["name"] == name)
    return {k: bone_world(p["bones"][k], p["rot"][k]) for k in p["rot"]}


def bind_bones(meta):
    return {k: bone_world(v["pos"], v["rot"]) for k, v in meta["bind"].items()}


def host_key(name, available):
    """The recorded humanoid bone whose transform a weight-group bone follows: itself, or (ears -> Head, tail -> Hips) its humanoid parent."""
    if name in available:
        return name
    if "Ear" in name or name in ("Jaw",):
        return "Head" if "Head" in available else None
    if name.startswith("Tail"):
        return "Hips" if "Hips" in available else None
    return None


def skin_matrices(names, rest, pose):
    """4x4 per weight bone (names = vertex-group names) in Unity space."""
    out = []
    eye = np.eye(4)
    for n in names:
        key = host_key(n, set(rest) & set(pose))
        out.append(pose[key] @ np.linalg.inv(rest[key]) if key else eye)
    return np.array(out)


def simulate(U_rest, W, names, meta, pose_name):
    rest, pose = bind_bones(meta), pose_bones(meta, pose_name)
    M = skin_matrices(names, rest, pose)                         # (nb,4,4)
    Uh = np.concatenate([U_rest, np.ones((len(U_rest), 1))], axis=1)
    Wn = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    out = np.zeros_like(U_rest)
    for b in range(len(names)):
        wb = Wn[:, b]
        nz = np.flatnonzero(wb > 1e-6)
        if len(nz):
            out[nz] += wb[nz, None] * (Uh[nz] @ M[b].T)[:, :3]
    return out


def validate(V_blender, W, names, dump, poses=("overhead", "forward", "elbow90", "overhead_clav")):
    from scipy.spatial import cKDTree
    meta = load_meta(dump)
    nb = meta["renderers"][0]["vertices"]
    rest_u = np.fromfile(Path(dump) / "pose_rest.bin", dtype=np.float32).reshape(-1, 3)[:nb].astype(float)
    U = to_unity(V_blender)
    _, nn = cKDTree(rest_u).query(U)
    res = {"rest_match_mm_p99": round(float(np.percentile(np.linalg.norm(rest_u[nn] - U, axis=1), 99)) * 1000, 2)}
    for p in poses:
        if not any(x["name"] == p for x in meta["poses"]):
            continue
        sim = simulate(U, W, names, meta, p)
        uni = np.fromfile(Path(dump) / ("pose_%s.bin" % p), dtype=np.float32).reshape(-1, 3)[:nb].astype(float)[nn]
        err = np.linalg.norm(sim - uni, axis=1) * 1000
        res[p] = {"p50_mm": round(float(np.median(err)), 2), "p99_mm": round(float(np.percentile(err, 99)), 2), "max_mm": round(float(err.max()), 2)}
    return res
