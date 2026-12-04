"""Hand edge stretch in finger gestures, measured on the IMPORTED renderer (a Unity PoseDump with AF_POSE_WEIGHTS=1).  numpy only.

    python -m tools.phase.gesture_stretch <dump dir> <out.json> [<body renderer>]

WHY (lord-z dr-0450/0451): a vertex carried by the wrong finger's bone flies with that finger when the two part; in a peace sign a 4 mm edge became 127 mm.  The criterion of lz-finger-webs is the metric this
tool emits: `hand_edges_over_3x_max` = the largest count, over each hand's peace / point / rock gesture, of hand edges longer than three times their rest length (0 on a clean hand).

What it reads: the dump's rest pose and gesture poses (named <gesture>_<L|R>), the body's triangles, and the weights Unity imported -- used ONLY to say which vertices are a hand's (dominant bone is that side's
Hand or a digit).  Whether a vertex is on the RIGHT finger is not judged here; that is tools/phase/finger_ownership.py on the blend, from geometry.  `pose_spec()` is the gesture set the dump must hold."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCHEMA = "af-gesture-stretch/1"
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
GESTURES = {"peace": ("Index", "Middle"), "point": ("Index",), "rock": ("Index", "Little"), "open": DIGITS, "fist": ()}
CRITERION_GESTURES = ("peace", "point", "rock")                 # the gestures in which neighbouring fingers part: what the criterion is about
STRETCH_LIMIT = 3.0


def pose_spec():
    """[{name, muscles}] : rest plus every gesture on each hand (Humanoid finger muscles: extended 0.4, curled -1.0)."""
    poses = [{"name": "rest", "muscles": {}}]
    for side in ("Left", "Right"):
        for name, extended in GESTURES.items():
            m = {"%s %s %d Stretched" % (side, f, j): (0.4 if f in extended else -1.0) for f in DIGITS for j in (1, 2, 3)}
            poses.append({"name": "%s_%s" % (name, side[0]), "muscles": m})
    return poses


def _bone_name(b):
    return b if isinstance(b, str) else b.get("name")


def hand_sides(bones, dominant):
    """Per vertex '' or 'Left' / 'Right': the side whose Hand or digit bone carries it most."""
    out = np.array([""] * len(dominant), dtype=object)
    side_of = {}
    for k, b in enumerate(bones):
        s = _bone_name(b)
        side = "Left" if s.startswith("Left") else ("Right" if s.startswith("Right") else None)
        if side and (s.endswith("Hand") or any(d in s for d in DIGITS)):
            side_of[k] = side
    for k, side in side_of.items():
        out[dominant == k] = side
    return out


def measure_arrays(rest, poses, tris, sides, limit=STRETCH_LIMIT):
    """rest (n,3); poses {name: (n,3)}; tris (m,3); sides per vertex.  Returns the af-gesture-stretch/1 body (without file identity)."""
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    out = {"schema": SCHEMA, "stretch_limit": limit, "hands": {}, "poses": {}, "missing_poses": []}
    worst = 0
    for side in ("Left", "Right"):
        hv = sides == side
        Eh = E[hv[E].all(axis=1)]
        out["hands"][side] = {"hand_vertices": int(hv.sum()), "hand_edges": int(len(Eh))}
        if not len(Eh):
            out["missing_poses"].append("%s hand: no hand edges in the dump" % side)
            continue
        l0 = np.linalg.norm(rest[Eh[:, 0]] - rest[Eh[:, 1]], axis=1)
        for g in GESTURES:
            nm = "%s_%s" % (g, side[0])
            if nm not in poses:
                out["missing_poses"].append(nm)
                continue
            P = poses[nm]
            ln = np.linalg.norm(P[Eh[:, 0]] - P[Eh[:, 1]], axis=1)
            r = ln / np.maximum(l0, 1e-9)
            k = int(r.argmax())
            row = {"hand_edges_over_3x": int((r > limit).sum()), "hand_edge_stretch_max": round(float(r.max()), 2), "hand_longest_edge_mm": round(float(ln.max() * 1000), 1),
                   "worst_edge": {"vertices": [int(Eh[k, 0]), int(Eh[k, 1])], "rest_mm": round(float(l0[k] * 1000), 1), "posed_mm": round(float(ln[k] * 1000), 1)}}
            out["poses"][nm] = row
            if g in CRITERION_GESTURES:
                worst = max(worst, row["hand_edges_over_3x"])
    need = ["%s_%s" % (g, s) for s in ("L", "R") for g in CRITERION_GESTURES]
    complete = all(n in out["poses"] for n in need)
    out["metrics"] = {"hand_edges_over_3x_max": worst} if complete else {}       # an incomplete gesture set measures nothing: no figure is emitted for the criterion
    out["complete"] = complete
    return out


def measure(dump, body="Lord_Z_Base_Body"):
    D = Path(dump)
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    R = meta["renderers"]
    names = [r["name"] for r in R]
    bi = names.index(body)
    offs = np.cumsum([0] + [r["vertices"] for r in R])
    n = R[bi]["vertices"]
    T = np.concatenate([np.fromfile(D / ("tris_%d_%d.bin" % (bi, sm)), dtype=np.int32).reshape(-1, 3) for sm in range(len(R[bi]["submeshes"]))])

    def load(nm):
        return np.fromfile(D / ("pose_%s.bin" % nm), dtype=np.float32).reshape(-1, 3).astype(np.float64)[offs[bi]:offs[bi + 1]]
    bones = json.loads((D / ("bones_%d.json" % bi)).read_text(encoding="utf-8"))
    bones = bones["bones"] if isinstance(bones, dict) else bones
    rec = np.frombuffer((D / ("weights_%d.bin" % bi)).read_bytes(), dtype=np.dtype([("i", "<i4", 4), ("w", "<f4", 4)]))
    if len(rec) != n:
        raise ValueError("the weight dump has %d rows for %d vertices" % (len(rec), n))
    dom = rec["i"][np.arange(n), rec["w"].argmax(axis=1)]
    have = {p["name"] for p in meta["poses"]}
    poses = {nm: load(nm) for nm in have if nm != "rest"}
    out = measure_arrays(load("rest"), poses, T, hand_sides(bones, dom))
    out.update({"renderer": body, "prefab": meta.get("prefab"), "dump": str(D).replace("\\", "/")})
    return out


if __name__ == "__main__":
    res = measure(sys.argv[1], *(sys.argv[3:4]))
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"metrics": res["metrics"], "complete": res["complete"], "poses": {k: v["hand_edges_over_3x"] for k, v in res["poses"].items()}}))
