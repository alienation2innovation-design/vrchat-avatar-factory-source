"""Y1/Y1b detector (Unity space): do the muscle bellies and the deltoid keep their volume through a pose?

Reads a PoseDump directory (tools/phase/PoseDump.cs.txt: `meta.json`, `tris_*.bin`, `pose_<name>.bin`, Unity's solved BakeMesh geometry of the exact candidate).

  belly   mid-bicep (50% of the shoulder->elbow bone) and mid-forearm (50% of elbow->wrist) cross-sections.  The vertices of a +-slab around that station are chosen ONCE in the rest pose
          (arm-surface vertices only: within 1.6 x the section radius of the axis), then followed by id into each pose; the area is the convex hull of the section vertices projected onto the plane
          normal to the POSED bone axis.  ratio = posed / rest.  Limit >= 0.92 (the "spaghetti" number: a belly that deflates reads thin and rubbery).
  deltoid surface-area ratio of the triangles whose three vertices lie within 70 mm of the shoulder joint on the outer half (away from the chest centre line), posed / rest.  Limit >= 0.80.

    python -m tools.phase.belly_area <dump_dir> [--poses a,b,c] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SLAB_M = 0.010
ARM_RADIUS_M = 0.060
BELLY_LIMIT = 0.92
DELTOID_LIMIT = 0.80
DEFAULT_POSES = ["elbow60", "elbow90", "elbow120", "wave", "overhead", "overhead_elbow90", "forward", "cross_body"]


def hull_area(P2):
    pts = sorted(map(tuple, P2))
    if len(pts) < 3:
        return 0.0

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    h = lo[:-1] + up[:-1]
    return 0.5 * abs(sum(h[i][0] * h[(i + 1) % len(h)][1] - h[(i + 1) % len(h)][0] * h[i][1] for i in range(len(h))))


def section_area(P, axis):
    n = axis / np.linalg.norm(axis)
    a = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    c = P.mean(axis=0)
    return hull_area(np.stack([(P - c) @ a, (P - c) @ b], 1))


def load(dump):
    d = Path(dump)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    nbody = meta["renderers"][0]["vertices"]
    tri = np.concatenate([np.fromfile(d / ("tris_0_%d.bin" % s), dtype=np.int32).reshape(-1, 3) for s in range(len(meta["renderers"][0]["submeshes"]))])
    poses = {}
    for p in meta["poses"]:
        flat = np.fromfile(d / ("pose_%s.bin" % p["name"]), dtype=np.float32).reshape(-1, 3)[:nbody].astype(float)
        poses[p["name"]] = (flat, {k: np.array(v, float) for k, v in p["bones"].items()})
    return poses, tri


def stations(Vr, bones, side):
    S, E, W = (bones[side + n] for n in ("UpperArm", "LowerArm", "Hand"))
    out = {}
    for name, a, b in (("bicep", S, E), ("forearm", E, W)):
        axis = (b - a) / np.linalg.norm(b - a)
        c = 0.5 * (a + b)
        t = (Vr - c) @ axis
        rad = np.linalg.norm((Vr - c) - np.outer(t, axis), axis=1)
        slab = np.abs(t) <= SLAB_M
        if slab.sum() < 8:
            out[name] = np.array([], int)
            continue
        ids = np.flatnonzero(slab & (rad <= ARM_RADIUS_M))          # the arm's own surface ring: the slab plane also cuts the torso, thigh and tail, which are all farther from the axis
        out[name] = ids
    return out


def deltoid_tris(Vr, tri, bones, side):
    S = bones[side + "UpperArm"]
    sign = 1.0 if bones[side + "UpperArm"][0] >= 0 else -1.0
    near = np.linalg.norm(Vr - S, axis=1) < 0.07
    outer = (Vr[:, 0] * sign) > (S[0] * sign) - 0.02                # lateral half only
    ok = near & outer
    return tri[ok[tri].all(axis=1)]


def tri_area(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


def measure(dump, poses=None):
    P, tri = load(dump)
    Vr, br = P["rest"]
    rows = []
    for side in ("Left", "Right"):
        st = stations(Vr, br, side)
        dt = deltoid_tris(Vr, tri, br, side)
        rest_area = {k: section_area(Vr[v], br[side + ("LowerArm" if k == "bicep" else "Hand")] - br[side + ("UpperArm" if k == "bicep" else "LowerArm")]) if len(v) > 5 else None for k, v in st.items()}
        rest_del = tri_area(Vr, dt) if len(dt) else None
        for name in (poses or DEFAULT_POSES):
            if name not in P:
                continue
            V, b = P[name]
            row = {"pose": name, "side": side}
            for k, ids in st.items():
                if len(ids) > 5 and rest_area[k]:
                    ax = (b[side + ("LowerArm" if k == "bicep" else "Hand")] - b[side + ("UpperArm" if k == "bicep" else "LowerArm")])
                    row[k + "_ratio"] = round(section_area(V[ids], ax) / rest_area[k], 3)
            if rest_del:
                row["deltoid_surface_ratio"] = round(tri_area(V, dt) / rest_del, 3)
            rows.append(row)
    worst_belly = min([r[k] for r in rows for k in ("bicep_ratio", "forearm_ratio") if k in r] or [0])
    worst_del = min([r["deltoid_surface_ratio"] for r in rows if "deltoid_surface_ratio" in r] or [0])
    bad = [r for r in rows if any(r.get(k, 1) < BELLY_LIMIT for k in ("bicep_ratio", "forearm_ratio")) or r.get("deltoid_surface_ratio", 1) < DELTOID_LIMIT]
    return {"schema": "af-belly-area/1", "belly_limit": BELLY_LIMIT, "deltoid_limit": DELTOID_LIMIT, "rows": rows,
            "worst_belly": worst_belly, "worst_deltoid": worst_del, "failing_rows": len(bad),
            "result": "PASS" if rows and not bad else "FAIL"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--poses")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = measure(a.dump, a.poses.split(",") if a.poses else None)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    for r in res["rows"]:
        print(r)
    print(res["result"], "worst belly", res["worst_belly"], "worst deltoid", res["worst_deltoid"])
    return 0 if res["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
