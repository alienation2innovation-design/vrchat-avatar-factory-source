"""WHERE the pinch probe's crossings and penetration are. Pure, host-side.

The Unity motion probe (`unity/bridge/MotionProbe.cs`, `PinchFacts`) reports
per side only TOTALS for the selected pinch: `edge_triangle_crossings` (every
edge of the thumb chain passing through a partner-chain triangle and every
partner-chain edge through a thumb-chain triangle, `ChainCheck`) and
`penetration_mm` (the deepest thumb-pad vertex lying behind a partner-pad
triangle's outward face within 10 mm, `PadGap`). It also writes the chosen
pose's skinned hand beside the report (`<report>-pinch-poses.json`, `PoseDump`):
positions (Unity world, metres, quantised to 1 um), the triangles, and a
region label per vertex:

    0  the rest of THIS hand (palm and the other digits; the dump's own
       legend says "other hand", but `PoseDump` keeps only vertices whose
       dominant bone is this side's Hand or one of its digit bones)
    2  thumb pad      -- dominant bone = the thumb Distal
    3  partner pad    -- a vertex of a triangle wholly dominated by the
                         partner Distal
    4  thumb chain    -- dominant bone = thumb Proximal / Intermediate
    5  partner chain  -- partner Proximal / Intermediate, and partner-Distal
                         vertices in no wholly-Distal triangle

The chains are therefore {2, 4} and {3, 5}, the partner pad triangles are
the triangles whose three vertices are all 3, and the probe's own counts are
RE-DERIVED from the dump before anything is localised: a localisation that
does not reproduce the reported count first is not a localisation of it.

THIS IS EDIT-MODE EVIDENCE. The pinch search runs in the edit-mode motion
probe on the digits only (8 muscles, the arm at the probe's rest muscles);
no VRChat constraint ticks there. It says nothing about Play-Mode motion.

`locate()` places each crossing on each digit's own bone polyline
(Proximal -> Intermediate -> Distal -> tip) using the bone positions the
probe recorded for the SAME refined start in `<report>-pose-transforms.json`;
the tip is where the chain's surface ends along the Distal bone's direction
(no tip bone is recorded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "af-pinch-locate/1"

REGION_NAMES = {0: "rest_of_hand", 2: "thumb_pad", 3: "partner_pad",
                4: "thumb_chain", 5: "partner_chain"}
THUMB_CHAIN = (2, 4)
PARTNER_CHAIN = (3, 5)
#: `PadGap`: a pad vertex counts as penetrating only within this depth
PENETRATION_WINDOW_M = 0.010
#: `PseudoNormal`: a barycentric coordinate under this is on an edge/vertex
BARY_EPS = 1e-3
#: `FanPool` / `PseudoNormal`: two vertices are one position within 1 um
SAME_POSITION_M2 = 1e-12


class PinchLocateError(Exception):
    pass


# ------------------------------------------------------------------ geometry

def unique_edges(tris) -> np.ndarray:
    """Undirected edges of `tris` (T, 3), deduplicated by index pair."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if not len(tris):
        return np.zeros((0, 2), dtype=np.int64)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def segment_triangle_hits(p0, p1, a, b, c):
    """`MotionProbe.SegmentHitsTriangle` for every (segment, triangle) pair.

    Moller-Trumbore on the open segment: u, v in the closed triangle and
    0 < t < 1. Returns (hit (E, T) bool, t (E, T)).
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    d = (p1 - p0)[:, None, :]
    e1 = (b - a)[None, :, :]
    e2 = (c - a)[None, :, :]
    h = np.cross(d, e2)
    det = np.einsum("etk,etk->et", np.broadcast_to(e1, h.shape), h)
    ok = np.abs(det) >= 1e-14
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 / det
        s = p0[:, None, :] - a[None, :, :]
        u = f * np.einsum("etk,etk->et", s, h)
        q = np.cross(s, np.broadcast_to(e1, s.shape))
        v = f * np.einsum("etk,etk->et", np.broadcast_to(d, q.shape), q)
        t = f * np.einsum("etk,etk->et", np.broadcast_to(e2, q.shape), q)
    hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
    return hit, t


def closest_on_triangle(p, a, b, c) -> np.ndarray:
    """Closest point to `p` on triangle abc (Ericson, Real-Time Collision
    Detection 5.1.5) -- the region logic `ClosestOnTriangle` implements."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else np.zeros(3)


def _face_normal(X, tri):
    a, b, c = X[tri[0]], X[tri[1]], X[tri[2]]
    return _unit(np.cross(b - a, c - a))


def _angle(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip((u @ v) / (nu * nv), -1.0, 1.0))))


def pseudo_normal(X, T, k, q, fan) -> np.ndarray:
    """`MotionProbe.PseudoNormal`: face normal inside a face, the sum of the
    face normals sharing the edge on an edge, the angle-weighted sum at a
    vertex -- the fan matched BY POSITION over `fan` (triangle indices)."""
    ids = T[k]
    a, b, c = X[ids[0]], X[ids[1]], X[ids[2]]
    v0, v1, v2 = b - a, c - a, q - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-20:
        return _face_normal(X, ids)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bary = np.array([1.0 - bv - bw, bv, bw])
    zero = int((bary < BARY_EPS).sum())
    if zero == 0:
        return _face_normal(X, ids)

    def at0(v, p):
        return float(((X[v] - p) ** 2).sum()) < SAME_POSITION_M2

    n = np.zeros(3)
    if zero == 1:
        e = [X[ids[i]] for i in range(3) if bary[i] >= BARY_EPS]
        for t in fan:
            tv = T[t]
            if any(at0(v, e[0]) for v in tv) and any(at0(v, e[1]) for v in tv):
                n = n + _face_normal(X, tv)
    else:
        pv = X[ids[int(np.argmax(bary))]]
        for t in fan:
            tv = list(T[t])
            at = next((i for i, v in enumerate(tv) if at0(v, pv)), -1)
            if at < 0:
                continue
            e1 = X[tv[(at + 1) % 3]] - pv
            e2 = X[tv[(at + 2) % 3]] - pv
            n = n + _angle(e1, e2) * _face_normal(X, tv)
    return _unit(n) if float(n @ n) > 1e-24 else _face_normal(X, ids)


# ------------------------------------------------------------------ the dump

class SideDump:
    """One side of `<report>-pinch-poses.json`, with the probe's sets."""

    def __init__(self, dump: dict):
        self.side = dump["side"]
        self.X = np.asarray(dump["positions"], dtype=float)
        self.R = np.asarray(dump["region"], dtype=np.int64)
        self.T = np.asarray(dump["triangles"], dtype=np.int64).reshape(-1, 3)
        if len(self.R) != len(self.X):
            raise PinchLocateError("%s: %d region labels for %d positions"
                                   % (self.side, len(self.R), len(self.X)))
        rt = self.R[self.T] if len(self.T) else np.zeros((0, 3), np.int64)
        self.thumb_chain_tris = np.nonzero(np.all(np.isin(rt, THUMB_CHAIN), axis=1))[0]
        self.partner_chain_tris = np.nonzero(np.all(np.isin(rt, PARTNER_CHAIN), axis=1))[0]
        self.partner_pad_tris = np.nonzero(np.all(rt == 3, axis=1))[0]
        self.thumb_pad_vertices = np.nonzero(self.R == 2)[0]

    def counts(self) -> dict:
        return {"thumb_pad_vertices": int(len(self.thumb_pad_vertices)),
                "partner_pad_triangles": int(len(self.partner_pad_tris)),
                "thumb_chain_vertices": int(np.isin(self.R, THUMB_CHAIN).sum()),
                "thumb_chain_triangles": int(len(self.thumb_chain_tris)),
                "partner_chain_triangles": int(len(self.partner_chain_tris))}


def crossings(sd: SideDump) -> list:
    """Every edge-triangle crossing `ChainCheck` counts, one row each."""
    rows = []
    for direction, own, other in (
            ("thumb_edge_through_partner_triangle", sd.thumb_chain_tris, sd.partner_chain_tris),
            ("partner_edge_through_thumb_triangle", sd.partner_chain_tris, sd.thumb_chain_tris)):
        E = unique_edges(sd.T[own])
        B = sd.T[other]
        if not len(E) or not len(B):
            continue
        hit, t = segment_triangle_hits(sd.X[E[:, 0]], sd.X[E[:, 1]],
                                       sd.X[B[:, 0]], sd.X[B[:, 1]], sd.X[B[:, 2]])
        # `ChainCheck` skips a triangle that shares an INDEX with the edge
        share = (B[None, :, :, None] == E[:, None, None, :]).any(axis=(2, 3))
        hit &= ~share
        for ei, ti in zip(*np.nonzero(hit)):
            p0, p1 = sd.X[E[ei, 0]], sd.X[E[ei, 1]]
            rows.append({
                "direction": direction,
                "edge": [int(E[ei, 0]), int(E[ei, 1])],
                "edge_regions": [REGION_NAMES[int(r)] for r in sd.R[E[ei]]],
                "triangle": int(other[ti]),
                "triangle_regions": [REGION_NAMES[int(r)] for r in sd.R[B[ti]]],
                "point_m": [float(v) for v in p0 + float(t[ei, ti]) * (p1 - p0)],
            })
    return rows


def penetration(sd: SideDump, window_m=PENETRATION_WINDOW_M) -> list:
    """`PadGap`'s penetration, per thumb-pad vertex that lies BEHIND its
    nearest partner-pad triangle within `window_m`: depth, where, and on
    which triangle. The probe reports the max of these."""
    T, X = sd.T, sd.X
    pad = sd.partner_pad_tris
    if not len(pad):
        return []
    pad_pts = X[np.unique(T[pad].ravel())]
    # FanPool: every triangle with a vertex within 1 um of a pad vertex
    near = np.zeros(len(X), dtype=bool)
    for i, p in enumerate(X):
        near[i] = bool((((pad_pts - p) ** 2).sum(axis=1) < SAME_POSITION_M2).any())
    fan = [int(k) for k in range(len(T)) if near[T[k]].any()]
    out = []
    for v in sd.thumb_pad_vertices:
        p = X[v]
        best = None
        for k in pad:
            q = closest_on_triangle(p, *X[T[k]])
            d = float(np.linalg.norm(p - q))
            if best is None or d < best[0]:
                best = (d, int(k), q)
        d, k, q = best
        side = float((p - q) @ pseudo_normal(X, T, k, q, fan))
        if d < window_m and side < 0.0 and d > 0.0:
            out.append({"vertex": int(v), "depth_mm": round(d * 1000.0, 4),
                        "point_m": [float(c) for c in p], "triangle": k})
    out.sort(key=lambda r: -r["depth_mm"])
    return out


# ------------------------------------------------------------------ bones

def joints_for_start(pose_transforms: dict, side: str, start: int) -> dict:
    """Bone WORLD positions of one refined pinch start, from the probe's
    pose-transforms dump (`RecordPoseTransforms`, source pinch.refined_start)."""
    names = [b["name"] for b in pose_transforms["bones"]]
    rows = [r for r in pose_transforms["poses"]
            if r.get("source") == "pinch.refined_start" and r.get("side") == side
            and r.get("start") == start]
    if len(rows) != 1:
        raise PinchLocateError("%d pose-transforms rows for pinch start %s/%s"
                               % (len(rows), side, start))
    return {n: np.asarray(t[:3], dtype=float) for n, t in zip(names, rows[0]["transforms"])}


def digit_polyline(joints: dict, side: str, digit: str, surface_pts) -> list:
    """[(name, point)] Proximal, Intermediate, Distal heads and the tip: the
    farthest `surface_pts` along the Distal bone's direction (none recorded)."""
    pr, it, di = (joints[side + digit + j] for j in ("Proximal", "Intermediate", "Distal"))
    ax = _unit(di - it)
    reach = float(max(0.0, np.max((np.asarray(surface_pts) - di) @ ax))) if len(surface_pts) else 0.0
    return [("Proximal", pr), ("Intermediate", it), ("Distal", di), ("tip", di + ax * reach)]


def locate(point, polyline) -> dict:
    """Nearest bone segment of `polyline` to `point`: the segment (named by
    its head), the fraction along it, mm from its head, and the radial
    offset from the bone axis (mm) -- the surface depth, not an error."""
    p = np.asarray(point, float)
    best = None
    for (n0, a), (_, b) in zip(polyline[:-1], polyline[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
        off = float(np.linalg.norm(p - (a + t * ab)))
        if best is None or off < best["offset_mm"] / 1000.0:
            best = {"segment": n0, "fraction": round(t, 3),
                    "along_mm": round(t * np.sqrt(L2) * 1000.0, 2),
                    "segment_length_mm": round(float(np.sqrt(L2)) * 1000.0, 2),
                    "offset_mm": round(off * 1000.0, 2)}
    return best


# ------------------------------------------------------------------ report

def _tally(rows, key):
    out = {}
    for r in rows:
        k = key(r)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def localize_side(dump: dict, joints=None, thumb="Thumb", partner="Index",
                  reported=None) -> dict:
    """Crossings and penetration of one side, re-derived and localised.

    `reported` is the probe's own row for the side (motion-probe-report
    pinch.sides[side]); when given, the re-derived counts are checked
    against it and `reproduces` says whether they agree EXACTLY.
    """
    sd = SideDump(dump)
    rows = crossings(sd)
    pen = penetration(sd)
    polylines = None
    if joints is not None:
        polylines = {
            "thumb": digit_polyline(joints, sd.side, thumb, sd.X[np.isin(sd.R, THUMB_CHAIN)]),
            "partner": digit_polyline(joints, sd.side, partner, sd.X[np.isin(sd.R, PARTNER_CHAIN)]),
        }
        for r in rows:
            r["on_thumb"] = locate(r["point_m"], polylines["thumb"])
            r["on_partner"] = locate(r["point_m"], polylines["partner"])
        for r in pen:
            r["on_thumb"] = locate(r["point_m"], polylines["thumb"])
            r["on_partner"] = locate(r["point_m"], polylines["partner"])
    pts = np.asarray([r["point_m"] for r in rows]) if rows else np.zeros((0, 3))
    out = {
        "side": sd.side,
        "evidence": "EDIT-MODE pinch search (digits only, 8 muscles); not Play-Mode motion",
        "sets": sd.counts(),
        "edge_triangle_crossings": len(rows),
        "by_direction": _tally(rows, lambda r: r["direction"]),
        "by_region_pair": _tally(rows, lambda r: "%s edge x %s triangle" % (
            "+".join(sorted(set(r["edge_regions"]))), "+".join(sorted(set(r["triangle_regions"]))))),
        "cluster_extent_mm": ([round(float(v) * 1000.0, 2) for v in pts.max(axis=0) - pts.min(axis=0)]
                              if len(pts) else None),
        "crossings": rows,
        "penetration_mm": pen[0]["depth_mm"] if pen else 0.0,
        "penetrating_vertices": pen,
    }
    if polylines is not None:
        out["by_segment"] = _tally(rows, lambda r: "thumb %s / %s %s" % (
            r["on_thumb"]["segment"], partner.lower(), r["on_partner"]["segment"]))
        out["polylines_mm"] = {k: {n: [round(float(c) * 1000.0, 2) for c in p] for n, p in v}
                               for k, v in polylines.items()}
    if reported is not None:
        cc = (reported.get("chain_cross_check") or {})
        best = reported.get("best") or {}
        want = {"edge_triangle_crossings": cc.get("edge_triangle_crossings"),
                "thumb_chain_triangles": cc.get("thumb_chain_triangles"),
                "partner_chain_triangles": cc.get("partner_chain_triangles"),
                "partner_pad_triangles": reported.get("partner_pad_triangles"),
                "thumb_pad_vertices": reported.get("thumb_pad_vertices"),
                "penetration_mm": best.get("penetration_mm")}
        got = {"edge_triangle_crossings": len(rows),
               "thumb_chain_triangles": out["sets"]["thumb_chain_triangles"],
               "partner_chain_triangles": out["sets"]["partner_chain_triangles"],
               "partner_pad_triangles": out["sets"]["partner_pad_triangles"],
               "thumb_pad_vertices": out["sets"]["thumb_pad_vertices"],
               "penetration_mm": round(out["penetration_mm"], 3)}
        diff = {k: {"reported": want[k], "rederived": got[k]} for k in want
                if want[k] is not None and (abs(float(want[k]) - float(got[k])) > 1.5e-3
                                            if k == "penetration_mm" else want[k] != got[k])}
        out["reproduces"] = not diff
        out["reproduction_differences"] = diff
    return out


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def localize(unity_parity_dir) -> dict:
    """Both sides of the selected pinch, from a verify run's unity-parity dir."""
    U = Path(unity_parity_dir)
    poses_p = U / "motion-probe-report-pinch-poses.json"
    report_p = U / "motion-probe-report.json"
    pt_p = U / "motion-probe-report-pose-transforms.json"
    poses = json.loads(poses_p.read_text(encoding="utf-8"))
    report = json.loads(report_p.read_text(encoding="utf-8"))
    pinch = report.get("pinch") or {}
    pt = json.loads(pt_p.read_text(encoding="utf-8")) if pt_p.is_file() else None
    sides = {}
    for dump in poses.get("sides") or []:
        side = dump["side"]
        row = (pinch.get("sides") or {}).get(side) or {}
        start = (row.get("best") or {}).get("start")
        joints = joints_for_start(pt, side, start) if (pt is not None and start is not None) else None
        sides[side] = localize_side(dump, joints, pinch.get("thumb", "Thumb"),
                                    pinch.get("partner", "Index"), reported=row)
        sides[side]["selected_start"] = start
    return {"schema": SCHEMA,
            "sources": {p.name: {"path": p.as_posix(), "sha256": _sha(p)}
                        for p in (poses_p, report_p, pt_p) if p.is_file()},
            "evidence_kind": "EDIT-MODE motion probe pinch search (MotionProbe.PinchFacts): digits only; "
                             "no VRChat constraint runs; distinct from Play-Mode motion evidence",
            "sides": sides}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("unity_parity_dir")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = localize(a.unity_parity_dir)
    text = json.dumps(res, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
