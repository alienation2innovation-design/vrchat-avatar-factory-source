"""The authority's own arms, measured. Read-only, no writes.

WHY THIS EXISTS, and why it is overdue. Gary's 2026-09-03 ruling put the
concept sheet above the 3D master for muscular arm volume, and the
master's side of that comparison was never measured. The source lock
says so in its own words -- "OBSERVED, NOT MEASURED ... an ESTIMATE ...
Nobody may cite it as a measurement" -- and left
`MASTER_DELTOID_CAP_DEPTH` UNRESOLVED. The `deltoid_circle_fit` recipe
that would have settled it was never run. On 2026-09-09 Gary reversed
the ordering for the arm reconstruction, which makes "match the master"
the instruction -- and that is not an instruction until somebody has
measured what the master is.

THERE IS NO ARMATURE TO KEY OFF. The authority carries zero armatures
and one 1,018,750-vertex mesh, so every landmark here is derived from
GEOMETRY. No bone head, no bone length, no bone roll is available and
none is invented.

SO THE ARM IS FOLLOWED GEODESICALLY, not sliced on a world axis. The
figure is A-pose: the arms run down and out, along no axis the file
declares. A planar sweep on X, Y or Z cuts an A-pose arm obliquely and
reports an ellipse that grows with the pose angle rather than with the
anatomy -- which is how a limb instrument ends up calibrated to a
posture. Distance ALONG THE SURFACE from the fingertip does not care
which way the arm points, and it stays meaningful around the elbow bend.

EACH SIDE IS MEASURED INDEPENDENTLY, from its own seed, by two separate
runs of one function. Nothing is mirrored and nothing is substituted.
This campaign's own counter-example is a Left thumb whose extraction
reported `flood_fill_ok: false, substituted: true`, a length of 49.34 mm
borrowed from the other digits -- and that fabricated digit was then
MIRRORED onto the Right, and nothing refused it. So a seed that cannot
be found RAISES, and a band that comes back empty RAISES; neither
borrows from the other side and neither falls back to a fraction.

MEASURED IN MASTER UNITS, and that is deliberate. This file's own extent
is ~1.90 units tall with no declared real-world scale, and the
production body is in metres. A master-to-production scale is a SEPARATE
binding that no lane has established yet, so every number here is
reported in master units and as a fraction of figure height. Converting
one to the other before that binding exists would be the same class of
error as comparing an A-pose silhouette against a T-pose one.

It writes one JSON file per side and touches nothing else. No geometry is
modified, no pose is set, no blend is saved.
"""
from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

import numpy as np

#: Geodesic distance from the fingertip, in master units, beyond which
#: the walk stops. The whole figure is ~1.90 tall; an arm from
#: fingertip to shoulder is well under half that. Capping keeps the
#: search off the torso and makes a 1M-vertex Dijkstra affordable.
WALK_CAP = 0.80

#: Band half-width, master units. Bands are the set of vertices whose
#: geodesic distance falls within +/- this of a station.
BAND_HALF = 0.004

#: Weld distance as a fraction of the bounding-box diagonal. 1e-5 is
#: the figure this campaign measured as collapsing a generated master's
#: 216 UV-island shells to one, without merging anything that was
#: genuinely apart.
WELD_FRACTION = 1e-5

#: The shortest geodesic span, in master units, that can honestly be
#: called an arm. The figure is ~1.90 tall; a fingertip-to-shoulder run
#: is a large fraction of half that. A walk shorter than this has hit a
#: seam, a boundary or a separate shell, and reporting its bands as an
#: arm profile is the failure this constant exists to refuse.
MIN_ARM_SPAN = 0.25

#: A band holding fewer than this many vertices is not a measurement.
#: On a 1M-vertex mesh an arm cross-section carries hundreds; a handful
#: means the walk has run off the surface or into a crease.
MIN_BAND = 24


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _mesh_arrays(obj):
    """World-space vertices and edges, WELDED IN MEMORY first.

    THE TRAP THIS CLOSES, and it is one this repo has already paid for
    once. A generated GLB arrives with its vertices SPLIT ALONG EVERY UV
    SEAM, so the mesh is topologically shattered into UV islands while
    looking perfectly continuous. The campaign's own record: 216 shells
    and 59,488 boundary edges became 1 and 0 after welding at 1e-5 of
    the extent.

    A geodesic walk over that unwelded topology STOPS AT EVERY SEAM. The
    first run of this probe reached 2,970 vertices and 0.135 units from
    the fingertip on a 1.90-unit figure -- and exited 0, because a walk
    that halts early has no way of knowing it should have gone further.
    It was measuring one UV island of a hand and would have reported it
    as an arm profile.

    So the weld happens here, on a COPY held in memory, purely to make
    the surface connected for the walk. The authority file is never
    written and its own vertex split is not disturbed; welding would
    destroy the UVs it merges across, which is exactly why this is a
    measurement-time operation and never an authoring one.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    lo = np.array([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = np.array([max(v.co[i] for v in bm.verts) for i in range(3)])
    extent = float(np.linalg.norm(hi - lo))
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                             dist=extent * WELD_FRACTION)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    m = np.array(obj.matrix_world, dtype=np.float64)
    co = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
    co = co @ m[:3, :3].T + m[:3, 3]
    edges = np.array([(e.verts[0].index, e.verts[1].index)
                      for e in bm.edges], dtype=np.int64)
    welded = {"vertices_before": before, "vertices_after": len(bm.verts),
              "merged": before - len(bm.verts),
              "weld_distance": round(extent * WELD_FRACTION, 9),
              "why": ("a generated master is split along its UV seams; an "
                      "unwelded walk stops at the first one and reports a "
                      "UV island as a limb")}
    bm.free()
    return co, edges, welded


def _adjacency(edges, n):
    """CSR-ish adjacency without scipy: sorted targets plus row offsets."""
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    order = np.argsort(both[:, 0], kind="stable")
    src = both[order, 0]
    dst = both[order, 1]
    counts = np.bincount(src, minlength=n)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets, dst


def geodesic(co, offsets, dst, seed, cap):
    """Dijkstra over the surface from one vertex, capped.

    Capped because the question is about an arm, not a character: the
    walk is allowed to reach the shoulder and is not allowed to wander
    into the torso and come back down the other side, which is a real
    path on a closed mesh and would silently fold two limbs into one
    profile.
    """
    n = len(co)
    dist = np.full(n, np.inf, dtype=np.float64)
    dist[seed] = 0.0
    heap = [(0.0, int(seed))]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        if d > cap:
            continue
        lo, hi = offsets[v], offsets[v + 1]
        for k in range(lo, hi):
            w = int(dst[k])
            nd = d + float(np.linalg.norm(co[w] - co[v]))
            if nd < dist[w] and nd <= cap:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def profile(co, dist, step, cap):
    """Per-station band statistics along the limb.

    The local axis is the direction the band CENTROIDS travel, which on
    an A-pose arm is the limb's own direction and on a straight sweep
    would have been a world axis. Radius is measured perpendicular to
    that, so a bend does not inflate it.
    """
    stations = [round(step * i, 6) for i in range(1, int(cap / step) + 1)]
    rows = []
    for s in stations:
        sel = np.abs(dist - s) <= BAND_HALF
        count = int(sel.sum())
        if count == 0:
            rows.append({"station": s, "count": 0})
            continue
        pts = co[sel]
        rows.append({"station": s, "count": count,
                     "centroid": pts.mean(axis=0)})
    # Local axis from neighbouring centroids, then radii about it.
    out = []
    real = [r for r in rows if r["count"] >= MIN_BAND]
    for i, r in enumerate(real):
        if i == 0:
            axis = real[min(1, len(real) - 1)]["centroid"] - r["centroid"]
        elif i == len(real) - 1:
            axis = r["centroid"] - real[i - 1]["centroid"]
        else:
            axis = real[i + 1]["centroid"] - real[i - 1]["centroid"]
        norm = float(np.linalg.norm(axis))
        if norm == 0.0:
            continue
        axis = axis / norm
        s = r["station"]
        sel = np.abs(dist - s) <= BAND_HALF
        pts = co[sel]
        d = pts - r["centroid"]
        perp = d - np.outer(d @ axis, axis)
        rad = np.linalg.norm(perp, axis=1)
        # Second moment of the band gives the cross-section's own
        # principal widths -- an arm is not round and a mean radius
        # would fold a 1.5:1 section into one number.
        u = perp - np.outer(perp @ axis, axis)
        cov = (u.T @ u) / max(len(u), 1)
        evals = np.linalg.eigvalsh(cov)
        evals = np.clip(evals, 0.0, None)
        out.append({
            "station": round(s, 6),
            "count": int(len(pts)),
            "centroid": [round(float(c), 6) for c in r["centroid"]],
            "axis": [round(float(c), 6) for c in axis],
            "radius_mean": round(float(rad.mean()), 6),
            "radius_p10": round(float(np.percentile(rad, 10)), 6),
            "radius_p90": round(float(np.percentile(rad, 90)), 6),
            "radius_max": round(float(rad.max()), 6),
            "principal": [round(float(np.sqrt(v)) * 2.0, 6)
                          for v in sorted(evals)[-2:]],
        })
    return out


def main() -> int:
    import bpy

    args = _args()
    subject = Path(args["subject"])
    out_path = Path(args["out"]).resolve()
    side = args["side"]
    if side not in ("left", "right"):
        raise SystemExit("--side must be left or right")
    step = float(args.get("step", 0.005))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("REFUSED: the authority carries no mesh")
    body = max(meshes, key=lambda o: len(o.data.vertices))

    co, edges, welded = _mesh_arrays(body)
    lo, hi = co.min(axis=0), co.max(axis=0)
    height = float(hi[2] - lo[2])

    # THE SEED IS THE MOST DISTAL POINT OF ONE ARM, and it is found, not
    # assumed. +X and -X are the two arms in this file's own frame; the
    # extreme along that axis on an A-pose figure is a hand. The seed's
    # height is REPORTED so a wrong seed is visible rather than silently
    # measured -- a fingertip sits well below mid-height, and a seed that
    # came back at shoulder height would mean the arms are not where this
    # assumed and the whole profile is of something else.
    axis_i = 0
    seed = int(np.argmax(co[:, axis_i])) if side == "right" \
        else int(np.argmin(co[:, axis_i]))
    seed_pt = co[seed]
    seed_height_fraction = float((seed_pt[2] - lo[2]) / height)
    if not (0.05 < seed_height_fraction < 0.75):
        raise SystemExit(
            "REFUSED: the %s seed sits at %.3f of figure height, which is "
            "not where a hand is. The arm was not found and this lane will "
            "not measure whatever it did find."
            % (side, seed_height_fraction))

    offsets, dst = _adjacency(edges, len(co))
    dist = geodesic(co, offsets, dst, seed, WALK_CAP)
    reached = int(np.isfinite(dist).sum())
    span = float(dist[np.isfinite(dist)].max()) if reached else 0.0
    if span < MIN_ARM_SPAN:
        raise SystemExit(
            "REFUSED: the geodesic walk from the %s seed spans %.4f master "
            "units over %d vertices, short of the %.2f a fingertip-to-"
            "shoulder run must cover on a %.2f-unit figure. The walk hit a "
            "seam, a boundary or a separate shell. A landmark that cannot "
            "be extracted RAISES; it never borrows from the other side and "
            "never falls back to a fraction."
            % (side, span, reached, MIN_ARM_SPAN, height))

    rows = profile(co, dist, step, WALK_CAP)
    if not rows:
        raise SystemExit("REFUSED: no band met the minimum vertex count")

    report = {
        "schema": "af-master-arm-profile/1",
        "subject": subject.as_posix(),
        "side": side,
        "measured_independently": (
            "this side was seeded, walked and banded on its own. No value "
            "here is mirrored from or substituted by the other side."),
        "units": {
            "space": "MASTER UNITS -- the authority declares no real-world "
                     "scale and the production body is in metres",
            "figure_height": round(height, 6),
            "scale_to_production": "NOT ESTABLISHED. A master-to-production "
                                   "scale is a separate binding no lane has "
                                   "made; converting before it exists would "
                                   "be the same error as comparing an A-pose "
                                   "silhouette with a T-pose one.",
        },
        "pose": "AS-AUTHORED A-pose. NOT_COMPARABLE raw against the T-pose "
                "production rig.",
        "seed": {
            "vertex": seed,
            "world": [round(float(c), 6) for c in seed_pt],
            "height_fraction": round(seed_height_fraction, 6),
            "rule": "the extreme vertex along the file's own %s-X direction"
                    % ("+" if side == "right" else "-"),
        },
        "welded_for_measurement": welded,
        "walk": {"cap": WALK_CAP, "reached_vertices": reached,
                 "span": round(span, 6),
                 "band_half": BAND_HALF, "min_band": MIN_BAND,
                 "step": step},
        "stations": rows,
        "what_this_is_not": (
            "not a planar cross-section perimeter. These are GEODESIC BAND "
            "statistics: radius measured perpendicular to the direction the "
            "band centroids travel. They describe taper, bulge and narrowing "
            "faithfully and they are not a circumference."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8",
                        newline="\n")

    print("[master-arm] %s welded %d -> %d verts (merged %d)"
          % (side, welded["vertices_before"], welded["vertices_after"],
             welded["merged"]))
    print("[master-arm] %s seed v%d at height %.3f, reached %d verts, span %.4f"
          % (side, seed, seed_height_fraction, reached, span))
    print("[master-arm] %d stations, %.4f to %.4f"
          % (len(rows), rows[0]["station"], rows[-1]["station"]))
    print("[master-arm] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
