"""Which end of a generated part is the wrist, decided by structure.

WHY THIS EXISTS, and it is not a tidy-up. The assembler used to orient
the part with a WIDTH heuristic -- "the narrow end is the wrist" -- and
then take the wrist at a hard-coded `WRIST_T = 0.85` along that axis.
The two disagreed with each other, and the constant was on the wrong
end: sweeping hand4-a shows FOUR separate contours between t=0.60 and
t=0.825, which are four fingers, and ONE contour from t=0.025 to
t=0.375, which is the wrist running into the palm.

So t=0.85 was inside the finger group. The cut there opened three rings
of 230, 225 and 198 vertices, and the bridging writer that preceded
this one cut at the same place, reported `boundary_edges: 1533` -- one
number summed over rings it never counted -- and joined the forearm to
the middle of the fingers.

WIDTH CANNOT DECIDE THIS. Four fingers fanned out span more than the
wrist they hang off, so "narrow" and "wrist" are not the same question,
and on a fist or a splayed hand they give opposite answers.

CONTOUR STRUCTURE CAN. A cut across the digits opens one contour per
digit; a cut across a wrist opens exactly one. That is a topological
fact about hands, feet, tails and horns alike, and it does not care how
wide anything is.

The wrist station is then the least perimeter inside the LONGEST
unbroken run of single-contour stations -- longest, because a fingertip
also produces a short single-contour run at the far extremity, and it
would otherwise win on perimeter every time.
"""
from __future__ import annotations

import numpy as np


def _rings(bm):
    """Boundary cycles, keyed on the ELEMENTS rather than on `.index`.

    bmesh leaves `.index` stale after a topology change, and a
    visited-set built on stale indices splits one clean cycle into a
    long ring plus fragments -- which here would read as extra contours
    and move the wrist station.
    """
    border = [e for e in bm.edges if len(e.link_faces) == 1]
    adjacency = {}
    for edge in border:
        for vert in edge.verts:
            adjacency.setdefault(vert, []).append(edge)
    rings, seen = [], set()
    for start in border:
        if start in seen:
            continue
        vert = start.verts[0]
        ring, edge, cursor = [vert], start, vert
        seen.add(start)
        while True:
            cursor = edge.other_vert(cursor)
            nxt = [e for e in adjacency.get(cursor, []) if e not in seen]
            if not nxt:
                break
            ring.append(cursor)
            edge = nxt[0]
            seen.add(edge)
        rings.append(ring)
    return rings


def sweep(meshes, axis, centre, lo, hi, steps=41):
    """Per station: the contours, with perimeter and centroid.

    The centroids are what make the THUMB findable. Scanning from the
    wrist toward the digits, the first station that opens two contours
    is where one digit has separated from the rest of the hand, and on
    a hand that digit is the thumb.
    """
    import bmesh
    from mathutils import Vector

    out = []
    for step in range(steps):
        t = step / (steps - 1)
        plane = centre + axis * (lo + (hi - lo) * t)
        rows = []
        for obj in meshes:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7,
                                   plane_co=Vector(plane),
                                   plane_no=Vector(axis),
                                   clear_outer=False, clear_inner=True)
            bm.verts.ensure_lookup_table()
            for ring in _rings(bm):
                pts = [np.asarray(v.co) for v in ring]
                rows.append({
                    "perimeter": sum(
                        float(np.linalg.norm(pts[(k + 1) % len(pts)] - p))
                        for k, p in enumerate(pts)),
                    "centroid": np.mean(pts, axis=0),
                })
            bm.free()
        rows.sort(key=lambda r: r["perimeter"], reverse=True)
        out.append({"t": t, "contours": len(rows),
                    "perimeter": rows[0]["perimeter"] if rows else None,
                    "rows": rows})
    return out


def longest_single_run(stations):
    """The longest unbroken run of stations opening exactly one contour."""
    best, current = (0, 0), None
    for i, row in enumerate(stations):
        if row["contours"] == 1:
            current = i if current is None else current
            if i - current + 1 > best[1] - best[0]:
                best = (current, i + 1)
        else:
            current = None
    return best


def orient_and_find_wrist(meshes, steps=41):
    """Return (axis toward the DIGITS, wrist station t, evidence).

    The axis is oriented so +t runs toward the digit end, which is the
    end nearer the station that opens the most contours.
    """
    pts = []
    for obj in meshes:
        m = np.asarray(obj.matrix_world)
        v = np.array([tuple(x.co) for x in obj.data.vertices],
                     dtype=np.float64)
        pts.append(v @ m[:3, :3].T + m[:3, 3])
    cloud = np.vstack(pts)
    centre = cloud.mean(axis=0)
    _u, _s, vt = np.linalg.svd(cloud - centre, full_matrices=False)
    axis = vt[0]
    proj = (cloud - centre) @ axis
    lo, hi = float(proj.min()), float(proj.max())

    stations = sweep(meshes, axis, centre, lo, hi, steps)
    busiest = max(range(len(stations)), key=lambda i: stations[i]["contours"])
    if stations[busiest]["contours"] < 2:
        raise SystemExit(
            "no station on this part opens more than one contour, so "
            "there is no digit end to orient by. A part with no digits "
            "needs its wrist station declared explicitly.")

    flipped = stations[busiest]["t"] < 0.5
    if flipped:
        axis = -axis
        proj = -proj
        lo, hi = float(proj.min()), float(proj.max())
        stations = sweep(meshes, axis, centre, lo, hi, steps)

    # RE-FIND THE BUSIEST STATION AFTER THE FLIP. `busiest` is an index
    # into the sweep taken BEFORE the axis was reversed, and reading it
    # against the sweep taken after mirrors it to a different station
    # entirely -- which reported "digit_end_contours: 1" for a part
    # whose digit end opens four.
    busiest = max(range(len(stations)), key=lambda i: stations[i]["contours"])

    start, stop = longest_single_run(stations)
    if stop - start < 2:
        raise SystemExit(
            "the part has no run of single-contour stations long enough "
            "to hold a wrist")
    run = stations[start:stop]
    wrist = min(run, key=lambda r: r["perimeter"])

    # THE THUMB. Scanning from the wrist toward the digits, the first
    # station opening two contours is where one digit has separated
    # from the rest of the hand; on a hand that digit is the thumb, and
    # it is the only one that separates before the others do.
    thumb = None
    for row in stations:
        if row["contours"] == 2 and row["t"] > wrist["t"]:
            big, small = row["rows"][0], row["rows"][1]
            direction = np.asarray(small["centroid"]) - np.asarray(
                big["centroid"])
            direction = direction - axis * float(np.dot(direction, axis))
            length = float(np.linalg.norm(direction))
            if length > 1e-9:
                thumb = {
                    "station_t": round(row["t"], 4),
                    "direction": (direction / length).tolist(),
                    "separated_perimeter_ratio": round(
                        small["perimeter"] / big["perimeter"], 6),
                }
            break

    evidence = {
        "thumb": thumb,
        "thumb_rule": ("the first station distal of the wrist that opens "
                       "TWO contours: one digit has left the hand mass, "
                       "and on a hand that digit is the thumb"),
        "digit_end_station_t": round(stations[busiest]["t"], 4),
        "digit_end_contours": stations[busiest]["contours"],
        "axis_flipped_to_point_at_digits": bool(flipped),
        "single_contour_run_t": [round(run[0]["t"], 4),
                                 round(run[-1]["t"], 4)],
        "wrist_t": round(wrist["t"], 4),
        "wrist_perimeter_units": wrist["perimeter"],
        "why_not_width": ("four fingers fanned out span more than the "
                          "wrist they hang off, so a width heuristic "
                          "answers a different question and gives "
                          "opposite answers on a fist and a splayed "
                          "hand"),
        "stations": [{"t": round(r["t"], 4), "contours": r["contours"],
                      "perimeter_units": r["perimeter"]} for r in stations],
    }
    return axis, centre, lo, hi, wrist["t"], evidence
