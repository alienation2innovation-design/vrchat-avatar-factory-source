"""The wrist station a replacement hand attaches at, measured on the ARM.

READ-ONLY: opens a subject, measures, writes one JSON; saves no .blend.

WHY THIS EXISTS. The station of the worn 0.8.1 hands (-60 mm from the Hand
head on both sides) was measured by an instrument, `armsweep`, that lived in a
session scratchpad and is gone. Its method is recorded in
docs/r14/WRIST-CONNECTORS-MESHY-AUTHORITATIVE-2026-09-13.md: flood the mesh
component containing the hand, band it to the arm, and report every ring BY
LOCATION -- one clean ring per station and a profile that narrows to a single
minimum. This file is that method, committed, so the hand-production recipe's
wrist step has an executable (Replay R1, 2026-09-26).

THE TRAP IT EXISTS TO AVOID. `wrist_interface_probe` sections the WHOLE body
with an infinite plane. On a body whose arms HANG that plane also crosses the
torso and the legs, so distal of about -99 mm every station returns several
contours and the probe (correctly) reports no interface ring -- and its
"forearm minimum" lands where the plane last missed the torso, not at the
wrist. Here only the arm's own component is ever sectioned, so the plane
cannot reach anything else.

WHAT "THE ARM" IS, EXACTLY. Triangles whose three vertices lie within
`radius` of the capsule from the LowerArm head to `reach` past the Hand head,
flooded through shared edges from the triangle nearest the Hand head. A torso
triangle inside the capsule but not connected to the hand through the capsule
is not the arm. The ring at a station is the closed contour whose centroid is
NEAREST THE AXIS -- location, never rank.

    blender -b --python blender_scripts/qa/wrist_component_sweep.py -- \
        --subject <blend> --out <json> [--mesh Beeruz_Body] \
        [--lo -0.14 --hi 0.0 --step 0.002 --radius 0.09 --reach 0.12]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-wrist-component-sweep/1"


def capsule_distance(points, a, b):
    """Distance of each point from the segment a-b."""
    pts = np.asarray(points, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    ab = np.asarray(b, dtype=np.float64) - a
    t = np.clip(((pts - a) @ ab) / float(ab @ ab), 0.0, 1.0)
    return np.linalg.norm(pts - (a + np.outer(t, ab)), axis=1)


def arm_component(points, triangles, a, b, radius, seed_point):
    """Indices of the triangles that are the ARM: inside the capsule and
    edge-connected (through the capsule) to the triangle nearest `seed_point`."""
    tris = np.asarray(triangles, dtype=np.int64)
    inside_v = capsule_distance(points, a, b) <= radius
    inside = np.nonzero(inside_v[tris].all(axis=1))[0]
    if not len(inside):
        return np.zeros(0, dtype=np.int64)
    centres = np.asarray(points)[tris[inside]].mean(axis=1)
    seed = int(inside[int(np.argmin(np.linalg.norm(centres - np.asarray(seed_point), axis=1)))])
    by_edge = {}
    for f in inside:
        t = tris[f]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            key = (int(min(t[i], t[j])), int(max(t[i], t[j])))
            by_edge.setdefault(key, []).append(int(f))
    seen, stack = {seed}, [seed]
    while stack:
        f = stack.pop()
        t = tris[f]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            key = (int(min(t[i], t[j])), int(max(t[i], t[j])))
            for g in by_edge.get(key, ()):
                if g not in seen:
                    seen.add(g)
                    stack.append(g)
    return np.array(sorted(seen), dtype=np.int64)


def ring_at(sections, axis_point):
    """The closed contour nearest the axis, plus how many closed ones exist."""
    closed = [s for s in sections if s.get("closed") and s.get("centroid") is not None]
    if not closed:
        return None, 0
    best = min(closed, key=lambda s: float(np.linalg.norm(np.asarray(s["centroid"]) - axis_point)))
    return best, len(closed)


def narrowest_single(rows):
    """The least-perimeter station among those cutting exactly ONE closed
    contour of the arm, or None. A station with two arm contours (a cuff
    edge, a digit lobe) is not a clean ring and is never chosen."""
    single = [r for r in rows if r["closed_contours"] == 1 and r["ring"] is not None]
    if not single:
        return None
    return min(single, key=lambda r: r["ring"]["perimeter_m"])


def main() -> int:
    import bpy
    from blender_scripts.qa import wrist_interface_probe as W

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    subject = Path(args["subject"])
    out = Path(args["out"])
    mesh_name = args.get("mesh", "Beeruz_Body")
    lo, hi = float(args.get("lo", -0.14)), float(args.get("hi", 0.0))
    step = float(args.get("step", 0.002))
    radius, reach = float(args.get("radius", 0.09)), float(args.get("reach", 0.12))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[mesh_name]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    base_w, basis_w, gap = W._mesh_frames(body)
    points = basis_w if basis_w is not None else base_w      # the shape that ships
    tris = W._triangles(body)
    bones = W._bone_points(rig)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(),
                                            "sha256": hashlib.sha256(subject.read_bytes()).hexdigest()},
              "mesh": mesh_name, "basis_vs_base": gap, "blender": bpy.app.version_string,
              "parameters": {"lo_m": lo, "hi_m": hi, "step_m": step, "radius_m": radius,
                             "reach_m": reach},
              "method": ("arm component = capsule(LowerArm head -> Hand head + reach, radius) "
                         "flooded through shared edges from the hand; ring = closed contour "
                         "nearest the axis; station = narrowest single-ring section"),
              "sides": {}}
    n = int(round((hi - lo) / step)) + 1
    stations = [round(lo + step * i, 6) for i in range(n)]
    for side in ("Left", "Right"):
        head = bones[side + "Hand"]["head"]
        low = bones[side + "LowerArm"]["head"]
        axis = (head - low) / np.linalg.norm(head - low)
        arm = arm_component(points, tris, low, head + axis * reach, radius, head)
        sub = tris[arm]
        rows = []
        for s in stations:
            origin = head + axis * s
            sections = W.section_at(points, sub, origin, axis)
            ring, closed = ring_at(sections, origin)
            rows.append({"station_m": s, "contours": len(sections), "closed_contours": closed,
                         "ring": (None if ring is None else
                                  {"perimeter_m": ring["perimeter_m"], "area_m2": ring["area_m2"],
                                   "centroid": ring["centroid"],
                                   "centroid_off_axis_mm": round(float(np.linalg.norm(
                                       np.asarray(ring["centroid"]) - origin)) * 1000, 3)})})
        best = narrowest_single(rows)
        report["sides"][side] = {
            "hand_head": [float(x) for x in head], "lowerarm_head": [float(x) for x in low],
            "axis": [float(x) for x in axis], "arm_triangles": int(len(arm)),
            "profile": rows,
            "narrowest_single_ring": (None if best is None else
                                      {"station_m": best["station_m"],
                                       "perimeter_mm": round(best["ring"]["perimeter_m"] * 1000, 4),
                                       "centroid_off_axis_mm": best["ring"]["centroid_off_axis_mm"]}),
        }
        if best is None:
            report["sides"][side]["refusal"] = ("no station cut exactly one closed contour of "
                                                "the arm: the wrist cannot be located here")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    missing = [s for s, v in report["sides"].items() if v.get("narrowest_single_ring") is None]
    print(json.dumps({s: v.get("narrowest_single_ring") for s, v in report["sides"].items()}))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
