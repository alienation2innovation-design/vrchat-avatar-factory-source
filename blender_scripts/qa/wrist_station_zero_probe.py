"""The live cross-section AT the wrist joint. Read-only, no writes.

WHY THIS EXISTS. `wrist_interface_probe` reports the FOREARM MINIMUM --
"least cross-section perimeter among stations cutting exactly one
closed contour" -- and on this rig that lands 58.364 mm (Left) and
59.637 mm (Right) PROXIMAL of the Hand bone's head. It was chosen as
where a replacement would have to meet the ARM, and it is the right
station for that question.

It is the wrong station for a SCALE COMPARISON against a generated
hand, whose own proximal ring sits at its wrist, not 58 mm up a
forearm it does not have. Dividing one by the other is not a scale, and
doing so is what produced a 23-30% "proportion defect" that was really
a station mismatch.

So this reports the cross-section AT STATION 0 -- the Hand bone origin,
which IS the wrist joint -- plus a short sweep either side, so the
equivalent datum exists and the comparison can be made like for like.

It writes one JSON file and touches nothing else. No geometry is
modified, no shape key is set, no blend is saved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.qa import wrist_interface_probe as W   # noqa: E402

#: Stations either side of the joint, in metres. Deliberately narrow:
#: the question is what the ring measures AT the joint, and a wide
#: sweep would invite picking a flattering neighbour.
def _offsets(args):
    lo = float(args.get("lo", -0.012))
    hi = float(args.get("hi", 0.012))
    step = float(args.get("step", 0.002))
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + step * i, 5) for i in range(n)]


OFFSETS_M = [round(-0.012 + 0.002 * i, 4) for i in range(13)]


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main() -> int:
    import bpy

    args = _args()
    subject = Path(args["subject"])
    out_path = Path(args["out"])

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)

    body = bpy.data.objects.get("Beeruz_Body")
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not armatures:
        raise SystemExit("the subject carries no armature")
    bones = W._bone_points(armatures[0])

    # THE SAME FRAME AND THE SAME WELD as wrist_interface_probe, because
    # a station measured in a different frame is not comparable with the
    # one this exists to sit beside. Basis, not base mesh; weld at 1e-6
    # of the bounding diagonal so a UV seam cannot break a contour.
    base_w, basis_w, _gap = W._mesh_frames(body)
    triangles = W._triangles(body)
    points = basis_w if basis_w is not None else base_w
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    epsilon = extent * 1e-6
    inverse, welded_points, _first, _merged = W.weld_indices(points, epsilon)
    welded_tris, _dropped = W.weld_triangles(triangles, inverse)

    report = {
        "schema": "af-wrist-station-zero/1",
        "subject": {"path": subject.as_posix(),
                    "sha256": W.sha256_file(subject)},
        "blender": bpy.app.version_string,
        "frame": "Basis shape key" if basis_w is not None else "base mesh",
        "weld": {"epsilon_m": epsilon,
                 "epsilon_rule": "1e-6 of the mesh's own bounding diagonal",
                 "vertices_after": int(len(welded_points))},
        "what": ("the live cross-section AT the Hand bone origin -- the "
                 "wrist joint -- and a narrow sweep either side."),
        "not_the_same_as": (
            "wrist_interface_probe's forearm_minimum, which lands 58-60 "
            "mm PROXIMAL of this station and answers a different "
            "question: where a replacement meets the ARM."),
        "sides": {},
    }

    for side in ("left", "right"):
        hand = f"{side.capitalize()}Hand"
        lower = f"{side.capitalize()}LowerArm"
        if hand not in bones or lower not in bones:
            report["sides"][side] = {
                "measured": False,
                "why": f"the rig has no {lower}/{hand} pair"}
            continue
        origin = bones[hand]["head"]
        direction = origin - bones[lower]["head"]
        direction = direction / float(np.linalg.norm(direction))
        hand_span = float(np.linalg.norm(
            bones[hand]["tail"] - bones[hand]["head"]))

        stations = []
        for offset in _offsets(args):
            contours = W.section_at(welded_points, welded_tris,
                                    origin + direction * offset, direction)
            rings = sorted(
                ({"perimeter_m": float(c["perimeter_m"]),
                  "area_m2": (None if c.get("area_m2") is None
                              else float(c["area_m2"]))}
                 for c in contours),
                key=lambda r: r["perimeter_m"], reverse=True)
            stations.append({
                "offset_m": offset,
                "contours": len(rings),
                "largest_perimeter_m": rings[0]["perimeter_m"] if rings
                else None,
                "largest_area_m2": rings[0]["area_m2"] if rings else None,
            })
        report["sides"][side] = {
            "measured": True,
            "hand_bone_origin": [float(v) for v in origin],
            "axis_direction": [float(v) for v in direction],
            "hand_bone_span_m": hand_span,
            "at_station_zero": next(
                (s for s in stations if abs(s["offset_m"]) < 1e-9), None),
            "sweep": stations,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    for side, row in report["sides"].items():
        print(f"{side}: {json.dumps(row.get('at_station_zero'))}")
    print("<<<WRIST_STATION_ZERO_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
