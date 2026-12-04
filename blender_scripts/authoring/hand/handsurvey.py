"""STEP 0 of the hand plan: read-only measurement, before a vertex moves.

    blender --background --factory-startup --python handsurvey.py -- \
        --blend <file.blend> --out survey.json

Nothing here mutates anything. It answers, on the real mesh, the three
questions `docs/r14/ZYVRAX-HAND-TOPOLOGY-PLAN.md` §7 step 0 says must be
settled first:

  1  A LOOP CENSUS. `digit_joint_loop_density` is UNMEASURED and the
     plan's ring/pitch split (§1a) is DERIVED from a verts-per-mm
     figure under a near-square-quad assumption. `handgeom.ring_census`
     walks the actual edge graph instead.
  2  THE PALM. `palm_verts_selected`, `floor_sweep` and
     `mcp_outer_width_mm` are null or absent in every committed record,
     which is how you can tell the fixed probe never ran.
  3  WHERE THE SHELL ENDS. `DIGIT_STATIONS` stops at `s = 1.00` and no
     record reports a digit's maximum axial projection, so half the
     +/-3.5 mm tip window has never been looked at (§2c).

It also settles two things the plan flagged as unmeasured elsewhere: the
triangle count of the CURRENT build (§11.6 -- every budget in this
repository is against a five-generation-old figure), and the exact
per-digit fingertip counts this lane has to move.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402

JSON_BEGIN = "HAND_SURVEY_JSON_BEGIN"
JSON_END = "HAND_SURVEY_JSON_END"

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
DIGITS = ("Index", "Middle", "Little", "Thumb")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: `limb_shell_probe.PALM_WEIGHT_FLOOR`, quoted not re-chosen.
PALM_WEIGHT_FLOOR = 0.10


def _weights(mesh):                               # pragma: no cover
    names = {g.index: g.name for g in mesh.vertex_groups}
    return [{names[e.group]: e.weight for e in v.groups if e.group in names}
            for v in mesh.data.vertices]


def _dominant(w):
    return max(w.items(), key=lambda kv: kv[1])[0] if w else ""


def _resolve(kind, name=None):                    # pragma: no cover
    if name:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != kind:
            raise SystemExit(f"REFUSED: no {kind} named {name!r}")
        return ob, "explicit"
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise SystemExit(f"REFUSED: no {kind} in this file")
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices)), "largest-mesh"
    if len(found) != 1:
        raise SystemExit(f"REFUSED: {len(found)} armatures; pass --armature")
    return found[0], "sole-armature"


def tri_count(mesh):                              # pragma: no cover
    """Triangles the way an engine counts them: an n-gon is n - 2."""
    return sum(len(p.vertices) - 2 for p in mesh.data.polygons)


def survey(mesh, armature):                       # pragma: no cover
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    weights = _weights(mesh)
    dom = [_dominant(w) for w in weights]

    edges = [tuple(e.vertices) for e in mesh.data.edges]
    adj = hg.adjacency(len(co), edges)

    keys = mesh.data.shape_keys
    blocks = list(keys.key_blocks.keys()) if keys else []

    rec = {
        "schema": "af-hand-survey/1",
        "mesh": {"name": mesh.name,
                 "vertices": len(co),
                 "polygons": len(mesh.data.polygons),
                 "triangles": tri_count(mesh),
                 "edges": len(edges),
                 "uv_layers": [lay.name for lay in mesh.data.uv_layers],
                 "materials": [m.name if m else None
                               for m in mesh.data.materials],
                 "vertex_groups": len(mesh.vertex_groups)},
        "armature": {"name": armature.name, "bones": len(bones)},
        "shape_keys": {"blocks": len(blocks), "names": blocks},
        "tip_half_window_mm": hg.TIP_HALF_WINDOW_MM,
        "min_tip_verts": hg.MIN_TIP_VERTS,
        "sides": {},
    }

    for side in SIDES:
        hand_group = f"{side}Hand"
        side_rec = {"digits": {}}

        palm_idx = [i for i, w in enumerate(weights)
                    if w.get(hand_group, 0.0) >= PALM_WEIGHT_FLOOR]
        side_rec["palm"] = {
            "hand_bone_mm": round(bones[hand_group].length * 1000, 4),
            "verts_at_floor": len(palm_idx),
            "palm_weight_floor": PALM_WEIGHT_FLOOR,
            "verts_by_dominance": sum(1 for d in dom if d == hand_group),
            "floor_sweep": {f"{f:.2f}": sum(
                1 for w in weights if w.get(hand_group, 0.0) >= f)
                for f in (0.0, 0.05, 0.10, 0.20, 0.50)},
        }

        heads = {}
        for d in FINGERS:
            b = f"{side}{d}Proximal"
            if b in bones:
                heads[d] = tuple(bones[b].head_local)
        if "Index" in heads and "Little" in heads:
            side_rec["palm"]["index_little_mcp_spread_mm"] = round(
                hg.dist(heads["Index"], heads["Little"]) * 1000, 4)

        for dname in DIGITS:
            segs = [f"{side}{dname}{j}" for j in JOINTS]
            present = [b for b in segs if b in bones]
            if not present:
                side_rec["digits"][dname] = {"present": False}
                continue
            grp = set(segs)
            idx = [i for i, d in enumerate(dom) if d in grp]
            root = tuple(bones[present[0]].head_local)
            tip = tuple(bones[present[-1]].tail_local)
            axis_len_mm = hg.dist(tip, root) * 1000.0
            if not idx:
                side_rec["digits"][dname] = {
                    "present": True, "bones": present, "shell_verts": 0,
                    "axis_len_mm": round(axis_len_mm, 4)}
                continue

            ts = [hg.axial_t(co[i], root, tip) * 1000.0 for i in idx]
            rs = [hg.radial_r(co[i], root, tip) * 1000.0 for i in idx]
            in_window = [k for k, t in enumerate(ts)
                         if abs(t - axis_len_mm) <= hg.TIP_HALF_WINDOW_MM]

            census = hg.ring_census(idx, co, adj, root, tip)
            rings = census["rings"]
            last_full = None
            for r in rings:
                if r["n"] >= hg.MIN_RING_RESOLUTION and (
                        last_full is None or r["t_mm"] > last_full["t_mm"]):
                    last_full = r
            plan = None
            if last_full is not None:
                cuts, stations, predicted = hg.choose_cuts(
                    last_full["t_mm"], axis_len_mm, last_full["n"])
                plan = {"last_full_ring_t_mm": last_full["t_mm"],
                        "last_full_ring_n": last_full["n"],
                        "band_mm": round(axis_len_mm - last_full["t_mm"], 4),
                        "cuts": cuts,
                        "new_ring_stations_mm": [round(s, 4)
                                                 for s in stations],
                        "predicted_window_verts": predicted}

            side_rec["digits"][dname] = {
                "present": True,
                "bones": present,
                "shell_verts": len(idx),
                "axis_len_mm": round(axis_len_mm, 4),
                "bone_total_mm": round(
                    sum(bones[b].length for b in present) * 1000, 4),
                "axial_min_mm": round(min(ts), 4),
                "axial_max_mm": round(max(ts), 4),
                "verts_past_tail": sum(1 for t in ts if t > axis_len_mm),
                "max_radius_mm": round(max(rs), 4),
                "tip_window_verts": len(in_window),
                "tip_measurable": len(in_window) >= hg.MIN_TIP_VERTS,
                "window_fraction_pct": round(
                    hg.window_fraction(axis_len_mm) * 100.0, 4),
                "ring_census": census,
                "tip_ring_plan": plan,
            }
        rec["sides"][side] = side_rec
    return rec


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--armature", default=None)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    mesh, how_m = _resolve("MESH", args.mesh)
    arm, how_a = _resolve("ARMATURE", args.armature)
    rec = survey(mesh, arm)
    rec["subject"] = {"blend": args.blend,
                      "mesh_resolved_by": how_m,
                      "armature_resolved_by": how_a}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(JSON_BEGIN)
    print(json.dumps({"mesh": rec["mesh"], "shape_keys": rec["shape_keys"]},
                     indent=1, sort_keys=True))
    print(JSON_END)
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
