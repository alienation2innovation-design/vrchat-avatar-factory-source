"""The strengthened freeze for a candidate that ADDED topology.

    blender --background --factory-startup --python handverify.py -- \
        --before <base.blend> --after <candidate.blend> \
        --author <author-h1.json> --out verify.json

WHY THIS EXISTS RATHER THAN `region_freeze.py`.

`region_freeze` pairs vertices BY INDEX and, when the counts differ,
records `{"error": "vertex count changed N -> M"}` for that object and
compares nothing. That is the right refusal -- an index pairing across
a changed topology would be nonsense -- but it means the standard
instrument **cannot verify any candidate that adds a vertex**, and this
lane's own brief says it will have to add vertices, "because a
one-vertex fingertip cannot be fixed by moving vertices". So the
freeze had to be re-derived for the additive case rather than relaxed:

  * the shared `region_freeze.py` is NOT modified, NOT relaxed and NOT
    worked around. It is run as well, and its refusal is quoted;
  * the pairing here is explicit. The author records exactly which
    vertex ids it touched; every OTHER index below the base count must
    be bit-identical, and every index at or above it must be new;
  * "unmoved" is asserted against 0.01 mm, `region_freeze.MOVE_EPS_MM`,
    on the same coordinates, so the two instruments answer the same
    question where they overlap.

It also measures the thing the lane exists for, with the CONTRACT'S own
selector -- dominant weight on one of the digit's three bones, within
+/-3.5 mm of `s = 1.00` -- so the before/after numbers are the
criterion's numbers and not a friendlier restatement of them.

A DISPLACEMENT FIELD IS NOT THE ONLY WAY TO TURN A NORMAL. `z10-arm-author`
turned 56/69/74 shading normals at 0.000 mm displacement by grading a
field across a region boundary. Adding faces at a rim turns the rim's
normals too, at 0.000 mm displacement, for the same reason: a vertex
normal is the average of its faces. That count is reported here rather
than discovered later, and it is reported SPLIT into rim vertices,
where it is expected, and everything else, where it is not.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import json
import math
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
from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: `region_freeze.MOVE_EPS_MM`, quoted so the two instruments answer
#: the same question where they overlap.
MOVE_EPS_MM = 0.01

#: A shading normal that turns by more than this is reported. 1 degree
#: is what `verify_freeze` uses for the same purpose elsewhere in this
#: campaign; it is a reporting threshold, never a pass/fail.
NORMAL_TURN_DEG = 1.0


def _read(path):                                  # pragma: no cover
    bpy.ops.wm.open_mainfile(filepath=path)
    ob = hs._resolve("MESH")[0]
    arm = hs._resolve("ARMATURE")[0]
    me = ob.data
    keys = me.shape_keys
    rec = {
        "path": path,
        "mesh": ob.name,
        "vertices": len(me.vertices),
        "polygons": len(me.polygons),
        "triangles": hs.tri_count(ob),
        "co": [tuple(v.co) for v in me.vertices],
        "normals": [tuple(v.normal) for v in me.vertices],
        "shape_blocks": list(keys.key_blocks.keys()) if keys else [],
        "basis": ([tuple(d.co) for d in keys.key_blocks[0].data]
                  if keys else []),
        "weights": hs._weights(ob),
        "objects": {o.name: len(o.data.vertices)
                    for o in bpy.data.objects if o.type == "MESH"},
        "bones": {b.name: (tuple(b.head_local), tuple(b.tail_local))
                  for b in arm.data.bones},
    }
    # a loose vertex is one on no polygon: exactly what a cut that
    # freed more vertices than its dome could re-use would leave
    used = set()
    for p in me.polygons:
        used.update(p.vertices)
    rec["loose_vertices"] = len(me.vertices) - len(used)
    non_manifold = 0
    counts = {}
    for e in me.edges:
        counts[tuple(sorted(e.vertices))] = 0
    for p in me.polygons:
        vs = list(p.vertices)
        for k in range(len(vs)):
            key = tuple(sorted((vs[k], vs[(k + 1) % len(vs)])))
            if key in counts:
                counts[key] += 1
    for key, n in counts.items():
        if n != 2:
            non_manifold += 1
    rec["non_manifold_edges"] = non_manifold
    return rec


def tip_counts(rec):                              # pragma: no cover
    """The fingertip criterion, computed exactly as the contract's
    producer computes it: DOMINANT weight on one of the digit's three
    bones, within +/-3.5 mm of the Distal tail plane."""
    out = {}
    dom = [hs._dominant(w) for w in rec["weights"]]
    for side in SIDES:
        for dname in FINGERS:
            segs = [f"{side}{dname}{j}" for j in JOINTS]
            present = [b for b in segs if b in rec["bones"]]
            if not present:
                continue
            root = rec["bones"][present[0]][0]
            tip = rec["bones"][present[-1]][1]
            axis_len_mm = hg.dist(tip, root) * 1000.0
            grp = set(segs)
            idx = [i for i, d in enumerate(dom) if d in grp]
            ts = [hg.axial_t(rec["co"][i], root, tip) * 1000.0 for i in idx]
            inside = [i for k, i in enumerate(idx)
                      if abs(ts[k] - axis_len_mm) <= hg.TIP_HALF_WINDOW_MM]
            out[f"{side}{dname}"] = {
                "shell_verts": len(idx),
                "axis_len_mm": round(axis_len_mm, 4),
                "tip_window_verts": len(inside),
                "measurable": len(inside) >= hg.MIN_TIP_VERTS,
                "axial_max_mm": round(max(ts), 4) if ts else None,
                "dominant_groups_in_window": sorted(
                    {dom[i] for i in inside}),
            }
    return out


def tip_profiles(rec, band_mm=16.0, bin_mm=1.0):   # pragma: no cover
    """The last `band_mm` of each finger as a binned p90 radius profile.

    THIS IS THE SILHOUETTE COMPARISON, as a number. The lane rebuilds
    six fingertips and the one thing a rebuild can quietly do is change
    the character's shape while satisfying the criterion it was aimed
    at. Sampled in 1 mm bins against the same nearest-rank p90 every
    committed digit radius in this campaign uses, so before and after
    are the same measurement.
    """
    out = {}
    dom = [hs._dominant(w) for w in rec["weights"]]
    for side in SIDES:
        for dname in FINGERS:
            segs = [f"{side}{dname}{j}" for j in JOINTS]
            if not all(b in rec["bones"] for b in segs[:1]):
                continue
            present = [b for b in segs if b in rec["bones"]]
            root = rec["bones"][present[0]][0]
            tip = rec["bones"][present[-1]][1]
            axis_len_mm = hg.dist(tip, root) * 1000.0
            grp = set(segs)
            scatter = []
            for i, d in enumerate(dom):
                if d not in grp:
                    continue
                x = axis_len_mm - hg.axial_t(rec["co"][i], root, tip) * 1000.0
                if -2.0 <= x <= band_mm:
                    scatter.append(
                        (x, hg.radial_r(rec["co"][i], root, tip) * 1000.0))
            bins = {}
            for x, r in scatter:
                bins.setdefault(int(x // bin_mm), []).append(r)
            prof = {}
            for k in sorted(bins):
                rows = sorted(bins[k])
                prof[f"{k * bin_mm:.1f}"] = {
                    "n": len(rows),
                    "p90_mm": round(rows[min(len(rows) - 1,
                                             int(0.9 * len(rows)))], 4),
                    "max_mm": round(rows[-1], 4)}
            out[f"{side}{dname}"] = {"samples": len(scatter), "bins": prof}
    return out


def profile_delta(before, after):                 # pragma: no cover
    """Where the two profiles overlap, how far apart are they?

    Only bins BOTH sides populate are compared -- a bin the base did
    not sample at all is not a shape change, it is the sampling defect
    this lane exists to fix, and folding the two together would hide
    both.
    """
    out = {}
    for name, b in before.items():
        a = after.get(name)
        if a is None:
            continue
        rows = []
        for key, bv in b["bins"].items():
            av = a["bins"].get(key)
            if av is None:
                continue
            rows.append((key, round(av["p90_mm"] - bv["p90_mm"], 4)))
        worst = max((abs(d) for _, d in rows), default=None)
        out[name] = {
            "bins_compared": len(rows),
            "worst_abs_delta_mm": worst,
            "mean_delta_mm": (round(sum(d for _, d in rows) / len(rows), 4)
                              if rows else None),
            "per_bin_mm": dict(rows),
            "bins_only_after": sorted(set(a["bins"]) - set(b["bins"])),
        }
    return out


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    author = json.loads(Path(args.author).read_text(encoding="utf-8"))
    authored = set()
    rim_ids = set()
    for name, d in author["digits"].items():
        if d.get("present") is False:
            continue
        authored.update(d["authored_vertex_ids"])
        authored.update(d["region_vertex_indices"])
        rim_ids.update(d.get("rim_vertex_ids", ()))

    before = _read(args.before)
    after = _read(args.after)
    n_base = before["vertices"]

    frozen_moved = []
    worst = 0.0
    for i in range(n_base):
        if i in authored:
            continue
        d = hg.dist(before["co"][i], after["co"][i]) * 1000.0
        if d > MOVE_EPS_MM:
            frozen_moved.append((i, round(d, 6)))
        worst = max(worst, d)

    # normals: expected to turn at the rim of every rebuilt patch,
    # because a vertex normal averages its faces and the faces changed
    turned_rim, turned_other = [], []
    for i in range(n_base):
        if i in authored:
            continue
        a, b = before["normals"][i], after["normals"][i]
        na, nb = hg.length(a), hg.length(b)
        if na == 0.0 or nb == 0.0:
            continue
        c = max(-1.0, min(1.0, hg.dot(a, b) / (na * nb)))
        deg = math.degrees(math.acos(c))
        if deg > NORMAL_TURN_DEG:
            (turned_rim if i in rim_ids else turned_other).append(
                (i, round(deg, 4)))

    basis_dev = 0.0
    basis_n = 0
    for i in range(after["vertices"]):
        d = hg.dist(after["co"][i], after["basis"][i]) * 1000.0
        if d > 1e-6:
            basis_n += 1
        basis_dev = max(basis_dev, d)

    by_group = {}
    dom_after = [hs._dominant(w) for w in after["weights"]]
    for i in range(n_base, after["vertices"]):
        g = dom_after[i]
        by_group[g] = by_group.get(g, 0) + 1

    report = {
        "schema": "af-hand-verify/1",
        "before": args.before,
        "after": args.after,
        "move_threshold_mm": MOVE_EPS_MM,
        "vertices": {"before": n_base, "after": after["vertices"],
                     "added": after["vertices"] - n_base},
        "triangles": {"before": before["triangles"],
                      "after": after["triangles"],
                      "added": after["triangles"] - before["triangles"]},
        "polygons": {"before": before["polygons"],
                     "after": after["polygons"]},
        "objects": {"before": before["objects"], "after": after["objects"]},
        "authored_vertex_count": len(authored),
        "FROZEN_VERTICES_THAT_MOVED": len(frozen_moved),
        "worst_frozen_move_mm": round(worst, 6),
        "frozen_moved_sample": frozen_moved[:20],
        "normals_turned_at_a_rebuilt_rim": len(turned_rim),
        "normals_turned_elsewhere": len(turned_other),
        "normals_turned_elsewhere_sample": turned_other[:20],
        "normal_turn_threshold_deg": NORMAL_TURN_DEG,
        "shape_key_blocks": {"before": len(before["shape_blocks"]),
                             "after": len(after["shape_blocks"])},
        "shape_key_names_identical": (before["shape_blocks"]
                                      == after["shape_blocks"]),
        "base_mesh_vs_basis": {"vertices_differing": basis_n,
                               "worst_mm": round(basis_dev, 6)},
        "new_vertices_by_dominant_group": by_group,
        "loose_vertices": {"before": before["loose_vertices"],
                           "after": after["loose_vertices"]},
        "non_manifold_edges": {"before": before["non_manifold_edges"],
                               "after": after["non_manifold_edges"]},
        "skeleton_identical": before["bones"] == after["bones"],
        "tip_criterion": {"before": tip_counts(before),
                          "after": tip_counts(after)},
        "tip_profile": {"before": tip_profiles(before),
                        "after": tip_profiles(after)},
    }
    report["tip_profile_delta"] = profile_delta(
        report["tip_profile"]["before"], report["tip_profile"]["after"])
    report["worst_silhouette_delta_mm"] = max(
        (d["worst_abs_delta_mm"] or 0.0)
        for d in report["tip_profile_delta"].values())
    verdicts = {
        "frozen_geometry": "PASS" if not frozen_moved else "FAIL",
        "shape_key_blocks": ("PASS" if report["shape_key_names_identical"]
                             and len(after["shape_blocks"]) == 62 else "FAIL"),
        "base_mesh_is_basis": "PASS" if basis_n == 0 else "FAIL",
        "no_loose_vertices": ("PASS" if after["loose_vertices"] == 0
                              else "FAIL"),
        "manifold_not_worsened": (
            "PASS" if after["non_manifold_edges"]
            <= before["non_manifold_edges"] else "FAIL"),
        "skeleton_untouched": "PASS" if report["skeleton_identical"] else "FAIL",
        "every_fingertip_measurable": (
            "PASS" if all(d["measurable"]
                          for d in report["tip_criterion"]["after"].values())
            else "FAIL"),
        "normals_turned_only_at_a_rim": (
            "PASS" if not turned_other else "FAIL"),
    }
    report["verdicts"] = verdicts
    report["VERDICT"] = ("PASS" if all(v == "PASS" for v in verdicts.values())
                         else "FAIL")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("HAND_VERIFY", report["VERDICT"])
    for k, v in verdicts.items():
        print(f"  {v:4s} {k}")
    # The exit code says the probe ran, never what the verdict was --
    # `region_freeze.py` documents exactly this and it is inherited.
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
