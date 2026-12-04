"""What is actually AT the place a thumb would have to grow from?

    blender --background --factory-startup --python thumbanchor.py -- \
        --blend <in.blend> --out <anchor.json>

READ-ONLY.

`thumbsite` says the chain axis leaves the mesh about 33 mm along a
112 mm chain and that the nearest surface for most of its embedded run
is dominated by `{side}LittleProximal`. Those two facts together decide
whether a thumb can be lofted at all, and they are not enough on their
own: a rim cut at the exit point either lands on the thenar -- where a
thumb belongs -- or it lands on the base of another digit, where
cutting it would be re-authoring somebody else's lane.

So this reports, for the exit neighbourhood:

  * every digit chain on the hand, so "which digit is the axis beside"
    is answered by distance between axes and not by a vertex group name
  * the 47 thumb-weighted vertices the census counts, with their axial
    station and radius, so the existing nub is described rather than
    assumed away
  * the mesh within a series of radii of the exit point, grouped by
    dominant vertex group, so the cut can be sized against what it
    would actually consume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
except ImportError:                               # pragma: no cover
    bpy = Vector = BVHTree = None

from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402

_T0 = time.time()
DIGITS = ("Thumb", "Index", "Middle", "Little")
RADII_MM = (6.0, 10.0, 14.0, 18.0, 25.0)


def _stage(msg):                                  # pragma: no cover
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


def _seg_distance(p0, p1, q0, q1):
    """Closest distance between two segments, in metres. Plain algebra;
    no mathutils, so the same routine is available to the unit test."""
    u = da.sub(p1, p0)
    v = da.sub(q1, q0)
    w = da.sub(p0, q0)
    a, b, c = da.dot(u, u), da.dot(u, v), da.dot(v, v)
    d, e = da.dot(u, w), da.dot(v, w)
    den = a * c - b * b
    if den < 1e-18:
        s, t = 0.0, (e / c if c > 1e-18 else 0.0)
    else:
        s = max(0.0, min(1.0, (b * e - c * d) / den))
        t = max(0.0, min(1.0, (a * e - b * d) / den))
    p = da.add(p0, da.scale(u, s))
    q = da.add(q0, da.scale(v, t))
    return da.length(da.sub(p, q)), s, t


def anchor(mesh, arm, side, depsgraph):           # pragma: no cover
    bones = arm.data.bones
    weights = tp.vertex_weights(mesh)
    co = [tuple(v.co) for v in mesh.data.vertices]

    chains = {}
    for dg_name in DIGITS:
        d = tp.digit_rest(bones, side, dg_name)
        chains[dg_name] = (d.bones[0].head, d.bones[-1].tail)

    troot, ttip = chains["Thumb"]
    span = da.length(da.sub(ttip, troot))
    u = da.unit(da.sub(ttip, troot))

    axis_pairs = {}
    for dg_name in DIGITS:
        if dg_name == "Thumb":
            continue
        a0, a1 = chains[dg_name]
        dist, s, t = _seg_distance(troot, ttip, a0, a1)
        axis_pairs[dg_name] = {
            "closest_distance_mm": round(dist * 1e3, 4),
            "at_thumb_fraction": round(s, 5),
            "at_other_fraction": round(t, 5),
            "root_to_thumb_root_mm": round(
                da.length(da.sub(a0, troot)) * 1e3, 4),
            "angle_between_axes_deg": round(da.angle_between(
                da.sub(ttip, troot), da.sub(a1, a0)) * 180.0 / 3.141592653589793, 4),
        }

    # -- the existing thumb-weighted nub ------------------------------
    tnames = {"%s%s" % (side, j) for j in
              ("ThumbProximal", "ThumbIntermediate", "ThumbDistal")}
    nub = []
    for i, w in enumerate(weights):
        tw = sum(val for k, val in w.items() if k in tnames)
        if tw < 0.05:
            continue
        d = da.sub(co[i], troot)
        t = da.dot(d, u)
        nub.append({
            "vertex": i,
            "thumb_weight": round(tw, 5),
            "station": round(t / span, 5) if span else None,
            "mm_from_root": round(t * 1e3, 4),
            "radius_mm": round(da.length(
                da.sub(d, da.scale(u, t))) * 1e3, 4),
            "dominant": max(w.items(), key=lambda kv: kv[1])[0],
        })
    nub.sort(key=lambda r: r["mm_from_root"])

    # -- the exit point ------------------------------------------------
    ev = mesh.evaluated_get(depsgraph)
    bvh = BVHTree.FromObject(ev, depsgraph)
    last = None
    t = 0.0
    for _ in range(24):
        loc, nrm, idx, _d = bvh.ray_cast(Vector(troot) + Vector(u) * (t + 1e-5),
                                         Vector(u))
        if loc is None:
            break
        t = (Vector(loc) - Vector(troot)).dot(Vector(u))
        if Vector(nrm).dot(Vector(u)) > 0.0:
            last = (tuple(loc), tuple(nrm), t)
        if t > span:
            break
    exit_rec = None
    if last is not None:
        p, n, t = last
        neigh = []
        for r in RADII_MM:
            grp = {}
            n_in = 0
            for i, q in enumerate(co):
                if da.length(da.sub(q, p)) * 1e3 > r:
                    continue
                n_in += 1
                w = weights[i]
                g = max(w.items(), key=lambda kv: kv[1])[0] if w else ""
                grp[g] = grp.get(g, 0) + 1
            neigh.append({"radius_mm": r, "vertices": n_in,
                          "dominant_groups": dict(
                              sorted(grp.items(), key=lambda kv: -kv[1]))})
        exit_rec = {
            "point": [round(c * 1e3, 4) for c in p],
            "normal": [round(c, 6) for c in n],
            "mm_from_root": round(t * 1e3, 4),
            "station": round(t / span, 5) if span else None,
            "normal_dot_axis": round(da.dot(n, u), 6),
            "remaining_chain_mm": round((span - t) * 1e3, 4),
            "neighbourhood": neigh,
        }

    return {"side": side,
            "thumb_span_mm": round(span * 1e3, 4),
            "axis_unit": [round(c, 6) for c in u],
            "digit_chains": {k: {"root": [round(c * 1e3, 4) for c in v[0]],
                                 "tip": [round(c * 1e3, 4) for c in v[1]]}
                             for k, v in chains.items()},
            "thumb_axis_vs_other_digit_axes": axis_pairs,
            "existing_thumb_weighted_vertices": {
                "n": len(nub),
                "max_station": (max(r["station"] for r in nub)
                                if nub else None),
                "max_mm_from_root": (max(r["mm_from_root"] for r in nub)
                                     if nub else None),
                "rows": nub},
            "exit": exit_rec}


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    _stage("open %s" % args.blend)
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")
    dg = bpy.context.evaluated_depsgraph_get()
    _stage("opened %d verts" % len(mesh.data.vertices))

    rec = {"schema": "af-thumb-anchor/1", "subject": args.blend, "sides": {}}
    for s in ("Left", "Right"):
        _stage("anchor %s" % s)
        rec["sides"][s] = anchor(mesh, arm, s, dg)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _stage("THUMB_ANCHOR_OK")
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
