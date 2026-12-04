"""Where would a thumb have to attach, and what shape is it allowed to be?

    blender --background --factory-startup --python thumbsite.py -- \
        --blend <in.blend> --out <site.json>

READ-ONLY. Nothing here writes a .blend.

`thumb/thumbflesh.py` (z12-thumb-solver, read-only, not owned here)
already established the ABSENCE: no vertex within 40 mm of the thumb
axis past 61.6 mm of a 112.0 mm chain. This instrument answers the two
questions that AUTHORING needs and absence does not:

  1  WHERE DOES THE CHAIN LEAVE THE SURFACE? A thumb has to grow out of
     the thenar, not be dropped beside it. The chain root is INSIDE the
     palm, so the attachment site is the point where the axis crosses
     the mesh outward. Measured by ray cast on the evaluated mesh and
     reported with the surface normal there, because a rim whose plane
     disagrees with the chain direction lofts into a kink.

  2  WHAT SIZE IS A DIGIT ON THIS HAND? Not a number this lane invents.
     The Index's own skin, binned along its own chain, is the radius
     profile an accepted digit of this character actually has.

Everything is reported per side, in armature space, in millimetres. A
palm-frame round trip is NOT mirror-safe -- `N = F x S` is a
pseudo-vector and `palm_frame` flips it per side until it points volar,
which gave 42.0371 mm left and 11.0815 mm right for a MIRRORED pair of
points. So nothing here goes through a palm frame.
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


def _stage(msg):                                  # pragma: no cover
    """A killed Blender job writes a ZERO-BYTE stdout log unless every
    marker is flushed, and an elapsed second says WHERE it died."""
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


#: Axial bins for a digit radius profile, as a fraction of chain length.
PROFILE_BINS = 10


def digit_radius_profile(mesh, weights, bones, side, digit,
                         floor=0.05):             # pragma: no cover
    """The radial spread of a digit's OWN skin about its OWN chain.

    Binned along the chain so the result is a taper, not one median.
    Only vertices carrying at least `floor` total weight on that digit
    are counted: a vertex near the Index that belongs to the palm is
    not Index skin.
    """
    d = tp.digit_rest(bones, side, digit)
    root, tip = d.bones[0].head, d.bones[-1].tail
    axis = da.sub(tip, root)
    span = da.length(axis)
    u = da.unit(axis)
    names = {b.name for b in d.bones}
    bins = [[] for _ in range(PROFILE_BINS)]
    n = 0
    for i, v in enumerate(mesh.data.vertices):
        if sum(w for k, w in weights[i].items() if k in names) < floor:
            continue
        p = tuple(v.co)
        dd = da.sub(p, root)
        t = da.dot(dd, u) / span if span else 0.0
        if not (0.0 <= t <= 1.0):
            continue
        r = da.length(da.sub(dd, da.scale(u, da.dot(dd, u)))) * 1000.0
        bins[min(PROFILE_BINS - 1, int(t * PROFILE_BINS))].append(r)
        n += 1
    rows = []
    for k, vals in enumerate(bins):
        vals.sort()
        rows.append({
            "t_lo": round(k / PROFILE_BINS, 3),
            "t_hi": round((k + 1) / PROFILE_BINS, 3),
            "n": len(vals),
            "median_mm": round(vals[len(vals) // 2], 4) if vals else None,
            "p90_mm": (round(vals[int(0.9 * (len(vals) - 1))], 4)
                       if vals else None),
            "max_mm": round(vals[-1], 4) if vals else None,
        })
    return {"digit": "%s%s" % (side, digit),
            "chain_span_mm": round(span * 1e3, 4),
            "skin_vertices": n, "bins": rows}


def chain_facts(bones, side):                     # pragma: no cover
    d = tp.digit_rest(bones, side, "Thumb")
    segs = []
    for b in d.bones:
        segs.append({"bone": b.name,
                     "head": [round(c * 1e3, 4) for c in b.head],
                     "tail": [round(c * 1e3, 4) for c in b.tail],
                     "length_mm": round(da.length(
                         da.sub(b.tail, b.head)) * 1e3, 4)})
    root, tip = d.bones[0].head, d.bones[-1].tail
    return {"segments": segs,
            "root": [round(c * 1e3, 4) for c in root],
            "tip": [round(c * 1e3, 4) for c in tip],
            "span_mm": round(da.length(da.sub(tip, root)) * 1e3, 4),
            "sum_of_segments_mm": round(
                sum(s["length_mm"] for s in segs), 4)}


def exit_hits(bvh, root, u, span):                # pragma: no cover
    """Every crossing of the mesh along the chain axis, from the root.

    A ray from a point inside a closed surface hits the surface it is
    leaving first; the hits after it are whatever else the chain runs
    through. Reported in full because "the thumb bone passes back
    through the palm" and "the thumb bone leaves once" are different
    hands, and the loft site depends on which.
    """
    hits = []
    d = Vector(u)
    t = 0.0
    for _ in range(24):
        origin = Vector(root) + d * (t + 1e-5)
        loc, nrm, idx, dist = bvh.ray_cast(origin, d)
        if loc is None:
            break
        t = (Vector(loc) - Vector(root)).dot(d)
        hits.append({"t_mm": round(t * 1e3, 4),
                     "t_fraction": round(t / span, 5) if span else None,
                     "point": [round(c * 1e3, 4) for c in loc],
                     "normal": [round(c, 6) for c in nrm],
                     "normal_dot_u": round(Vector(nrm).dot(d), 6),
                     "face": idx})
        if t > span:
            break
    return hits


def site(mesh, arm, side, depsgraph):             # pragma: no cover
    bones = arm.data.bones
    weights = tp.vertex_weights(mesh)
    ch = chain_facts(bones, side)
    d = tp.digit_rest(bones, side, "Thumb")
    root, tip = d.bones[0].head, d.bones[-1].tail
    axis = da.sub(tip, root)
    span = da.length(axis)
    u = da.unit(axis)

    ev = mesh.evaluated_get(depsgraph)
    bvh = BVHTree.FromObject(ev, depsgraph)
    hits = exit_hits(bvh, root, u, span)

    # The nearest existing surface to each station, and what owns it.
    near = []
    co = [tuple(v.co) for v in mesh.data.vertices]
    for k in range(0, 21):
        t = k / 20.0
        p = da.add(root, da.scale(u, t * span))
        best, bi = None, None
        for i, q in enumerate(co):
            dd = da.length(da.sub(q, p))
            if best is None or dd < best:
                best, bi = dd, i
        w = weights[bi] if bi is not None else {}
        dom = max(w.items(), key=lambda kv: kv[1])[0] if w else ""
        near.append({"t": round(t, 3),
                     "mm_from_root": round(t * span * 1e3, 3),
                     "nearest_vertex": bi,
                     "distance_mm": round(best * 1e3, 4),
                     "dominant_group": dom})

    return {
        "side": side,
        "chain": ch,
        "axis_unit": [round(c, 6) for c in u],
        "ray_hits_along_chain": hits,
        "nearest_surface_by_station": near,
        "index_profile": digit_radius_profile(
            mesh, weights, bones, side, "Index"),
        "little_profile": digit_radius_profile(
            mesh, weights, bones, side, "Little"),
    }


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
    nblocks = (len(mesh.data.shape_keys.key_blocks)
               if mesh.data.shape_keys else 0)
    _stage("opened: %d verts, %d blocks" % (len(mesh.data.vertices), nblocks))

    rec = {"schema": "af-thumb-site/1", "subject": args.blend,
           "vertices": len(mesh.data.vertices),
           "shape_key_blocks": nblocks,
           "sides": {}}
    for s in ("Left", "Right"):
        _stage("site %s" % s)
        rec["sides"][s] = site(mesh, arm, s, dg)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _stage("THUMB_SITE_OK")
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
