"""What the fingertip actually LOOKS LIKE, before anything is authored.

    blender --background --factory-startup --python handtipprobe.py -- \
        --blend <file.blend> --out tip.json [--band 15.0]

`handsurvey` settled the counts. This settles the SHAPE the counts come
from, because the operator that fixes a 1-vertex fingertip depends on
whether that vertex is a fan apex, a grid corner or a stray.

It reports, per digit per side, over the terminal band:

  * every vertex with its axial station, radius, valence and dominant
    vertex group -- the criterion counts DOMINANT-weight vertices
    (plan §2a), so a cap vertex owned by `{side}Hand` does not count
    however good the topology is;
  * the faces wholly inside the band, by corner count, so a triangle
    fan is visible as triangles;
  * the band's edges split into around-the-digit and along-it, with
    their lengths, which is the pitch the tip criterion is failing on.

Read-only. Exits through `os._exit`.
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
from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")


def probe(mesh, armature, band_mm):               # pragma: no cover
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    weights = hs._weights(mesh)
    dom = [hs._dominant(w) for w in weights]
    adj = hg.adjacency(len(co), [tuple(e.vertices) for e in mesh.data.edges])
    polys = [tuple(p.vertices) for p in mesh.data.polygons]
    vert_faces = [[] for _ in co]
    for fi, p in enumerate(polys):
        for v in p:
            vert_faces[v].append(fi)

    out = {"band_mm": band_mm, "sides": {}}
    for side in SIDES:
        side_rec = {}
        for dname in FINGERS:
            segs = [f"{side}{dname}{j}" for j in JOINTS]
            present = [b for b in segs if b in bones]
            root = tuple(bones[present[0]].head_local)
            tip = tuple(bones[present[-1]].tail_local)
            axis_len_mm = hg.dist(tip, root) * 1000.0
            u = hg.normalized(hg.sub(tip, root))

            t_of = {}
            for i, p in enumerate(co):
                t = hg.dot(hg.sub(p, root), u) * 1000.0
                if t >= axis_len_mm - band_mm:
                    t_of[i] = t
            # keep only what is near this digit's axis, so the palm and
            # the neighbouring finger do not walk into the band
            near = {i: t for i, t in t_of.items()
                    if hg.radial_r(co[i], root, tip) * 1000.0 < 30.0}

            verts = []
            for i, t in sorted(near.items(), key=lambda kv: -kv[1]):
                verts.append({
                    "i": i,
                    "t_mm": round(t, 4),
                    "from_tip_mm": round(axis_len_mm - t, 4),
                    "r_mm": round(hg.radial_r(co[i], root, tip) * 1000.0, 4),
                    "valence": len(adj[i]),
                    "dom": dom[i],
                    "faces": len(vert_faces[i]),
                })
            vset = set(near)
            faces = [p for p in polys if all(v in vset for v in p)]
            corners = {}
            for p in faces:
                corners[len(p)] = corners.get(len(p), 0) + 1

            circ, lon = [], []
            for i in near:
                for j in adj[i]:
                    if j <= i or j not in near:
                        continue
                    d = hg.sub(co[j], co[i])
                    ln = hg.length(d) * 1000.0
                    ax = abs(hg.dot(d, u)) * 1000.0
                    (circ if ax < 0.5 * ln else lon).append(
                        {"a": i, "b": j, "len_mm": round(ln, 4),
                         "axial_mm": round(ax, 4)})

            in_window = [v for v in verts
                         if abs(v["t_mm"] - axis_len_mm)
                         <= hg.TIP_HALF_WINDOW_MM]
            dom_ok = [v for v in in_window
                      if v["dom"] in set(segs)]
            side_rec[dname] = {
                "axis_len_mm": round(axis_len_mm, 4),
                "band_verts": len(verts),
                "faces_inside": len(faces),
                "faces_by_corners": corners,
                "circumferential_edges": len(circ),
                "longitudinal_edges": len(lon),
                "longitudinal_len_median_mm": (
                    round(hg.median([e["len_mm"] for e in lon]), 4)
                    if lon else None),
                "longitudinal_axial_median_mm": (
                    round(hg.median([e["axial_mm"] for e in lon]), 4)
                    if lon else None),
                "circumferential_len_median_mm": (
                    round(hg.median([e["len_mm"] for e in circ]), 4)
                    if circ else None),
                "in_window": len(in_window),
                "in_window_dominant": len(dom_ok),
                "dominant_groups_in_window": sorted(
                    {v["dom"] for v in in_window}),
                "verts": verts[:80],
            }
        out["sides"][side] = side_rec
    return out


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", type=float, default=15.0)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    mesh, _ = hs._resolve("MESH")
    arm, _ = hs._resolve("ARMATURE")
    rec = probe(mesh, arm, args.band)
    rec["subject"] = args.blend
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("HAND_TIP_PROBE_OK")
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
