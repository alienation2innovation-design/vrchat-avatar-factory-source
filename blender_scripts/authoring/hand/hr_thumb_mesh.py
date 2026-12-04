"""Does the Left ThumbProximal bone follow the Left thumb MESH? (READ ONLY)

Stage args: --blend <path> --out <json> [--avatar lord-z]

The gate `thumb_opposition` reads a BONE direction (ThumbProximal) against
a palm normal derived from bones. A bone can read 27 degrees while the
mesh it drives sits at 31 (a misplaced bone: a rig fix), or the bone can
follow the mesh faithfully (the mesh IS the 27-degree thumb: a sculpt
question). This stage measures the mesh side of that, per hand:

  * vertices dominated by ThumbProximal: centroid and principal axis
    (PCA), its angle to the bone direction, and its angle out of the
    palm plane (same N as the gate);
  * the same for ThumbIntermediate / ThumbDistal chains;
  * mirror comparison: Right thumb vertices reflected about X against
    Left thumb vertices (centroid and axis differences).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402


def pca(points):
    n = len(points)
    c = [sum(p[i] for p in points) / n for i in range(3)]
    cov = [[sum((p[i] - c[i]) * (p[j] - c[j]) for p in points) / n
            for j in range(3)] for i in range(3)]
    # power iteration for the dominant axis
    v = [1.0, 0.3, 0.2]
    for _ in range(200):
        w = [sum(cov[i][j] * v[j] for j in range(3)) for i in range(3)]
        norm = math.sqrt(sum(x * x for x in w)) or 1.0
        v = [x / norm for x in w]
    return c, v


def centreline(points, head, tail, bins=6, radius=0.022):
    """Centroids of the mesh in slices ALONG the bone segment, then a
    least-squares line through them. Only vertices within `radius` of the
    segment's axis and projecting onto it between -0.15 and 1.15 of its
    length count. Returns (direction, centroids, used) or None."""
    d = [tail[i] - head[i] for i in range(3)]
    length = math.sqrt(sum(x * x for x in d))
    u = [x / length for x in d]
    slices = [[] for _ in range(bins)]
    used = 0
    for p in points:
        r = [p[i] - head[i] for i in range(3)]
        t = sum(r[i] * u[i] for i in range(3)) / length
        perp = [r[i] - t * length * u[i] for i in range(3)]
        if math.sqrt(sum(x * x for x in perp)) > radius:
            continue
        if not -0.15 <= t <= 1.15:
            continue
        k = min(bins - 1, int((t + 0.15) / 1.3 * bins))
        slices[k].append(p)
        used += 1
    cents = [[sum(q[i] for q in sl) / len(sl) for i in range(3)]
             for sl in slices if len(sl) >= 3]
    if len(cents) < 3:
        return None
    c, v = pca(cents)
    if sum(v[i] * u[i] for i in range(3)) < 0:
        v = [-x for x in v]
    return v, cents, used


def angle(a, b):
    d = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    res, clouds = {}, {}
    for side in anatomy.sides:
        bones = records(armature, side)
        frame = hand_mod.palm_frame(bones)
        n = frame["N"]
        out = {}
        for joint in anatomy.joints("Thumb"):
            name = anatomy.bone(side, "Thumb", joint)
            pts = [tuple(skin.rest[i]) for i in skin.hand_vertices
                   if skin.influences[i][0][0] == name]
            if len(pts) < 6:
                out[joint] = {"vertices": len(pts)}
                continue
            c, v = pca(pts)
            bd = bones[name.replace(side, "", 1)]["direction"]
            out[joint] = {
                "vertices": len(pts),
                "centroid_mm": [round(x * 1000, 2) for x in c],
                "mesh_axis": [round(x, 4) for x in v],
                "bone_dir": [round(x, 4) for x in bd],
                "mesh_axis_vs_bone_deg": round(angle(v, bd), 3),
                "mesh_axis_out_of_palm_deg": round(math.degrees(math.asin(
                    min(1.0, abs(sum(x * y for x, y in zip(v, n)))))), 3),
                "bone_out_of_palm_deg": round(math.degrees(math.asin(
                    min(1.0, abs(sum(x * y for x, y in zip(bd, n)))))), 3)}
            clouds[(side, joint)] = (c, v)
            if joint == "Proximal":
                bone = armature.data.bones[name]
                cl = centreline(
                    [tuple(skin.rest[i]) for i in skin.hand_vertices
                     if skin.labels[i] == (side, "Thumb")],
                    list(bone.head_local), list(bone.tail_local))
                if cl:
                    v2, cents, used = cl
                    out[joint]["centreline"] = {
                        "dir": [round(x, 4) for x in v2],
                        "vs_bone_deg": round(angle(v2, bd), 3),
                        "out_of_palm_deg": round(math.degrees(math.asin(
                            min(1.0, abs(sum(x * y for x, y in
                                             zip(v2, n)))))), 3),
                        "vertices_used": used,
                        "slice_centroids_mm": [
                            [round(x * 1000, 1) for x in c3]
                            for c3 in cents]}
        res[side] = out
    mirror = {}
    for joint in anatomy.joints("Thumb"):
        l, r = clouds.get(("Left", joint)), clouds.get(("Right", joint))
        if l and r:
            rc = [-r[0][0], r[0][1], r[0][2]]
            rv = [-r[1][0], r[1][1], r[1][2]]
            mirror[joint] = {
                "centroid_gap_mm": round(math.dist(l[0], rc) * 1000, 2),
                "axis_gap_deg": round(angle(l[1], rv), 3)}
    res["mirror_left_vs_reflected_right"] = mirror
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True)
                           + "\n", encoding="utf-8")
    print("<<<THUMBMESH>>>" + json.dumps(res) + "<<<END>>>")


if __name__ == "__main__":
    main()
