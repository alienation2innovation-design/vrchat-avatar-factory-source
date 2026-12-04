"""Blender self-test of the garment thickness / rim instruments on SYNTHETIC garments of known construction.  Prints one JSON line `SELFTEST {...}`.

    blender -b --factory-startup --python blender_scripts/qa/garment_instrument_selftest.py

Cases: a solidified+bevelled cylinder wall of 3.0 mm (must measure ~3 mm, ok, closed, bevel >= 2); the same cylinder unbevelled (rim 1 segment); a single zero-thickness cylinder sheet (must report no wall: ok False, min 0); an OPEN thick wall with its
rim faces deleted (must report boundary edges)."""
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garment_instruments as GI  # noqa: E402


def profile(thick, seg, h=0.06, r=0.05, rc=0.0009):
    """Closed rectangular wall profile in the XZ plane (radial x thickness `thick`, height h); corners rounded with `seg` segments of radius rc (seg 0 = sharp)."""
    corners = [(r + thick, h / 2, 0), (r, h / 2, 90), (r, -h / 2, 180), (r + thick, -h / 2, 270)]
    pts = []
    for ci, (cx, cz, a0) in enumerate(corners):
        if seg == 0:
            pts.append((cx, cz))
            continue
        sx = -1 if cx == r else 1
        sz = -1 if cz < 0 else 1
        ox, oz = cx + (-sx) * rc, cz + (-sz) * rc          # arc centre, inside the corner
        for k in range(seg + 1):
            ang = math.radians((seg - k if ci in (1, 3) else k) * 90.0 / seg)       # the path is counter-clockwise: corners 2 and 4 sweep z-face -> x-face
            ex, ez = (sx, 0), (0, sz)
            # sweep from the x-face direction to the z-face direction
            pts.append((ox + rc * (ex[0] * math.cos(ang) + ez[0] * math.sin(ang)), oz + rc * (ex[1] * math.cos(ang) + ez[1] * math.sin(ang))))
    out = []
    for i, q in enumerate(pts):
        out.append(q)
        w = pts[(i + 1) % len(pts)]
        if math.hypot(w[0] - q[0], w[1] - q[1]) > 0.01:
            for k in range(1, 16):
                out.append((q[0] + (w[0] - q[0]) * k / 16, q[1] + (w[1] - q[1]) * k / 16))
    return out


def tube(name, thick, bevel_segments, open_rim=False):
    me = bpy.data.meshes.new(name)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new()
    if thick > 0:
        pts = profile(thick, bevel_segments)
        vs = [bm.verts.new((x, 0, z)) for x, z in pts]
        es = [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
        if open_rim:
            bm.edges.remove(es[0])          # drop one profile edge: the wall is open along the whole circumference
            es = es[1:]
    else:
        vs = [bm.verts.new((0.05, 0, z)) for z in (-0.02, 0.02)]            # a single sheet
        es = [bm.edges.new(vs)]
    bmesh.ops.spin(bm, geom=list(bm.verts) + list(bm.edges), axis=(0, 0, 1), cent=(0, 0, 0), angle=2 * math.pi, steps=48, use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if thick > 0 and not open_rim:
        # orient so the outer wall faces away from the axis
        f = max(bm.faces, key=lambda f: (f.calc_center_median().xy.length))
        if f.normal.dot(f.calc_center_median().to_2d().to_3d()) < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    return o


def measure(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    seg, mx, bnd = GI.rim_bevel(bm)
    bm.free()
    t = GI.thickness(o.data, o.matrix_world)
    return {**t, "rim_bevel_segments": seg, "boundary_edges": bnd}


res = {}
res["thick_bevelled"] = measure(tube("a", 0.003, 3))
res["thick_unbevelled"] = measure(tube("b", 0.003, 0))
res["zero_thickness"] = measure(tube("c", 0.0, 0))
res["open_rim"] = measure(tube("d", 0.003, 0, open_rim=True))
print("SELFTEST " + json.dumps(res))
