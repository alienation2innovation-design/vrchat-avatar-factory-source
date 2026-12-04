"""Measuring instruments shared by the garment census and its self-test (run inside Blender; read-only on the mesh they are given).

thickness(): for EVERY polygon, a ray from its centre along the inward normal must meet an OPPOSING wall (hit-face normal opposes the ray start face, dot < -0.5).  A polygon that meets no opposing wall within `reach` is counted in
`no_wall_fraction` (a single sheet, an open shell, a missing inner wall); it never silently falls out of the statistic.  Hits on the polygon's own neighbours do not count (the opposing-normal condition).  min_mm is over polygons that DO have a wall;
`ok` is False whenever any polygon has no wall, so a zero-thickness shell reports min 0.0 and ok False rather than an empty, passing statistic.

rim_bevel(): estimated bevel segments from the dihedral angles along rim edges; open boundaries are reported separately (`boundary_edges`).  A mesh with no crease at all reports 0 segments (not 99)."""
import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def thickness(me, mw, reach=0.05, max_samples=6000, rim_crease_deg=20.0, rim_rings=2):
    """Polygons with an edge creased more than `rim_crease_deg` are RIM polygons (bevel / corner): their hits are measured and reported (`rim_*`) but a miss there is not a missing wall.  Every other polygon is a WALL polygon and must meet an opposing wall."""
    import bmesh
    me.calc_loop_triangles()
    V = [mw @ v.co for v in me.vertices]
    bvh = BVHTree.FromPolygons(V, [tuple(t.vertices) for t in me.loop_triangles])
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    rim = np.array([any(len(e.link_faces) == 2 and math.degrees(e.calc_face_angle(0.0)) > rim_crease_deg for e in f.edges) for f in bm.faces], bool)
    # the zone beside a rim is rim too: an oblique inward ray from there leaves through the rim bevel instead of meeting the opposing wall (2 rings of faces)
    for _ in range(rim_rings):
        vr = {v.index for f, r in zip(bm.faces, rim) if r for v in f.verts}
        rim = np.array([bool(r or any(v.index in vr for v in f.verts)) for f, r in zip(bm.faces, rim)], bool)
    bm.free()
    n3 = mw.to_3x3()
    polys = list(me.polygons)
    step = max(1, len(polys) // max_samples)
    th, nowall, rim_th, rim_miss = [], 0, [], 0
    for i in range(0, len(polys), step):
        p = polys[i]
        c = mw @ p.center
        n = (n3 @ p.normal).normalized()
        o = c - n * 1e-5
        d = -n
        got = None
        for _ in range(4):                      # skip hits on faces that do not oppose (own neighbours / grazing)
            loc, hn, idx, dist = bvh.ray_cast(o, d, reach)
            if loc is None:
                break
            if hn.dot(n) < -0.5:
                got = (loc - c).length
                break
            o = loc + d * 1e-5
        if rim[i]:
            if got is None:
                rim_miss += 1
            else:
                rim_th.append(got * 1000.0)
        elif got is None:
            nowall += 1
        else:
            th.append(got * 1000.0)
    N = len(th) + nowall
    arr = np.array(th) if th else np.zeros(0)
    return {"min_mm": float(arr.min()) if len(arr) else 0.0, "p1_mm": float(np.percentile(arr, 1)) if len(arr) else 0.0, "p5_mm": float(np.percentile(arr, 5)) if len(arr) else 0.0, "mean_mm": float(arr.mean()) if len(arr) else 0.0,
            "samples": len(arr), "no_wall_samples": nowall, "no_wall_fraction": nowall / max(N, 1), "rim_polygons_sampled": len(rim_th) + rim_miss, "rim_min_mm": float(min(rim_th)) if rim_th else None,
            "ok": bool(nowall == 0 and len(arr) > 0)}


def rim_bevel(bm, pct=99.5):
    """Return (estimated bevel segments, rim crease angle, boundary_edges).  The crease angle is the `pct` percentile of the creased edges (> 8 deg): a handful of corner edges where a bevel cannot be completed must not decide the verdict, but a mesh whose rims are really sharp (a large share of the creased
    edges at 90 deg) reports 1.  Segments = round(90 / angle); 0 when the mesh has no crease at all."""
    ang = [math.degrees(e.calc_face_angle(0.0)) for e in bm.edges if len(e.link_faces) == 2]
    ang = [a for a in ang if a > 8.0]
    mx = float(np.percentile(ang, pct)) if ang else 0.0
    seg = int(round(90.0 / mx)) if mx > 1e-6 else 0
    return seg, mx, sum(1 for e in bm.edges if e.is_boundary)
