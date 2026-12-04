"""READ-ONLY measurement of the approved Meshy cuff sheets, each side independently (no mirroring, nothing authored).

    blender -b <arm-source.blend> --python blender_scripts/qa/lordz_cuff_source_measure.py -- <out prefix>

Per side `MeshyCuff_<Left|Right>` writes `<prefix>-<side>.npz`: the centreline (distal -> proximal loop centres, refined per station), and the OUTERMOST surface radius `R[phi, t]` of the sheet on a 256-azimuth x 0.5 mm grid, the hit's axial coordinate and the sheet's own normal tilt.  The host analysis (tools/lordz_cuff_features.py) turns that into the feature list of the design card.  Read-only: the source blend is never saved."""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = sys.argv[sys.argv.index("--") + 1]
NPHI, DT = 256, 0.0005
for side in ("Left", "Right"):
    o = bpy.data.objects["MeshyCuff_" + side]
    me = o.data
    me.calc_loop_triangles()
    V = np.array([tuple(o.matrix_world @ v.co) for v in me.vertices])
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    bvh = BVHTree.FromPolygons([Vector(tuple(p)) for p in V], tris)
    bm = bmesh.new()
    bm.from_mesh(me)
    adj = {}
    for e in bm.edges:
        if len(e.link_faces) == 1:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    seen, loops = set(), []
    for s0 in adj:
        if s0 in seen:
            continue
        comp, st = [s0], [s0]
        seen.add(s0)
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)
                    comp.append(y)
        loops.append(V[comp].mean(0))
    bm.free()
    loops.sort(key=lambda p: p[2])
    c_dist, c_prox = loops[0], loops[1]
    axis = c_prox - c_dist
    L = float(np.linalg.norm(axis))
    axis /= L
    u0 = np.cross(axis, [0, 1, 0])
    u0 /= np.linalg.norm(u0)
    u1 = np.cross(axis, u0)
    tS = (V - c_dist) @ axis
    rad = (V - c_dist) - np.outer(tS, axis)

    def centre_at(t, win=0.003):
        m = np.abs(tS - t) <= win
        if m.sum() < 20:
            return None
        q = np.stack([rad[m] @ u0, rad[m] @ u1], 1)
        lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
        mid = 0.5 * (lo + hi)
        return c_dist + axis * t + u0 * mid[0] + u1 * mid[1]
    ts = np.arange(-0.010, L + 0.010, DT)
    cs = [centre_at(t) for t in ts]
    ok = np.array([c is not None for c in cs])
    C = np.array([c if c is not None else (0, 0, 0) for c in cs])
    for k in range(3):
        C[:, k] = np.interp(ts, ts[ok], C[ok, k])
        C[:, k] = np.convolve(np.pad(C[:, k], 16, mode="edge"), np.ones(33) / 33, mode="valid")
    phis = (np.arange(NPHI) + 0.5) * 2 * math.pi / NPHI
    R = np.full((NPHI, len(ts)), np.nan)
    HT = np.full_like(R, np.nan)
    TILT = np.full_like(R, np.nan)
    for j, t in enumerate(ts):
        for i, ph in enumerate(phis):
            d = Vector(math.cos(ph) * u0 + math.sin(ph) * u1)
            org = Vector(C[j])
            cur, best = org, None
            for _ in range(8):
                loc, nor, idx, dist = bvh.ray_cast(cur, d, 0.12)
                if loc is None:
                    break
                best = (loc, nor)
                cur = loc + d * 1e-5
            if best is not None:
                R[i, j] = (best[0] - org).length
                HT[i, j] = float((np.array(tuple(best[0])) - c_dist) @ axis)
                TILT[i, j] = float(abs(best[1].dot(d)))
    np.savez_compressed(f"{OUT}-{side}.npz", R=R, hit_t=HT, tilt=TILT, ts=ts, phis=phis, centres=C, axis=axis, c_dist=c_dist, c_prox=c_prox, u0=u0, u1=u1, length=L)
    print("measured", side, "length mm", round(L * 1000, 1), "axis", np.round(axis, 3).tolist())
