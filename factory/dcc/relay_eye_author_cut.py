"""Split exterior triangles along open polylines (the mapped boundary of a texture region) - appearance preserved by barycentric attributes.

Every triangle that a path crosses is re-triangulated so that the path becomes a chain of triangle edges; every new vertex lies exactly on an
old edge or inside an old triangle and takes linearly interpolated position / normal / UV, so the surface and its texture are unchanged
(UV mapping is affine inside a triangle).  Nothing outside the crossed triangles changes; the vertex arrays only grow.

Pure numpy, host side, deterministic.
"""
from __future__ import annotations

import numpy as np


SNAP = 0.0   # no snapping of crossings (a snap of 2 um already breaks the opening loop)
MERGE = 5.0e-8   # metres: two vertices inserted on one edge closer than this are one vertex
ON_EDGE = 1.0e-9  # metres: a path vertex this close to a mesh edge / vertex lies ON it


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _seg_intersections(p, q, A, B, eps=1e-12):
    """Proper intersections of segment pq with segments A[i]B[i]: (mask, t along pq, s along AB)."""
    r = q - p
    s = B - A
    den = _cross2(r[None, :], s)
    ok = np.abs(den) > eps
    d = A - p[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross2(d, s) / den
        u = _cross2(d, r[None, :]) / den
    m = ok & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
    return m, t, u


def _ear_clip(poly_xy):
    """Ear clipping of a simple CCW polygon (indices into poly_xy); collinear vertices are kept as triangle vertices."""
    n = len(poly_xy)
    idx = list(range(n))
    tris = []

    def cr(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        best, best_area = None, -1.0
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly_xy[i0], poly_xy[i1], poly_xy[i2]
            area = cr(a, b, c)
            if area <= 1e-15:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = poly_xy[j]
                if cr(a, b, q) > 1e-15 and cr(b, c, q) > 1e-15 and cr(c, a, q) > 1e-15:
                    inside = True
                    break
            if not inside and len(idx) == 4:
                rest = [j for j in idx if j != i1]              # the triangle left after clipping must not be a flat triple of hanging nodes
                if cr(poly_xy[rest[0]], poly_xy[rest[1]], poly_xy[rest[2]]) <= 1e-15:
                    inside = True
            if not inside and area > best_area:
                best, best_area = k, area
        if best is None:
            # only collinear / degenerate ears remain: clip the flattest vertex (keeps every node as a vertex of some triangle)
            areas = [abs(cr(poly_xy[idx[k - 1]], poly_xy[idx[k]], poly_xy[idx[(k + 1) % len(idx)]])) for k in range(len(idx))]
            best = int(np.argmin(areas))
        k = best
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % len(idx)]))
        idx.pop(k)
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def cut_triangles(P, N, UV, tris, xy, paths):
    """Cut `tris` along `paths`.

    P (nv,3), N (nv,3), UV (nv,2) vertex arrays (UV is whatever per-vertex attribute rides on these triangles); tris (m,3); xy (nv,2) the chart
    coordinates of the vertices; paths: list of (K,2) open polylines in chart coordinates.
    Returns dict(P, N, UV, xy, tris, parent, new_vertices, cut_triangles) with the appended vertices and the replaced triangle list (parent =
    index of the original triangle of every new triangle)."""
    P = np.asarray(P, float)
    tris = np.asarray(tris, np.int64)
    m = len(tris)
    # unique edges
    e_all = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e_all, axis=1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    EA, EB = uk[:, 0], uk[:, 1]
    xa, xb = xy[EA], xy[EB]
    newP, newN, newUV, newxy, newparent = [], [], [], [], []
    nv0 = len(P)

    def add_vertex(pos, nrm, uv, pxy, parent=None):
        newparent.append(parent)
        newP.append(pos)
        newN.append(nrm)
        newUV.append(uv)
        newxy.append(pxy)
        return nv0 + len(newP) - 1
    # ---- events along every path
    # event: ('v', xy) path vertex; ('c', edge, t_on_edge, xy)
    crossing_vertex = {}                       # (edge, rounded t) -> vertex id
    edge_cross = {}                            # edge -> list of (t_edge, vertex id)
    pieces = []                                # list of lists of nodes: node = ('c', vid) | ('v', xy)
    elen = np.linalg.norm(xb - xa, axis=1)

    def edge_vertex(e, te):
        """The vertex on edge e at parameter te; one already inserted within MERGE of it (a path vertex and a crossing of the next segment are
        the same point up to rounding) is reused."""
        for te2, vid in edge_cross.get(e, []):
            if abs(te2 - te) * elen[e] <= MERGE:
                return vid
        a, b = int(EA[e]), int(EB[e])
        nrm = N[a] * (1 - te) + N[b] * te
        vid = add_vertex(P[a] * (1 - te) + P[b] * te, nrm / max(np.linalg.norm(nrm), 1e-30), UV[a] * (1 - te) + UV[b] * te, xy[a] * (1 - te) + xy[b] * te, parent=((a, b), (1 - te, te)))
        edge_cross.setdefault(e, []).append((te, vid))
        return vid

    def path_vertex(pt):
        """A path vertex lying ON a mesh vertex or ON a mesh edge becomes that vertex / a vertex inserted on that edge (otherwise the run that
        starts there could not attach to the triangle's boundary cycle)."""
        lo, hi = pt - 2 * ON_EDGE, pt + 2 * ON_EDGE
        cand = np.flatnonzero((np.maximum(xa[:, 0], xb[:, 0]) >= lo[0]) & (np.minimum(xa[:, 0], xb[:, 0]) <= hi[0])
                              & (np.maximum(xa[:, 1], xb[:, 1]) >= lo[1]) & (np.minimum(xa[:, 1], xb[:, 1]) <= hi[1]))
        best = None
        for e in cand:
            d = xb[e] - xa[e]
            L2 = float(d @ d)
            if L2 <= 0:
                continue
            te = float(np.clip(((pt - xa[e]) @ d) / L2, 0.0, 1.0))
            dist = float(np.linalg.norm(xa[e] + te * d - pt))
            if dist <= ON_EDGE and (best is None or dist < best[0]):
                best = (dist, int(e), te)
        if best is None:
            return ("v", pt.copy(), None)
        _, e, te = best
        if te * elen[e] <= ON_EDGE:
            return ("c", int(EA[e]), None)
        if (1 - te) * elen[e] <= ON_EDGE:
            return ("c", int(EB[e]), None)
        return ("c", edge_vertex(e, te), None)
    for path in paths:
        path = np.asarray(path, float)
        seq = []
        for j in range(len(path) - 1):
            p, q = path[j], path[j + 1]
            lo = np.minimum(p, q) - 1e-9
            hi = np.maximum(p, q) + 1e-9
            cand = np.flatnonzero((np.maximum(xa[:, 0], xb[:, 0]) >= lo[0]) & (np.minimum(xa[:, 0], xb[:, 0]) <= hi[0])
                                  & (np.maximum(xa[:, 1], xb[:, 1]) >= lo[1]) & (np.minimum(xa[:, 1], xb[:, 1]) <= hi[1]))
            mk, t, u = _seg_intersections(p, q, xa[cand], xb[cand])
            evs = []
            for ci in np.flatnonzero(mk):
                e = int(cand[ci])
                te = float(u[ci])
                el_e = float(np.linalg.norm(xb[e] - xa[e]))
                if te * el_e < SNAP:                      # a crossing within SNAP of an end vertex passes through that vertex
                    evs.append((float(t[ci]), ("c", int(EA[e]))))
                    continue
                if (1 - te) * el_e < SNAP:
                    evs.append((float(t[ci]), ("c", int(EB[e]))))
                    continue
                evs.append((float(t[ci]), ("c", edge_vertex(e, te))))
            evs.sort(key=lambda z: z[0])
            if j == 0:
                seq.append(path_vertex(p))
            for _, node in evs:
                seq.append(("c", node[1], None))
            seq.append(path_vertex(q))
        pieces.append(seq)
    # ---- assign path pieces (between consecutive events) to triangles
    def vid_xy(vid):
        return (xy[vid] if vid < nv0 else newxy[vid - nv0])

    def tri_contains(t, pt):
        a, b, c = xy[tris[t, 0]], xy[tris[t, 1]], xy[tris[t, 2]]
        d = _cross2(b - a, c - a)
        if abs(d) < 1e-18:
            return False
        w1 = _cross2(pt - a, c - a) / d
        w2 = _cross2(b - a, pt - a) / d
        return min(w1, w2, 1 - w1 - w2) > -1e-9

    bb_lo = np.minimum(np.minimum(xy[tris[:, 0]], xy[tris[:, 1]]), xy[tris[:, 2]])
    bb_hi = np.maximum(np.maximum(xy[tris[:, 0]], xy[tris[:, 1]]), xy[tris[:, 2]])
    tri_nodes = {}                            # triangle -> list of runs: each run list of nodes (('c', vid) | ('v', xy, newvid))
    # for each piece (consecutive pair) find its triangle
    run = None
    cur_t = None
    runs_per_tri = {}
    for seq in pieces:
        run, cur_t = [], None
        for i in range(len(seq) - 1):
            n0, n1 = seq[i], seq[i + 1]
            p0 = vid_xy(n0[1]) if n0[0] == "c" else n0[1]
            p1 = vid_xy(n1[1]) if n1[0] == "c" else n1[1]
            mid = (p0 + p1) / 2
            cand = np.flatnonzero((bb_lo[:, 0] <= mid[0] + 1e-9) & (bb_hi[:, 0] >= mid[0] - 1e-9) & (bb_lo[:, 1] <= mid[1] + 1e-9) & (bb_hi[:, 1] >= mid[1] - 1e-9))
            found = -1
            for t in cand:
                if tri_contains(int(t), mid):
                    found = int(t)
                    break
            if found < 0:                      # over the hole / outside the mesh: the run ends here
                if run and cur_t is not None and len(run) > 1:
                    runs_per_tri.setdefault(cur_t, []).append(run)
                run, cur_t = [], None
                continue
            if cur_t != found:
                if run and cur_t is not None and len(run) > 1:
                    runs_per_tri.setdefault(cur_t, []).append(run)
                run, cur_t = [n0], found
            run.append(n1)
        if run and cur_t is not None and len(run) > 1:
            runs_per_tri.setdefault(cur_t, []).append(run)
    # ---- re-triangulate every affected triangle
    affected = set(runs_per_tri)
    for e, lst in edge_cross.items():
        for t in np.flatnonzero((inv[:m] == e) | (inv[m:2 * m] == e) | (inv[2 * m:] == e)):
            affected.add(int(t))
    out_tris, out_parent = [], []
    for t in range(m):
        if t not in affected:
            out_tris.append(tuple(tris[t]))
            out_parent.append(t)
    interior_vid = {}
    for t in sorted(affected):
        corners = [int(c) for c in tris[t]]
        cxy = np.array([xy[c] for c in corners])
        area2 = _cross2(cxy[1] - cxy[0], cxy[2] - cxy[0])
        flip = area2 < 0
        order = [0, 2, 1] if flip else [0, 1, 2]
        cs = [corners[i] for i in order]
        # boundary cycle with hanging nodes
        cyc = []
        for i in range(3):
            a, b = cs[i], cs[(i + 1) % 3]
            cyc.append(a)
            e = None
            ka, kb = (min(a, b), max(a, b))
            hit = np.flatnonzero((EA == ka) & (EB == kb))
            if len(hit):
                e = int(hit[0])
            if e is not None and e in edge_cross:
                lst = sorted(edge_cross[e])               # by t from EA to EB
                if a != EA[e]:
                    lst = lst[::-1]
                cyc += [v for _, v in lst]
        faces = [cyc]
        runs = runs_per_tri.get(t, [])
        for run in runs:
            nodes = []
            for n in run:
                if n[0] == "c":
                    nodes.append(n[1])
                else:
                    pt = n[1]
                    dc = [float(np.linalg.norm(xy[v] - pt)) for v in corners]
                    if min(dc) < SNAP:                   # a path vertex on a corner of the triangle is that corner
                        nodes.append(corners[int(np.argmin(dc))])
                        continue
                    k = (round(float(pt[0]), 9), round(float(pt[1]), 9))
                    if k not in interior_vid:
                        a, b, c = [xy[v] for v in corners]
                        d = _cross2(b - a, c - a)
                        w1 = _cross2(pt - a, c - a) / d
                        w2 = _cross2(b - a, pt - a) / d
                        w0 = 1 - w1 - w2
                        pos = w0 * P[corners[0]] + w1 * P[corners[1]] + w2 * P[corners[2]]
                        nrm = w0 * N[corners[0]] + w1 * N[corners[1]] + w2 * N[corners[2]]
                        nrm = nrm / max(np.linalg.norm(nrm), 1e-30)
                        uv = w0 * UV[corners[0]] + w1 * UV[corners[1]] + w2 * UV[corners[2]]
                        interior_vid[k] = add_vertex(pos, nrm, uv, pt.copy(), parent=(tuple(corners), (w0, w1, w2)))
                    nodes.append(interior_vid[k])
            nodes = [v for i, v in enumerate(nodes) if i == 0 or v != nodes[i - 1]]      # merged vertices repeat
            # the run must start and end on the boundary cycle
            if nodes[0] == nodes[-1] or len(nodes) < 2:
                continue
            for fi, f in enumerate(faces):
                if nodes[0] in f and nodes[-1] in f:
                    i, j = f.index(nodes[0]), f.index(nodes[-1])
                    # face A: f[i..j] then the path reversed; face B: f[j..i] then the path forward
                    def seg(f, i, j):
                        out = [f[i]]
                        while f[i] != f[j]:
                            i = (i + 1) % len(f)
                            out.append(f[i])
                        return out
                    s1 = seg(f, i, j)                      # i -> j along the face
                    s2 = seg(f, j, i)                      # j -> i along the face
                    fa = s1[:-1] + nodes[::-1][:-1]        # s1 ends at j; path reversed goes j -> i
                    fb = s2[:-1] + nodes[:-1]              # s2 ends at i; path forward goes i -> j
                    faces[fi:fi + 1] = [fa, fb]
                    break
        for f in faces:
            if len(f) < 3:
                continue
            pxy = np.array([vid_xy(v) for v in f])
            a2 = 0.5 * np.sum(pxy[:, 0] * np.roll(pxy[:, 1], -1) - np.roll(pxy[:, 0], -1) * pxy[:, 1])
            ff, pp = (f, pxy) if a2 >= 0 else (f[::-1], pxy[::-1])
            if abs(a2) < 1e-18 and len(f) > 3:
                continue
            for i0, i1, i2 in _ear_clip(pp):
                tr = (ff[i0], ff[i1], ff[i2])
                out_tris.append(tr[::-1] if flip else tr)
                out_parent.append(t)
    return dict(P=np.vstack([P, np.array(newP)]) if newP else P, N=np.vstack([N, np.array(newN)]) if newN else np.asarray(N),
                UV=np.vstack([UV, np.array(newUV)]) if newUV else np.asarray(UV), xy=np.vstack([xy, np.array(newxy)]) if newxy else xy,
                tris=np.array(out_tris, np.int64), parent=np.array(out_parent, np.int64), new_vertices=len(newP), cut_triangles=len(affected), vertex_parents=newparent)
