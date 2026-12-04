"""SOURCE_SURFACE_RETOPOLOGY of the torso's EXPOSED skin (Chronicle lord-z seq 47; CHRONICLE RESTORE directive 2026-10-15, section 3).

The exposed-skin faces of the bound Meshy master are EXTRACTED (the existing colour/erosion mask, plus the declared geometric central strip), welded, cleaned, collapse-DECIMATED to the allocation floor with no subdivision, and SHRINKWRAPPED back onto the extracted source surface, so
every vertex of the derived mesh is pinned to the source.  The receipt records the source sha256, the mask definition, the kept source face ids (and their hash), and the per-vertex correspondence to the source with the declared tolerance - and the
run FAILS when the tolerance is not met (it is never widened).  Skin under garments is not derived: it is authored (AUTHORED_UNDER_GARMENT, see c5_torso.authored_zones) and stitched to the derived region.

Nothing here uses the template body for exposed skin.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

DECLARATION = "SOURCE_SURFACE_RETOPOLOGY"
METHOD_DECLARATION = "no subdivision; collapse decimation to the allocation floor, shrinkwrap"


def weld(V, F, tol=1e-5):
    """Merge vertices that share a position (glTF duplicates every UV/normal seam, and the master has a seam at x = 0); drop faces that collapse.  Returns (V2, F2, face_keep) - face_keep indexes the input faces."""
    key = np.round(np.asarray(V, float) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    F2 = inv.ravel()[F]
    keep = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0])
    used = np.unique(F2[keep])
    remap = -np.ones(len(first), np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V)[first][used], remap[F2[keep]], np.where(keep)[0]


def edge_face_table(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    return key, fid


def components(F):
    key, fid = edge_face_table(F)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], fid[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    a, b = fs[:-1][same], fs[1:][same]
    A = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(F), len(F)))
    nc, lab = connected_components(A + A.T, directed=False)
    return nc, lab


def make_manifold(F, max_iter=50):
    """Remove faces until every edge has <= 2 faces and every boundary vertex has exactly one outgoing boundary edge (no bow-ties): the extracted region must be a clean surface to be decimated and stitched."""
    F = F.copy()
    for _ in range(max_iter):
        key, fid = edge_face_table(F)
        uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bad_f = set(fid[cnt[inv.ravel()] > 2])
        # boundary vertex fan check: a vertex whose incident faces form more than one fan is a bow-tie
        order = np.lexsort((key[:, 1], key[:, 0]))
        nb = {}
        Fl = F.tolist()
        vf = {}
        for i, f in enumerate(Fl):
            for v in f:
                vf.setdefault(v, []).append(i)
        edge_faces = {}
        for i, f in enumerate(Fl):
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edge_faces.setdefault((min(a, b), max(a, b)), []).append(i)
        for v, fl in vf.items():
            if len(fl) < 2:
                continue
            seen, comp = set(), 0
            for s in fl:
                if s in seen:
                    continue
                comp += 1
                stack = [s]
                while stack:
                    x = stack.pop()
                    if x in seen:
                        continue
                    seen.add(x)
                    fx = Fl[x]
                    for a, b in ((fx[0], fx[1]), (fx[1], fx[2]), (fx[2], fx[0])):
                        if v in (a, b):
                            for y in edge_faces[(min(a, b), max(a, b))]:
                                if y != x and y not in seen and v in Fl[y]:
                                    stack.append(y)
            if comp > 1:
                # keep the largest fan, drop the others
                fans = []
                seen2 = set()
                for s in fl:
                    if s in seen2:
                        continue
                    grp, stack = [], [s]
                    while stack:
                        x = stack.pop()
                        if x in seen2:
                            continue
                        seen2.add(x)
                        grp.append(x)
                        fx = Fl[x]
                        for a, b in ((fx[0], fx[1]), (fx[1], fx[2]), (fx[2], fx[0])):
                            if v in (a, b):
                                for y in edge_faces[(min(a, b), max(a, b))]:
                                    if y != x and y not in seen2 and v in Fl[y]:
                                        stack.append(y)
                    fans.append(grp)
                fans.sort(key=len, reverse=True)
                for g in fans[1:]:
                    bad_f.update(g)
        if not bad_f:
            return F
        keep = np.ones(len(F), bool)
        keep[list(bad_f)] = False
        F = F[keep]
    raise RuntimeError("could not make the extracted region manifold")


def compact(V, F):
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], used




def boundary_loops_tri(F):
    """Directed boundary loops of a triangle mesh (follows the face edge direction), as lists of vertex ids."""
    cnt = {}
    for a, b, c in F.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            cnt[(u, v)] = cnt.get((u, v), 0) + 1
    nxt = {}
    for (u, v) in cnt:
        if (v, u) not in cnt:
            nxt.setdefault(u, []).append(v)
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, cur = [s], s
        seen.add(s)
        while True:
            n = [x for x in nxt.get(cur, []) if x not in seen]
            if not n:
                break
            cur = n[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    return loops


def hash_ids(ids):
    return hashlib.sha256(np.asarray(sorted(int(i) for i in ids), np.int64).tobytes()).hexdigest()


def simplify_loop(P, tol):
    """Douglas-Peucker on a CLOSED polyline (3D): returns the indices of the surviving vertices (rim simplification before any lock, seq 51).  Anchors: the vertex farthest from vertex 0, and vertex 0."""
    n = len(P)
    if n <= 4:
        return list(range(n))
    a = 0
    b = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))

    def dp(i, j, keep):
        seg = list(range(i, j + 1)) if i <= j else list(range(i, n)) + list(range(0, j + 1))
        if len(seg) <= 2:
            return
        A, B = P[seg[0]], P[seg[-1]]
        d = B - A
        L = np.linalg.norm(d)
        Q = P[seg[1:-1]] - A
        dist = np.linalg.norm(Q - (Q @ d / (L * L + 1e-18))[:, None] * d, axis=1) if L > 1e-12 else np.linalg.norm(Q, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = seg[1 + k]
            keep.add(m)
            dp(seg[0], m, keep)
            dp(m, seg[-1], keep)

    keep = {a, b}
    dp(a, b, keep)
    dp(b, a, keep)
    return sorted(keep)


def subdivide_tri(V, F):
    """One level of midpoint subdivision (1 triangle -> 4): returns (V2, F2).  Positions are linear; the shrinkwrap pins them."""
    E = {}
    V2 = [v for v in V]
    out = []

    def mid(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in E:
            V2.append((V[a] + V[b]) * 0.5)
            E[k] = len(V2) - 1
        return E[k]

    for a, b, c in F.tolist():
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return np.array(V2), np.array(out, np.int64)


def closest_on_triangles(P, A, B, C):
    """Closest point on triangle (A,B,C) to P, all (n,3) arrays (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    out = np.empty_like(P)
    done = np.zeros(len(P), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True

    put(((d1 <= 0) & (d2 <= 0)), A)
    bp = P - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    put((d3 >= 0) & (d4 <= d3), B)
    vc = d1 * d4 - d3 * d2
    t = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * t[:, None])
    cp = P - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    put((d6 >= 0) & (d5 <= d6), C)
    vb = d5 * d2 - d1 * d6
    t = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * t[:, None])
    va = d3 * d6 - d5 * d4
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * t[:, None])
    den = 1.0 / np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb * den, vc * den
    put(np.ones(len(P), bool), A + ab * v[:, None] + ac * w[:, None])
    return out


class SourceSurface:
    """The extracted source skin as a queryable surface: area-weighted samples with face ids in a KD-tree; the exact closest point is then computed on the candidate faces of the k nearest samples."""

    def __init__(self, V, F, spacing=0.0007, seed=5):
        self.V, self.F = np.asarray(V, float), np.asarray(F)
        tri = self.V[self.F]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) * 0.5
        n = int(min(1_500_000, max(100_000, area.sum() / spacing ** 2)))
        rng = np.random.default_rng(seed)
        fi = rng.choice(len(self.F), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        fl = r1 + r2 > 1
        r1[fl], r2[fl] = 1 - r1[fl], 1 - r2[fl]
        self.S = tri[fi, 0] + (tri[fi, 1] - tri[fi, 0]) * r1[:, None] + (tri[fi, 2] - tri[fi, 0]) * r2[:, None]
        self.sf = fi
        self.tree = cKDTree(self.S)
        self.ctree = cKDTree(tri.mean(1))
        self.area = float(area.sum())
        self.N = cr / np.maximum(np.linalg.norm(cr, axis=1)[:, None], 1e-18)

    def closest(self, P, k=6, normals=None, min_dot=-1.0, retain_if_unmatched=False):
        P = np.asarray(P, float)
        _, nn = self.tree.query(P, k=k, workers=-1)
        nn = np.atleast_2d(nn)
        kc = min(96, len(self.F))
        _, cn = self.ctree.query(P, k=kc, workers=-1)
        cand = np.concatenate([self.sf[nn], np.atleast_2d(cn)], axis=1)
        best_d = np.full(len(P), np.inf)
        best_p = P.copy()
        best_f = np.zeros(len(P), np.int64)
        for j in range(cand.shape[1]):
            f = cand[:, j]
            q = closest_on_triangles(P, self.V[self.F[f, 0]], self.V[self.F[f, 1]], self.V[self.F[f, 2]])
            d = np.linalg.norm(q - P, axis=1)
            m = d < best_d
            if normals is not None:
                qn = np.asarray(normals, float)
                valid_n = np.linalg.norm(qn, axis=1) > 0.5
                m &= (~valid_n) | ((self.N[f] * qn).sum(1) >= min_dot)
            best_d[m], best_p[m], best_f[m] = d[m], q[m], f[m]
        missing = ~np.isfinite(best_d)
        if missing.any() and retain_if_unmatched:
            # A subdivided midpoint can already lie within the declared source
            # tolerance while its averaged normal opposes every local source
            # triangle (typically two triangles around a concave crease).  Keep
            # that point; never jump it to the wrong sheet merely to get zero.
            q, d, f = self.closest(P[missing], k=k)
            best_d[missing], best_f[missing] = d, f
            best_p[missing] = P[missing]
        miss = ~np.isfinite(best_d)
        self.relaxed_last = int(miss.sum())
        if miss.any():                      # a rim vertex whose own normal disagrees with every nearby source face (a fold at the rim): fall back to the plain closest point, counted and reported - never silent
            for j in range(cand.shape[1]):
                f = cand[:, j]
                q = closest_on_triangles(P, self.V[self.F[f, 0]], self.V[self.F[f, 1]], self.V[self.F[f, 2]])
                d = np.linalg.norm(q - P, axis=1)
                m = miss & (d < best_d)
                best_d[m], best_p[m], best_f[m] = d[m], q[m], f[m]
        self.relaxed_total = getattr(self, "relaxed_total", 0) + self.relaxed_last
        return best_p, best_d, best_f


def tri_vertex_normals(V, F):
    tri = np.asarray(V)[np.asarray(F)]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    N = np.zeros_like(np.asarray(V), dtype=float)
    for k in range(3):
        np.add.at(N, np.asarray(F)[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1)[:, None], 1e-18)


def triangulate(faces):
    out = []
    for f in faces:
        for i in range(1, len(f) - 1):
            out.append([f[0], f[i], f[i + 1]])
    return np.array(out, np.int64)



class LocalFoldRepairRefused(RuntimeError):
    """A bounded local repair exhausted its legal construction choices."""

    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def repair_local_fold_edges(vertices, faces, source_surface, *,
                            face_scope=None, threshold_deg=60.0,
                            min_face_area_m2=1e-7, max_edge_ratio=4.0,
                            source_tolerance_m=0.00005,
                            max_operations_per_group=8):
    """Repair isolated transition folds with bounded flips or source splits.

    This is deliberately a local construction, not an optimiser.  Every
    manifold edge over ``threshold_deg`` is assigned to its initial connected
    fold group.  A 2-2 flip is used only when it lowers that edge's dihedral
    while keeping the frozen area and edge-ratio limits.  Otherwise the edge
    is split at its source-projected midpoint.  No group may consume more than
    ``max_operations_per_group`` operations.

    ``face_scope`` limits the measured band and is extended when a split adds
    faces.  The receipt records every accepted operation.  A scored edge whose
    endpoint is off the bound surface is refused before topology changes; this
    is the negative control for the 0.1 mm off-surface regression.
    """
    points = np.asarray(vertices, dtype=float).copy()
    triangles = np.asarray(faces, dtype=np.int64).copy()
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("local fold repair requires triangles")
    scope = (np.ones(len(triangles), dtype=bool) if face_scope is None else
             np.asarray(face_scope, dtype=bool).copy())
    if len(scope) != len(triangles):
        raise ValueError("face_scope length does not match faces")

    def topology():
        edge_faces = {}
        for face_index, face in enumerate(triangles):
            for a, b in zip(face, np.roll(face, -1)):
                edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                    int(face_index))
        tri = points[triangles]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(length[:, None], 1e-18)
        area = length * 0.5
        angles = {}
        for edge, linked in edge_faces.items():
            if (len(linked) == 2 and scope[linked[0]] and scope[linked[1]]):
                dot = float(np.clip(normal[linked[0]] @ normal[linked[1]],
                                    -1.0, 1.0))
                angles[edge] = float(np.degrees(np.arccos(dot)))
        vertex_lengths = {}
        for face_index, face in enumerate(triangles):
            if not scope[face_index]:
                continue
            for a, b in zip(face, np.roll(face, -1)):
                edge = tuple(sorted((int(a), int(b))))
                value = float(np.linalg.norm(points[edge[0]] - points[edge[1]]))
                if value > 1e-18:
                    vertex_lengths.setdefault(edge[0], []).append(value)
                    vertex_lengths.setdefault(edge[1], []).append(value)
        ratios = [max(row) / min(row) for row in vertex_lengths.values()
                  if len(row) > 1 and min(row) > 1e-18]
        return edge_faces, normal, area, angles, max(ratios, default=1.0)

    edge_faces, _normal, _area, initial_angles, _ratio = topology()
    initial_bad = [edge for edge, value in initial_angles.items()
                   if value > float(threshold_deg)]
    # The operation budget is per connected fold/ring cluster.  New split
    # vertices inherit their parent's cluster below.
    group_of = {}
    remaining = set(initial_bad)
    group = 0
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        members = {seed}
        vertices_in_group = set(seed)
        while stack:
            _edge = stack.pop()
            neighbours = {candidate for candidate in remaining
                          if set(candidate) & vertices_in_group}
            for candidate in neighbours:
                remaining.remove(candidate)
                members.add(candidate)
                vertices_in_group.update(candidate)
                stack.append(candidate)
        for vertex in vertices_in_group:
            group_of[int(vertex)] = group
        group += 1
    operation_count = {index: 0 for index in range(group)}
    operations = []

    def refuse(message):
        _edge_faces, _normals, current_area, current_angles, current_ratio = topology()
        raise LocalFoldRepairRefused(message, {
            "operations": list(operations),
            "operation_count_by_group": dict(operation_count),
            "threshold_deg": float(threshold_deg),
            "min_face_area_m2": float(min_face_area_m2),
            "max_edge_ratio": float(max_edge_ratio),
            "source_tolerance_mm": float(source_tolerance_m) * 1000.0,
            "current_dihedral_max_deg": max(current_angles.values(), default=0.0),
            "current_edge_ratio_max": float(current_ratio),
            "current_tiny_face_count": int(np.sum(
                current_area[scope] < float(min_face_area_m2))),
            "current_min_face_area_m2": float(
                np.min(current_area[scope], initial=np.inf)),
        })

    while True:
        edge_faces, normals, areas, angles, ratio = topology()
        bad = sorted(((value, edge) for edge, value in angles.items()
                      if value > float(threshold_deg)), reverse=True)
        if not bad:
            return {
                "vertices": points,
                "faces": triangles,
                "face_scope": scope,
                "operations": operations,
                "dihedral_max_deg": max(angles.values(), default=0.0),
                "vertex_edge_ratio_max": ratio,
                "tiny_face_count": int(np.sum(areas[scope] < min_face_area_m2)),
            }
        before, edge = bad[0]
        linked = edge_faces[edge]
        if len(linked) != 2:
            refuse(f"fold edge {edge} is not manifold")
        edge_group = group_of.get(edge[0], group_of.get(edge[1]))
        if edge_group is None:
            edge_group = max(operation_count, default=-1) + 1
            operation_count[edge_group] = 0
            group_of[edge[0]] = group_of[edge[1]] = edge_group
        if operation_count[edge_group] >= int(max_operations_per_group):
            refuse(
                f"local fold group {edge_group} still has {before:.5f} degree "
                f"dihedral after {operation_count[edge_group]} operations")

        endpoint = points[np.asarray(edge, dtype=np.int64)]
        _nearest, distance, _face = source_surface.closest(endpoint, k=96)
        worst = float(np.max(distance))
        if worst > float(source_tolerance_m) + 1e-12:
            refuse(
                f"fold edge {list(edge)} has a vertex {worst * 1000.0:.5f} mm "
                "off the bound surface")

        u, v = edge
        left, right = linked
        c = next(int(x) for x in triangles[left] if int(x) not in edge)
        d = next(int(x) for x in triangles[right] if int(x) not in edge)
        existing = edge_faces.get(tuple(sorted((c, d))), [])
        accepted = None
        if not existing and c != d:
            old_average = normals[left] + normals[right]
            candidates = (
                [np.asarray([c, d, v]), np.asarray([d, c, u])],
                [np.asarray([d, c, v]), np.asarray([c, d, u])],
            )
            for pair in candidates:
                pair = [row.astype(np.int64).copy() for row in pair]
                for index in range(2):
                    q = points[pair[index]]
                    candidate_normal = np.cross(q[1] - q[0], q[2] - q[0])
                    if float(candidate_normal @ old_average) < 0.0:
                        pair[index][[1, 2]] = pair[index][[2, 1]]
                saved = triangles[[left, right]].copy()
                triangles[left], triangles[right] = pair
                _ef, _n, candidate_area, candidate_angles, candidate_ratio = topology()
                after = candidate_angles.get(tuple(sorted((c, d))), 180.0)
                valid = (after < before - 1e-9 and
                         float(np.min(candidate_area[scope])) >= min_face_area_m2 and
                         candidate_ratio <= max_edge_ratio + 1e-12)
                if valid and (accepted is None or after < accepted[0]):
                    accepted = (after, pair)
                triangles[[left, right]] = saved
            if accepted is not None:
                after, pair = accepted
                triangles[left], triangles[right] = pair
                operation_count[edge_group] += 1
                operations.append({
                    "kind": "flip", "edge": [int(u), int(v)],
                    "before_dihedral_deg": float(before),
                    "after_dihedral_deg": float(after),
                })
                continue

        # A flip could not satisfy every frozen condition.  Split the exact
        # edge midpoint, project it to authority, and inherit each old face's
        # orientation and scope.  Trial the change before accepting it.
        midpoint = (points[u] + points[v]) * 0.5
        projected, _seed_distance, _source_face = source_surface.closest(
            midpoint[None, :], k=96)
        projected = projected[0]
        _check, projected_distance, _check_face = source_surface.closest(
            projected[None, :], k=96)
        if float(projected_distance[0]) > float(source_tolerance_m) + 1e-12:
            refuse(
                f"projected split point is {float(projected_distance[0]) * 1000.0:.5f} "
                "mm off the bound surface")
        old_points = points
        old_triangles = triangles
        old_scope = scope
        new_vertex = len(points)
        points = np.vstack([points, projected])
        replacement = []
        added_scope = []
        for face_index in linked:
            face = old_triangles[face_index].tolist()
            for index in range(3):
                a, b = face[index], face[(index + 1) % 3]
                if {a, b} == {u, v}:
                    other = face[(index + 2) % 3]
                    pair = [[a, new_vertex, other],
                            [new_vertex, b, other]]
                    for candidate in pair:
                        q = points[np.asarray(candidate, dtype=np.int64)]
                        candidate_normal = np.cross(q[1] - q[0], q[2] - q[0])
                        if float(candidate_normal @ normals[face_index]) < 0.0:
                            candidate[1], candidate[2] = candidate[2], candidate[1]
                    replacement.append((face_index, pair[0]))
                    replacement.append((None, pair[1]))
                    added_scope.append(bool(old_scope[face_index]))
                    break
        triangles = old_triangles.copy()
        for face_index, candidate in replacement:
            if face_index is not None:
                triangles[face_index] = candidate
        appended = [candidate for face_index, candidate in replacement
                    if face_index is None]
        triangles = np.vstack([triangles, np.asarray(appended, dtype=np.int64)])
        scope = np.r_[old_scope, np.asarray(added_scope, dtype=bool)]
        _ef, _n, candidate_area, candidate_angles, candidate_ratio = topology()
        incident = [value for candidate, value in candidate_angles.items()
                    if new_vertex in candidate]
        after = max(incident, default=180.0)
        valid = (after < before - 1e-9 and
                 float(np.min(candidate_area[scope])) >= min_face_area_m2 and
                 candidate_ratio <= max_edge_ratio + 1e-12)
        if not valid:
            points, triangles, scope = old_points, old_triangles, old_scope
            refuse(
                f"local fold edge {list(edge)} cannot be flipped or split "
                f"within frozen limits (before {before:.5f}, trial {after:.5f}, "
                f"ratio {candidate_ratio:.5f})")
        group_of[new_vertex] = edge_group
        operation_count[edge_group] += 1
        operations.append({
            "kind": "split", "edge": [int(u), int(v)],
            "new_vertex": int(new_vertex),
            "before_dihedral_deg": float(before),
            "after_dihedral_deg": float(after),
        })



def orient_to_source(vertices, faces, authored_face, source_vertices,
                     source_faces):
    """Orient a consistently-wound stitched shell to the bound source."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    source_vertices = np.asarray(source_vertices, dtype=float)
    source_faces = np.asarray(source_faces, dtype=np.int64).reshape((-1, 3))
    authored_face = np.asarray(authored_face, dtype=bool)
    derived = faces[~authored_face]

    def normals(points, tris):
        n = np.cross(points[tris[:, 1]] - points[tris[:, 0]],
                     points[tris[:, 2]] - points[tris[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)

    surface = SourceSurface(source_vertices, source_faces)
    _point, _distance, nearest = surface.closest(
        vertices[derived].mean(axis=1), k=48)
    before = float(np.einsum(
        "ij,ij->i", normals(vertices, derived),
        normals(source_vertices, source_faces)[nearest]).mean())
    flipped = before < 0.0
    fixed = faces[:, ::-1].copy() if flipped else faces.copy()
    return fixed, {"flipped": flipped, "mean_dot_before": before,
                   "mean_dot_after": -before if flipped else before}


def directed_edge_faults(F):
    """Edges used twice in the same direction (inconsistent winding) and edges with more than two faces."""
    cnt = {}
    for a, b, c in np.asarray(F).tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            cnt[(u, v)] = cnt.get((u, v), 0) + 1
    twice = sum(1 for v in cnt.values() if v > 1)
    und = {}
    for (u, v) in cnt:
        k = (min(u, v), max(u, v))
        und[k] = und.get(k, 0) + cnt[(u, v)]
    return {"same_direction_twice": twice, "non_manifold_edges": sum(1 for v in und.values() if v > 2), "boundary_edges": sum(1 for v in und.values() if v == 1)}


def orient_faces(F):
    """Make each connected triangle component consistently wound."""
    F = np.asarray(F, dtype=np.int64).copy()
    edge_faces = {}
    for fi, (a, b, c) in enumerate(F.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault((min(u, v), max(u, v)), []).append((fi, u, v))
    adjacency = [[] for _ in range(len(F))]
    for uses in edge_faces.values():
        if len(uses) != 2:
            continue
        (fa, ua, va), (fb, ub, vb) = uses
        same = ua == ub and va == vb
        adjacency[fa].append((fb, same))
        adjacency[fb].append((fa, same))
    flip = np.zeros(len(F), dtype=bool)
    seen = np.zeros(len(F), dtype=bool)
    for root in range(len(F)):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            current = stack.pop()
            for neighbor, same in adjacency[current]:
                wanted = bool(flip[current]) ^ same
                if not seen[neighbor]:
                    seen[neighbor] = True
                    flip[neighbor] = wanted
                    stack.append(neighbor)
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def unique_faces(F):
    """Remove coincident triangles by unoriented vertex identity."""
    F = np.asarray(F, dtype=np.int64)
    key = np.sort(F, axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    keep = np.sort(first)
    return F[keep], keep


def remove_seam_flaps(F):
    """Remove dangling triangles attached to an over-subscribed seam edge.

    Such a face has two edges used once and a third used by at least three
    faces.  Filling its three-edge boundary duplicates the flap and hides the
    hole count; removing it restores the intended two-face seam.
    """
    F = np.asarray(F, dtype=np.int64)
    alive = np.ones(len(F), dtype=bool)
    changed = True
    while changed:
        changed = False
        counts = {}
        for face in F[alive].tolist():
            for u, v in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge = (min(u, v), max(u, v))
                counts[edge] = counts.get(edge, 0) + 1
        for fi in np.where(alive)[0]:
            face = F[fi]
            ec = [counts[(min(int(u), int(v)), max(int(u), int(v)))]
                  for u, v in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))]
            if ec.count(1) == 2 and max(ec) >= 3:
                alive[fi] = False
                changed = True
    keep = np.where(alive)[0]
    return F[keep], keep


def taubin_tri(V, F, free, iters=25, lam=0.5, mu=-0.53):
    """Shrink-free (Taubin) smoothing of the `free` vertices of a triangle mesh; every other vertex is pinned.  Used on the authored skin only - it relaxes the fan triangles around the derived rim without touching the source-pinned vertices."""
    G = vertex_graph(np.asarray(F), len(V))
    deg = np.asarray(G.sum(1)).ravel()
    deg[deg == 0] = 1
    X = V.copy()
    for _ in range(iters):
        for w in (lam, mu):
            L = (G @ X) / deg[:, None] - X
            X[free] += w * L[free]
    return X


def smooth_source_boundaries(V, F, source_surface, iters=8,
                             lam=0.22, mu=-0.231, tolerance=0.00005):
    """Regularise extracted-skin rims along the bound source surface."""
    loops = [loop for loop in boundary_loops_tri(F) if len(loop) > 4]
    if not loops:
        return np.asarray(V, float).copy()
    original = np.asarray(V, float)
    X = original.copy()
    ids = np.unique(np.concatenate([np.asarray(loop, np.int64) for loop in loops]))
    for _ in range(iters):
        for w in (lam, mu):
            Y = X.copy()
            for loop in loops:
                ids = np.asarray(loop, np.int64)
                mean = (X[np.roll(ids, 1)] + X[np.roll(ids, -1)]) * 0.5
                Y[ids] += w * (mean - X[ids])
            p, _d, _f = source_surface.closest(Y[ids], k=48)
            Y[ids] = p
            X = Y
    # Approximate candidate lookup can miss a tiny concave rim triangle.  A
    # boundary smoother never gets to weaken the fixed seq-47 tolerance: verify
    # its final points with a wider query and restore the already source-bound
    # input vertex whenever that tolerance is not met.
    _p, d, _f = source_surface.closest(X[ids], k=96)
    bad = d > tolerance
    X[ids[bad]] = original[ids[bad]]
    return X


def vertex_graph(F, n):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    G = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return (G + G.T).tocsr()


def open_close(mask, G, rings_open=2, rings_close=2):
    """Morphological regularisation of the exposed-skin vertex mask over the welded master graph: OPEN (erode then dilate) removes spikes of mask that poke into garments, CLOSE (dilate then erode) fills notches.  Recorded in the receipt."""
    m = mask.copy()
    for _ in range(rings_open):
        m &= ~(G @ (~m).astype(float) > 0)
    for _ in range(rings_open):
        m |= (G @ m.astype(float) > 0) & mask
    for _ in range(rings_close):
        m |= (G @ m.astype(float) > 0)
    for _ in range(rings_close):
        m &= ~(G @ (~m).astype(float) > 0)
    return m


def harmonic_displacement(n, F, fixed_idx, fixed_val, zero_idx, iters=400):
    """Dirichlet-harmonic displacement over the triangle graph of F: `fixed_idx` carry `fixed_val` (n_f, 3), `zero_idx` carry 0, everything else relaxes to the mean of its neighbours (the authored skin is LOFTED out of the derived rim)."""
    G = vertex_graph(np.asarray(F), n)
    deg = np.asarray(G.sum(1)).ravel()
    deg[deg == 0] = 1
    X = np.zeros((n, 3))
    free = np.ones(n, bool)
    free[np.asarray(fixed_idx)] = False
    free[np.asarray(zero_idx)] = False
    X[np.asarray(fixed_idx)] = fixed_val
    for _ in range(iters):
        Xn = (G @ X) / deg[:, None]
        X[free] = Xn[free]
    return X


def match_rim(V, loop_auth, loop_der):
    """Monotone, one-winding correspondence between an authored boundary loop and the derived rim it must meet (dynamic programming on squared distance - a nearest-vertex lookup jumps between strands where the rim comes close to itself).
    The authored loop runs opposite to the derived loop around the gap.  Returns the UNWRAPPED derived-rim index u_i (non-increasing, total descent < loop length) for every authored vertex."""
    d = list(loop_der)
    m = len(d)
    la = list(loop_auth)[::-1]                       # walk the authored loop the same way round as the derived one
    n = len(la)
    Pd = V[d]
    Pa = V[la]
    cost = np.linalg.norm(Pa[:, None, :] - Pd[None, :, :], axis=2) ** 2           # (n, m)
    j0 = int(np.argmin(cost[0]))
    idx = (np.arange(m + 1) + j0) % m                   # unwrapped window j0 .. j0+m
    C = cost[:, idx]                                    # (n, m+1)
    dp = np.full((n, m + 1), np.inf)
    back = np.zeros((n, m + 1), np.int64)
    dp[0, 0] = C[0, 0]
    for i in range(1, n):
        run = np.minimum.accumulate(dp[i - 1])                       # best over j' <= j
        arg = np.zeros(m + 1, np.int64)
        best = -1
        bestv = np.inf
        for j in range(m + 1):
            if dp[i - 1, j] < bestv:
                bestv, best = dp[i - 1, j], j
            arg[j] = best
        dp[i] = C[i] + run
        back[i] = arg
    j = int(np.argmin(dp[n - 1]))
    seq = [0] * n
    for i in range(n - 1, -1, -1):
        seq[i] = j
        j = int(back[i, j])
    u_rev = [j0 + s_ for s_ in seq]                    # ascending along the reversed authored loop
    u = u_rev[::-1]                                    # descending along the authored loop's own direction
    return u


def ear_clip(V, poly, normal):
    """Ear-clip a simple polygon (3D vertex ids `poly`, wound counter-clockwise about `normal`) in its own plane; returns triangles wound the same way, or None when no ear can be found (caller falls back to a fan).  A fan from one apex flips
    triangles wherever the derived rim is concave as seen from that apex - the spikes along the belt line of the first stitch."""
    n = np.asarray(normal, float)
    n /= max(np.linalg.norm(n), 1e-18)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    P = np.array([[V[v] @ e1, V[v] @ e2] for v in poly])
    idx = list(range(len(poly)))
    out = []

    def cross2(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 10 * len(poly):
        guard += 1
        clipped = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cross2(P[i0], P[i1], P[i2]) <= 1e-18:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                c1, c2, c3 = cross2(P[i0], P[i1], P[j]), cross2(P[i1], P[i2], P[j]), cross2(P[i2], P[i0], P[j])
                if c1 >= -1e-18 and c2 >= -1e-18 and c3 >= -1e-18:
                    ok = False
                    break
            if ok:
                out.append([poly[i0], poly[i1], poly[i2]])
                idx.pop(k)
                clipped = True
                break
        if not clipped:
            return None
    if len(idx) == 3:
        out.append([poly[idx[0]], poly[idx[1]], poly[idx[2]]])
    return out


def conform_to_rim(V, F_auth, loop_auth, loop_der, u=None, debug=None):
    """Merge the authored boundary loop onto the derived rim and conform: every authored rim vertex is replaced by its nearest derived rim vertex, and each authored rim edge is expanded into the chain of derived rim vertices
    between its ends (the authored triangle becomes a fan from its opposite vertex), so the two surfaces share the rim vertices exactly - no strip, no T-junction.  The authored loop runs opposite to the derived loop around the
    gap, so the derived index sequence along it must descend: this is checked (one full winding) and the call raises if it is not.  Returns (F_auth2 as an (n,3) int array, merged: {authored vertex id: derived vertex id})."""
    d = list(loop_der)
    m = len(d)
    la = list(loop_auth)
    n = len(la)
    u = list(u) if u is not None else match_rim(V, la, d)
    close = u[0] - m
    if not all(u[i] >= u[i + 1] for i in range(n - 1)) or u[-1] < close:
        raise RuntimeError('the authored rim does not wind once, in the opposite direction, around the derived rim')
    merged = {la[i]: d[u[i] % m] for i in range(n)}
    chains = {}
    for i in range(n):
        ui, un = u[i], (u[i + 1] if i + 1 < n else u[0] - m)
        chains[(la[i], la[(i + 1) % n])] = [d[(ui - t) % m] for t in range(0, ui - un + 1)]
    rimset = set(la)
    out = []
    for f in np.asarray(F_auth).tolist():
        poly = []
        apex = None
        for k in range(3):
            p, q = f[k], f[(k + 1) % 3]
            poly.append(merged.get(p, p))
            if apex is None and p not in rimset:
                apex = merged.get(p, p)
            ch = chains.get((p, q))
            if ch is not None and len(ch) > 2:
                poly.extend(ch[1:-1])
        clean = [poly[0]]
        for v in poly[1:]:
            if v != clean[-1]:
                clean.append(v)
        if len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        if len(clean) < 3 or len(set(clean)) < 3:
            continue
        if apex is None or apex not in clean:
            apex = clean[0]
        nrm = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        ears = ear_clip(V, clean, nrm)
        if debug is not None:
            debug.append({"face": f, "poly": clean, "rim_in_face": [v for v in f if v in rimset], "ears": ears})
        if ears is not None:
            out.extend(ears)
            continue
        r = clean.index(apex)
        cyc = clean[r:] + clean[:r]
        for k in range(1, len(cyc) - 1):
            if len({cyc[0], cyc[k], cyc[k + 1]}) == 3:
                out.append([cyc[0], cyc[k], cyc[k + 1]])
    return np.array(out, np.int64), merged


def bridge_rims(V, loop_auth, loop_der, u=None):
    """Triangulate an explicit annulus without collapsing either boundary.

    `match_rim` supplies a monotone, one-winding correspondence.  Each
    authored edge owns the descending derived-rim chain between its two
    endpoints.  Retaining both loops prevents the old conform operation from
    turning authored boundary triangles into fold-backs over the derived skin.
    """
    authored, derived = list(loop_auth), list(loop_der)
    u = list(u) if u is not None else match_rim(V, authored, derived)
    m = len(derived)
    if not all(u[i] >= u[i + 1] for i in range(len(u) - 1)):
        raise RuntimeError("annulus correspondence is not monotone")
    out = []
    for i, a0 in enumerate(authored):
        a1 = authored[(i + 1) % len(authored)]
        start = u[i]
        end = u[i + 1] if i + 1 < len(authored) else u[0] - m
        chain = [derived[j % m] for j in range(start, end - 1, -1)]
        for j in range(len(chain) - 1):
            out.append([a0, chain[j], chain[j + 1]])
        out.append([a0, chain[-1], a1])
    out = np.asarray(out, np.int64)
    if any(len(set(face)) != 3 for face in out.tolist()):
        raise RuntimeError("annulus contains a degenerate triangle")
    return out


def _back_midline_rotation(points):
    """Index of the posterior seam, preferring the point nearest x=0."""
    points = np.asarray(points, float)
    return max(range(len(points)),
               key=lambda index: (float(points[index, 1]),
                                  -abs(float(points[index, 0]))))


def _resample_closed_loop(points, count):
    points = np.asarray(points, float)
    if len(points) < 3 or count < 3:
        raise ValueError("closed loops require at least three vertices")
    edge = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    perimeter = float(edge.sum())
    if perimeter <= 1e-12:
        raise ValueError("cannot resample a zero-length loop")
    cumulative = np.r_[0.0, np.cumsum(edge)]
    samples = np.arange(count, dtype=float) * perimeter / count
    out = []
    for sample in samples:
        segment = min(int(np.searchsorted(cumulative, sample, side="right") - 1),
                      len(points) - 1)
        fraction = ((sample - cumulative[segment]) /
                    max(edge[segment], 1e-18))
        out.append(points[segment] * (1.0 - fraction) +
                   points[(segment + 1) % len(points)] * fraction)
    return np.asarray(out, float)


def cubic_rim_bridge(vertices, derived_faces, derived_loop, target_points,
                     rings=4):
    """Equal-count cubic bridge from an immutable derived rim to a target.

    The seam starts at the back midline.  The target is resampled to the
    derived rim count and its winding is chosen by minimum paired distance.
    Four strips are generated by cubic Hermite interpolation.  The derivative
    at the source rim is the average adjoining-face surface co-tangent; no
    smoothing, projection or shrinkwrap follows this construction.
    """
    vertices = np.asarray(vertices, float)
    derived_faces = orient_faces(np.asarray(derived_faces, np.int64))
    loop = list(map(int, derived_loop))
    if len(loop) < 3 or rings < 1:
        raise ValueError("bridge requires a derived loop >=3 and rings >=1")
    start = _back_midline_rotation(vertices[loop])
    loop = loop[start:] + loop[:start]
    source = vertices[loop]

    target_points = np.asarray(target_points, float)
    target_start = _back_midline_rotation(target_points)
    target_forward = np.roll(target_points, -target_start, axis=0)
    reversed_points = target_points[::-1]
    reverse_start = _back_midline_rotation(reversed_points)
    target_reverse = np.roll(reversed_points, -reverse_start, axis=0)
    forward = _resample_closed_loop(target_forward, len(loop))
    reverse = _resample_closed_loop(target_reverse, len(loop))
    target = (forward if np.linalg.norm(forward - source, axis=1).sum()
              <= np.linalg.norm(reverse - source, axis=1).sum() else reverse)

    face_normals = tri_vertex_normals(vertices, derived_faces)
    incident = [[] for _ in range(len(vertices))]
    for face_index, face in enumerate(derived_faces):
        for vertex in face:
            incident[int(vertex)].append(face_index)
    surface_tangent = []
    chord = target - source
    for index, vertex in enumerate(loop):
        normal = face_normals[vertex]
        boundary = source[(index + 1) % len(loop)] - source[index - 1]
        boundary /= max(float(np.linalg.norm(boundary)), 1e-18)
        direction = np.cross(boundary, normal)
        direction /= max(float(np.linalg.norm(direction)), 1e-18)
        if float(direction @ chord[index]) < 0.0:
            direction *= -1.0
        surface_tangent.append(direction)
    surface_tangent = np.asarray(surface_tangent, float)
    chord_length = np.linalg.norm(chord, axis=1)
    tangent0 = surface_tangent * chord_length[:, None]
    tangent1 = chord

    positions = []
    for step in range(rings + 1):
        t = step / rings
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        positions.append(h00 * source + h10 * tangent0 +
                         h01 * target + h11 * tangent1)
    positions = np.asarray(positions, float)
    positions[0] = source
    positions[-1] = target
    faces = []
    count = len(loop)
    for row in range(rings):
        for index in range(count):
            nxt = (index + 1) % count
            a, b = row * count + index, row * count + nxt
            c, d = (row + 1) * count + nxt, (row + 1) * count + index
            faces.extend(([a, b, c], [a, c, d]))
    report = {
        "method": "equal-count cubic tangent bridge",
        "derived_rim_vertices": int(count),
        "target_input_vertices": int(len(target_points)),
        "target_resampled_vertices": int(count),
        "bridge_rings": int(rings),
        "triangles": int(len(faces)),
        "seam": "back-midline",
        "smoothing": "none",
        "projection": "none",
        "shrinkwrap": "none",
    }
    return {"positions": positions, "faces": np.asarray(faces, np.int64),
            "derived_loop": loop, "target": target,
            "derived_surface_tangents": surface_tangent, "report": report}


def capped_tail_socket(tail_root_ring, inward_normal, *, rings=4,
                       depth_m=0.008):
    """Build the hidden authored tail socket as a closed, shallow cup.

    The approved source defines the visible tail-root rim but contains no
    hidden socket anatomy.  Keep that rim byte-for-byte, create four rings
    inward along its declared normal, reduce their radius with a cosine
    falloff, and close the last ring with a fan.  No source projection,
    smoothing, or shrinkwrap is valid inside this authored zone.

    The returned mesh is locally indexed.  Its only boundary is row zero,
    which is the interface to the adjoining pelvis construction.
    """
    ring = np.asarray(tail_root_ring, dtype=float)
    normal = np.asarray(inward_normal, dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 3 or len(ring) < 3:
        raise ValueError("tail-root ring requires at least three 3D points")
    if int(rings) != rings or int(rings) < 1:
        raise ValueError("socket rings must be a positive integer")
    rings = int(rings)
    depth_m = float(depth_m)
    if depth_m <= 0.0:
        raise ValueError("socket depth must be positive")
    magnitude = float(np.linalg.norm(normal))
    if magnitude <= 1e-12:
        raise ValueError("socket inward normal must be non-zero")
    normal = normal / magnitude

    centre = ring.mean(axis=0)
    # Only the radial component in the rim plane is contracted.  This retains
    # any honest non-circularity in the component interface while ensuring
    # every generated row advances by the declared axial depth.
    offset = ring - centre
    radial = offset - np.outer(offset @ normal, normal)
    axial = np.outer(offset @ normal, normal)
    rows = []
    for step in range(rings + 1):
        fraction = step / float(rings)
        radius_scale = 0.5 * (1.0 + np.cos(
            np.pi * step / float(rings + 1)))
        row = (centre + axial + radius_scale * radial +
               normal * (depth_m * fraction))
        rows.append(row)
    rows = np.asarray(rows, dtype=float)
    # The authority rim is immutable even when it is not perfectly planar.
    rows[0] = ring
    cap_centre = rows[-1].mean(axis=0)
    vertices = np.vstack([rows.reshape((-1, 3)), cap_centre])

    count = len(ring)
    faces = []
    for row_index in range(rings):
        lower = row_index * count
        upper = (row_index + 1) * count
        for index in range(count):
            nxt = (index + 1) % count
            faces.extend((
                [lower + index, lower + nxt, upper + nxt],
                [lower + index, upper + nxt, upper + index],
            ))
    cap_index = len(vertices) - 1
    final = rings * count
    for index in range(count):
        nxt = (index + 1) % count
        faces.append([final + index, final + nxt, cap_index])
    faces = orient_faces(np.asarray(faces, dtype=np.int64))

    return {
        "vertices": vertices,
        "faces": faces,
        "tail_root_loop": list(range(count)),
        "interior_vertices": list(range(count, len(vertices))),
        "status": "AUTHORED_SOCKET",
        "construction": "four cosine-falloff rings plus fan cap",
        "report": {
            "status": "AUTHORED_SOCKET",
            "rings": rings,
            "depth_mm": depth_m * 1000.0,
            "radius_falloff": "cosine",
            "cap": "triangle fan",
            "source_contact": "none",
            "smoothing": "none",
            "projection": "none",
            "shrinkwrap": "none",
            "triangles": len(faces),
            "bounds_m": {
                "min": vertices.min(axis=0).tolist(),
                "max": vertices.max(axis=0).tolist(),
            },
        },
    }



def copy_component_winding_from_boundary(adjoining_faces, boundary_loop,
                                         component_faces):
    """Orient a newly built component from an already oriented boundary.

    ``component_faces`` uses the same vertex ids for its row-zero boundary as
    ``boundary_loop``.  The adjoining mesh has already passed whole-mesh
    orientation.  A manifold join requires the two sides to traverse each
    shared edge in opposite directions, so flip the complete component once
    when its boundary currently agrees with the pelvis direction.  Nothing is
    allowed to re-orient the component after this function.
    """
    adjoining = np.asarray(adjoining_faces, dtype=np.int64)
    component = np.asarray(component_faces, dtype=np.int64).copy()
    loop = list(map(int, boundary_loop))
    boundary = {tuple(sorted((a, b))) for a, b in
                zip(loop, loop[1:] + loop[:1])}

    def directions(faces):
        result = {}
        for face in faces:
            for a, b in zip(face, np.roll(face, -1)):
                key = tuple(sorted((int(a), int(b))))
                if key in boundary:
                    result.setdefault(key, []).append((int(a), int(b)))
        return result

    outside = directions(adjoining)
    inside = directions(component)
    matched = sorted(set(outside) & set(inside))
    if len(matched) != len(boundary):
        raise RuntimeError(
            f"component winding needs {len(boundary)} boundary edges; "
            f"matched {len(matched)}")
    same = 0
    for edge in matched:
        if len(outside[edge]) != 1 or len(inside[edge]) != 1:
            raise RuntimeError(f"boundary edge {edge} is not singly incident")
        if outside[edge][0] == inside[edge][0]:
            same += 1
    if same not in (0, len(matched)):
        raise RuntimeError(
            f"component boundary has mixed winding on {same}/{len(matched)} edges")
    flipped = same == len(matched)
    if flipped:
        component = component[:, [0, 2, 1]]
    return component, {
        "matched_edges": int(len(matched)),
        "same_direction_before": int(same),
        "flipped": bool(flipped),
    }



def bridge_seam_dihedral(V, derived_faces, strip, derived_loop):
    """p95/max dihedral where an annulus meets its derived boundary."""
    faces = orient_faces(np.vstack([derived_faces, strip]))
    normals = []
    for face in faces:
        p = V[face]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        normals.append(n / max(np.linalg.norm(n), 1e-18))
    normals = np.asarray(normals)
    ef = {}
    for fi, face in enumerate(faces):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            ef.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(fi)
    angles = []
    for i, a in enumerate(derived_loop):
        b = derived_loop[(i + 1) % len(derived_loop)]
        incident = ef.get((min(a, b), max(a, b)), [])
        if len(incident) == 2:
            angles.append(float(np.degrees(np.arccos(np.clip(normals[incident[0]] @ normals[incident[1]], -1.0, 1.0)))))
    if not angles:
        return float("inf"), float("inf")
    return float(np.percentile(angles, 95)), float(max(angles))


def outward_boundary_offsets(V, F, loop, width):
    """Offset a derived boundary into the missing side of its surface.

    Neighbouring derived face centroids identify the interior side of the cut.
    Project that direction into the local tangent plane and reverse it.  The
    resulting ring gives the authored transition a real tangent strip instead
    of connecting its first row back across the derived skin.
    """
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    loop = list(map(int, loop))
    F = orient_faces(F)
    edge_faces = {}
    for fi, face in enumerate(F):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(fi)
    outward = {vertex: np.zeros(3) for vertex in loop}
    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        incident = edge_faces.get((min(a, b), max(a, b)), [])
        if len(incident) != 1:
            raise RuntimeError("derived rim is not a one-face boundary")
        face = F[incident[0]]
        points = V[face]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        normal /= max(float(np.linalg.norm(normal)), 1e-18)
        tangent = V[b] - V[a]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-18)
        conormal = np.cross(normal, tangent)
        midpoint = (V[a] + V[b]) * 0.5
        if float(conormal @ (points.mean(axis=0) - midpoint)) > 0:
            conormal *= -1
        outward[a] += conormal
        outward[b] += conormal
    out = []
    for vertex in loop:
        direction = outward[vertex]
        length = float(np.linalg.norm(direction))
        if length <= 1e-12:
            raise RuntimeError("derived boundary has no measurable outward tangent")
        out.append(V[vertex] + float(width) * direction / length)
    return np.asarray(out, float)


def tangent_strip(loop_der, loop_offset):
    """Two triangles per edge between equal-count derived/offset loops."""
    d = list(map(int, loop_der))
    o = list(map(int, loop_offset))
    if len(d) != len(o) or len(d) < 3:
        raise ValueError("tangent strip loops must have the same count >= 3")
    faces = []
    for i, d0 in enumerate(d):
        d1, o0, o1 = d[(i + 1) % len(d)], o[i], o[(i + 1) % len(o)]
        faces.extend(([d0, d1, o1], [d0, o1, o0]))
    return np.asarray(faces, np.int64)


def tangent_annulus(V, F, loop, first_vertex, width, split_deg=30.0):
    """Build a tangent first strip, splitting only genuinely sharp corners.

    Each derived boundary edge gets an offset edge in the plane of its single
    adjoining face.  At a smooth vertex the incoming/outgoing offset points are
    merged.  At a sharp turn they remain separate and one authored corner
    triangle closes the wedge.  Thus the mixed-authority seam follows source
    curvature without forcing one averaged direction through an acute corner.
    """
    V = np.asarray(V, float)
    F = orient_faces(np.asarray(F, np.int64))
    loop = list(map(int, loop))
    edge_faces = {}
    for fi, face in enumerate(F):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(fi)
    edge_out = []
    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        incident = edge_faces.get((min(a, b), max(a, b)), [])
        if len(incident) != 1:
            raise RuntimeError("derived rim is not a one-face boundary")
        points = V[F[incident[0]]]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        normal /= max(float(np.linalg.norm(normal)), 1e-18)
        tangent = V[b] - V[a]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-18)
        direction = np.cross(normal, tangent)
        midpoint = (V[a] + V[b]) * 0.5
        if float(direction @ (points.mean(axis=0) - midpoint)) > 0:
            direction *= -1
        edge_out.append(direction / max(float(np.linalg.norm(direction)), 1e-18))

    positions = []
    incoming_id, outgoing_id = [], []
    split = []
    for i, vertex in enumerate(loop):
        incoming, outgoing = edge_out[i - 1], edge_out[i]
        angle = float(np.degrees(np.arccos(np.clip(incoming @ outgoing, -1.0, 1.0))))
        if angle > split_deg:
            incoming_id.append(first_vertex + len(positions))
            positions.append(V[vertex] + float(width) * incoming)
            outgoing_id.append(first_vertex + len(positions))
            positions.append(V[vertex] + float(width) * outgoing)
            split.append(True)
        else:
            direction = incoming + outgoing
            direction /= max(float(np.linalg.norm(direction)), 1e-18)
            shared = first_vertex + len(positions)
            positions.append(V[vertex] + float(width) * direction)
            incoming_id.append(shared)
            outgoing_id.append(shared)
            split.append(False)

    faces = []
    outer_loop = []
    for i, a in enumerate(loop):
        j = (i + 1) % len(loop)
        b, oa, ob = loop[j], outgoing_id[i], incoming_id[j]
        faces.extend(([a, b, ob], [a, ob, oa]))
        outer_loop.append(oa)
        outer_loop.append(ob)
        if split[j]:
            faces.append([b, outgoing_id[j], incoming_id[j]])
            outer_loop.append(outgoing_id[j])
    clean_loop = [outer_loop[0]]
    for vertex in outer_loop[1:]:
        if vertex != clean_loop[-1]:
            clean_loop.append(vertex)
    if clean_loop[-1] == clean_loop[0]:
        clean_loop.pop()
    return np.asarray(positions, float), np.asarray(faces, np.int64), clean_loop


def _loop_pairs(V, Dl, Al):
    pairs, used, unpaired = [], set(), []

    def ld(l1, l2):
        a = V[l1][:: max(1, len(l1) // 40)]
        b = V[l2]
        return float(np.median(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), axis=1)))

    for dl in sorted(Dl, key=len, reverse=True):
        cands = [(ld(dl, al), k) for k, al in enumerate(Al) if k not in used]
        if not cands or min(cands)[0] > 0.05:                   # a derived hole with no authored surface around it (the carrier faces inside were replaced): capped by the caller
            unpaired.append(dl)
            continue
        dd, k = min(cands)
        used.add(k)
        pairs.append((dl, Al[k], dd))
    return pairs, unpaired


INCIDENTAL_HOLE_MAX_EDGES = 64


def fill_small_loops(V, F, max_len=12, ring_vertices=()):
    """Close tiny boundary loops (3..max_len vertices) that are not interface rings with a triangle / fan to its centroid, wound as the reverse of the directed boundary.  Returns (V2, F2, n_filled)."""
    rs = set(int(v) for v in ring_vertices)
    V = V.copy()
    tris = []
    n = 0
    for lp in boundary_loops_tri(F):
        if len(lp) > max_len or (set(lp) & rs):
            continue
        n += 1
        if len(lp) == 3:
            tris.append([lp[1], lp[0], lp[2]])
            continue
        c = V[lp].mean(0)
        V = np.vstack([V, c])
        ci = len(V) - 1
        for i in range(len(lp)):
            tris.append([lp[(i + 1) % len(lp)], lp[i], ci])
    return V, (np.vstack([F, np.array(tris, np.int64)]) if tris else F), n


def protect_interface_faces(covered, faces, ring_vertices, neighbor_rings=0):
    """Keep every carrier face incident to an exact component interface.

    Source coverage decides which carrier faces the derived skin replaces, but
    an outgoing component ring is a harder construction boundary.  Its faces
    must survive so the delivered mesh retains the exact measured loop rather
    than substituting a nearest post-stitch vertex.
    """
    result = np.asarray(covered, dtype=bool).copy()
    faces = np.asarray(faces)
    active = set(int(v) for v in ring_vertices)
    # The incident faces alone can become disconnected islands when source
    # coverage reaches the back of a cut ring.  Keep a one-edge carrier band
    # so manifold cleanup cannot discard pieces of the measured interface.
    for _ in range(int(neighbor_rings) + 1):
        protected = np.isin(faces, list(active)).any(axis=1)
        result[protected] = False
        active.update(int(v) for v in np.unique(faces[protected]))
    return result


def authored_smoothing_mask(n_vertices, authored_faces, *, derived_start,
                            derived_count, derived_extra, ring_vertices,
                            seam_anchors=()):
    """Vertices the authored fairing pass may move.

    The source-derived rim and declared component rings are immutable.  The
    The widened authored transition strip is fairing territory.  Its pinned
    source rim is immutable, so Taubin can smooth the authored side without
    moving a source-derived vertex.
    """
    free = np.zeros(int(n_vertices), bool)
    free[np.unique(np.asarray(authored_faces, dtype=np.int64))] = True
    free[int(derived_start):int(derived_start) + int(derived_count)] = False
    free[list(map(int, derived_extra))] = False
    free[list(map(int, ring_vertices))] = False
    return free


def stitch_authored(Pc, Fc, ring_vertices, SS, region_V, region_F, Vder, Fder, Vder_pre=None, cover_near=0.004, cover_far=0.030, loft_rings=4, min_component=100, max_rounds=6, smooth_iters=60, seam_method="conform", interface_protection_rings=1, transition_width_m=0.008):
    """Assemble the torso: the derived exposed skin (Vder, Fder - all vertices on the source) and the authored under-garment skin, which is the carrier (Pc, Fc) minus the faces the derived skin replaces, LOFTED out of the derived rim:
      1. a carrier face is replaced when its centroid is within `cover_near` of the extracted source skin, or within `cover_far` with its nearest source point not on the region's rim (a carrier that is off the source by up to 3 cm under the
         derived skin must not stay as a second layer);
      2. authored triangles lying wholly on the rim are dropped (they would duplicate derived faces), the authored surface is made manifold and its small islands dropped;
      3. the authored surface is conformed to the derived rim without moving source vertices.
    Returns dict(V, F, vclass (0 authored / 1 derived), authored_faces (mask), rounds, gaps_mm, max_loft_mm, stats)."""
    ringv = set(int(v) for v in ring_vertices)
    nA = len(Pc)
    cen = Pc[Fc].mean(1)
    pc, dist, _ = SS.closest(cen)
    bv = np.array([v for l in boundary_loops_tri(region_F) for v in l])
    bdist = cKDTree(region_V[bv]).query(pc)[0]
    covered = (dist < cover_near) | ((dist < cover_far) & (bdist > 0.002))
    covered = protect_interface_faces(
        covered, Fc, ringv, neighbor_rings=interface_protection_rings)
    Fa = make_manifold(Fc[~covered])
    nc, lab = components(Fa)
    sz = np.bincount(lab)
    Fa = Fa[sz[lab] >= min_component]
    Vder_pre = Vder if Vder_pre is None else Vder_pre
    Vall = np.vstack([Pc, Vder])
    Fd = Fder + nA
    Dl_all = [[v + nA for v in l] for l in boundary_loops_tri(Fder)]
    Dl = [l for l in Dl_all if len(l) > 12]
    for rounds in range(1, max_rounds + 1):
        Al = [l for l in boundary_loops_tri(Fa) if not (set(l) & ringv) and len(l) > 8]
        pairs, unpaired = _loop_pairs(Vall, Dl, Al)
        rim = set(v for _, al, _ in pairs for v in al)
        ears = np.array([all(int(v) in rim for v in f) for f in Fa])
        if not ears.any():
            break
        Fa = make_manifold(Fa[~ears])
        nc, lab = components(Fa)
        sz = np.bincount(lab)
        Fa = Fa[sz[lab] >= min_component]
    else:
        raise RuntimeError("authored rim triangles did not clear")
    # seam.  The exposed source extraction keeps the frozen relief bands wholly
    # source-derived, so this authored loft occurs outside them.
    rim_a, fixed, us = [], [], []
    for dl, al, _ in pairs:
        u = match_rim(Vall, al, dl)
        us.append(u)
        fixed += [Vall[dl[x % len(dl)]] - Vall[a] for a, x in zip(al, u)]
        rim_a += list(al)
    V2 = Vall.copy()
    X = np.zeros_like(V2)
    derived_extra = []
    if seam_method == "conform":
        nV = len(Vall)
        G = vertex_graph(Fa, nV)
        dd_ = dijkstra(G, directed=False, indices=rim_a, limit=loft_rings, min_only=True, unweighted=True)
        inA = np.zeros(nV, bool)
        inA[np.unique(Fa)] = True
        zero = np.where(inA & ~np.isfinite(dd_))[0].tolist() + [v for v in ringv if inA[v]]
        X = harmonic_displacement(nV, Fa, rim_a, np.array(fixed), zero)
        V2[inA] += X[inA]
        Fa2 = Fa
        for (dl, al, _), u in zip(pairs, us):
            Fa2, _m = conform_to_rim(V2, Fa2, al, dl, u)
    elif seam_method == "bridge":
        # Keep both boundary loops.  The explicit annulus is authored
        # transition geometry; source-derived vertices remain pinned.  Loop
        # extraction does not promise a useful orientation, so evaluate both
        # windings and retain the one that actually continues the derived
        # surface instead of folding back over it.
        strips = []
        seam_anchors = []
        for dl, al, _ in pairs:
            offset_positions, first_strip, offset_loop = tangent_annulus(
                V2, Fd, dl, len(V2), transition_width_m)
            V2 = np.vstack([V2, offset_positions])
            seam_anchors.extend(offset_loop)
            choices = []
            for candidate_loop in (offset_loop, list(reversed(offset_loop))):
                try:
                    strip = bridge_rims(V2, al, candidate_loop)
                    choices.append((bridge_seam_dihedral(V2, first_strip, strip, candidate_loop), strip))
                except (RuntimeError, ValueError):
                    pass
            if not choices:
                raise RuntimeError("neither derived-rim winding produced a valid authored annulus")
            strips.extend((first_strip, min(choices, key=lambda item: item[0])[1]))
        Fa2 = np.vstack([Fa] + strips) if strips else Fa
    else:
        raise ValueError(f"unknown seam method {seam_method!r}")
    caps = []
    nV2 = len(V2)
    cap_verts = []
    for dl in unpaired:
        c = V2[dl].mean(0)
        V2 = np.vstack([V2, c])
        ci = len(V2) - 1
        cap_verts.append(ci)
        for i in range(len(dl)):
            caps.append([dl[(i + 1) % len(dl)], dl[i], ci])
    if caps:
        Fa2 = np.vstack([Fa2, np.array(caps, np.int64)])
    Fall = np.vstack([Fa2, Fd])
    # A concave seam polygon can include a triangle already present on the
    # derived side.  Keep one copy by unoriented vertex identity; duplicate
    # coincident triangles are layered geometry and create 180-degree folds.
    face_auth = np.r_[np.ones(len(Fa2), bool), np.zeros(len(Fd), bool)]
    Fall, keep = unique_faces(Fall)
    face_auth = face_auth[keep]
    Fall, keep = remove_seam_flaps(Fall)
    face_auth = face_auth[keep]
    Fall = orient_faces(Fall)
    authored_free = authored_smoothing_mask(
        len(V2), Fa2, derived_start=nA, derived_count=len(Vder),
        derived_extra=derived_extra, ring_vertices=ringv,
        seam_anchors=seam_anchors)
    V2 = taubin_tri(V2, Fall, authored_free, smooth_iters)
    V3, F3, nfill = fill_small_loops(
        V2, Fall, INCIDENTAL_HOLE_MAX_EDGES, ringv)
    if len(F3) > len(Fall):
        # A fill face belongs to the source-derived class only when all of
        # its pre-existing vertices do.  A new centroid inherits that loop.
        pre_cls = np.zeros(len(V2), np.int8)
        pre_cls[nA:nA + len(Vder)] = 1
        fill_auth = np.array([not np.all(pre_cls[np.asarray(f)[np.asarray(f) < len(V2)]] == 1)
                              for f in F3[len(Fall):]], bool)
        face_auth = np.r_[face_auth, fill_auth]
    F3, keep = unique_faces(F3)
    face_auth = face_auth[keep]
    F3 = orient_faces(F3)
    vclass = np.zeros(len(V3), np.int8)
    vclass[nA:nA + len(Vder)] = 1
    vclass[derived_extra] = 1
    unpaired_caps = len(unpaired)
    Vc, Fcpt, used = compact(V3, F3)
    missing_rings = sorted(ringv - set(map(int, used)))
    if missing_rings:
        raise RuntimeError(
            f"stitch removed {len(missing_rings)} exact interface-ring vertices; "
            "the candidate cannot substitute or approximate them")
    cls = vclass[used]
    # Authored-under-garment geometry is born in its final lofted rest form; its
    # pre-loft template is construction scaffolding, not a deformation rest mesh.
    # Derived vertices retain the subdivided pre-pin surface so the stretch gate
    # still measures the actual source-surface retopology operation.
    P0full = V3.copy()
    P0full[nA:nA + len(Vder)] = Vder_pre
    P0 = P0full[used]
    auth_face = face_auth
    return {"V": Vc, "F": Fcpt, "P0": P0, "vertex_old_ids": used, "vclass": cls, "authored_face": auth_face, "rounds": rounds, "gaps_mm": [round(d * 1000, 2) for _, _, d in pairs], "max_loft_mm": round(float(np.linalg.norm(X, axis=1).max()) * 1000, 2),
            "filled_small_loops": nfill, "derived_holes_capped": unpaired_caps, "carrier_faces_replaced": int(covered.sum()), "n_ring_vertices": len(ringv),
            "interface_protection_rings": int(interface_protection_rings),
            "transition_width_m": float(transition_width_m),
            "smoothing_scope": "authored vertices only; source-derived vertices immutable"}


# =============================================================================================== extraction of the exposed skin
BELT_CUT_Z = 1.066          # HISTORICAL 54cde75e fixture value; production callers must pass the current source-bound value
REGION_Z = (0.80, 1.235)    # HISTORICAL 54cde75e fixture value; production callers must pass the current source-bound value
REGION_XMAX = 0.30          # HISTORICAL 54cde75e fixture value; production callers must pass the current source-bound value


def weld_master(Vm, Fm, Cm, tol=1e-5):
    """Weld the master (glTF duplicates every UV seam and the master has a seam at x = 0; unwelded, the exposed skin falls apart into dozens of components).  Returns (Vw, Fw, Cw, face_orig): face_orig[i] is the ORIGINAL master
    face id of welded face i, so the kept face ids of the receipt are ids of the bound source."""
    key = np.round(np.asarray(Vm, float) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Fw = inv[np.asarray(Fm)]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 2] != Fw[:, 0])
    acc = np.zeros((len(first), 3))
    cnt = np.zeros(len(first))
    np.add.at(acc, inv, np.asarray(Cm, float))
    np.add.at(cnt, inv, 1)
    return np.asarray(Vm)[first], Fw[ok], (acc / cnt[:, None]).round().astype(np.uint8), np.where(ok)[0]




def clip_plane_tri(V, F, ids, z):
    """Compatibility wrapper for the source-bound waistband cut."""
    from factory.avatar import region_derive as _region_derive
    V2, F2, ids2, _ring, _report = _region_derive.snap_then_split_plane_tri(
        V, F, ids, centre=[0.0, 0.0, z], normal=[0.0, 0.0, 1.0],
        keep="pos")
    return V2, F2, ids2


def extract_exposed_region(Vm, Fm, Cm, target, owners, skin_targets_fn, midline_fn, morph=(3, 3), rim_erode=int(__import__("os").environ.get("AF_RIM_ERODE", "0")), min_faces=5000, z_range=None, xmax=None, belt_z=None):
    """Extract the torso's exposed skin from the bound master.  Mask = the existing colour/erosion mask (1-ring erosion) + the declared geometric central strip, evaluated on the WELDED master, regularised by morphological
    open/close; faces with all vertices in the mask inside the package's extent; the largest components; made manifold; clipped on the belt plane.  Returns dict(V, F, kept_face_ids (original master ids), definition, stats)."""
    if z_range is None or xmax is None or belt_z is None:
        raise RuntimeError("source-bound extraction z_range, xmax and belt_z are required")
    Vw, Fw, Cw, face_orig = weld_master(Vm, Fm, Cm)
    idx, _ = skin_targets_fn(Vw, Cw, target, xmax=xmax, owners=owners, Fm=Fw, erode_rings=1)
    M = np.zeros(len(Vw), bool)
    M[idx] = True
    M[midline_fn(Vw)] = True
    G = vertex_graph(Fw, len(Vw))
    n_before = int(M.sum())
    M = open_close(M, G, morph[0], morph[1])
    for _ in range(rim_erode):                       # retreat from the garment edges: the skin meets cloth at a ledge, and the authored surface leaving the rim at a ledge makes a crease
        M &= ~(G @ (~M).astype(float) > 0)
    cen = Vw[Fw].mean(1)
    sel = np.where(M[Fw].all(1) & (cen[:, 2] > z_range[0]) & (cen[:, 2] < z_range[1]) & (np.abs(cen[:, 0]) < xmax))[0]
    F1 = Fw[sel]
    ids1 = face_orig[sel]
    nc, lab = components(F1)
    sz = np.bincount(lab)
    keep = np.isin(lab, [k for k in range(nc) if sz[k] >= min_faces])
    F1, ids1 = F1[keep], ids1[keep]
    mani = make_manifold(F1)
    if len(mani) != len(F1):                          # keep ids of the faces that survived
        key = {tuple(sorted(f)): i for i, f in enumerate(F1.tolist())}
        ids1 = np.array([ids1[key[tuple(sorted(f))]] for f in mani.tolist()], np.int64)
        F1 = mani
    V1, F1c, used = compact(Vw, F1)
    from factory.avatar import region_derive as _region_derive
    V2, F2, ids2, cut_ring, cut_report = _region_derive.snap_then_split_plane_tri(
        V1, F1c, ids1, centre=[0.0, 0.0, belt_z],
        normal=[0.0, 0.0, 1.0], keep="pos",
        snap_epsilon_m=0.0005, discard_short_edge_m=0.0002)
    F2m = make_manifold(F2)
    if len(F2m) != len(F2):
        key = {tuple(sorted(f)): i for i, f in enumerate(F2.tolist())}
        ids2 = np.array([ids2[key[tuple(sorted(f))]] for f in F2m.tolist()], np.int64)
        F2 = F2m
    V3, F3, used3 = compact(V2, F2)
    tri = V3[F3]
    area = float((np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5).sum())
    loops = boundary_loops_tri(F3)
    kept = np.unique(ids2)
    definition = {"mask": "existing colour/erosion mask (factory.avatar.c5_torso.skin_mask + clean_skin, 1-ring erosion) evaluated on the position-welded master, union the declared geometric central strip (c5_torso.MIDLINE_BOX)",
                  "regularisation": f"morphological open ({morph[0]} rings) then close ({morph[1]} rings) over the welded master graph, then erosion by {rim_erode} rings (retreat from the garment ledges)", "extent": {"z": list(z_range), "abs_x_max": xmax}, "min_component_faces": min_faces,
                  "clip": f"snap-then-split plane section Z = {belt_z} keeping Z >= {belt_z}; snap epsilon 0.5 mm; discard-side short-edge collapse 0.2 mm", "weld_tol_m": 1e-5}
    return {"V": V3, "F": F3, "face_ids": ids2, "kept_face_ids": kept, "kept_face_ids_sha256": hash_ids(kept), "definition": definition,
            "stats": {"mask_vertices_before_regularisation": n_before, "mask_vertices": int(M.sum()), "faces": int(len(F3)), "area_m2": round(area, 5), "boundary_loops": [len(l) for l in loops],
                      "welded_master_vertices": int(len(Vw)), "master_faces": int(len(Fm)), "components_kept": int(sum(1 for k in range(nc) if sz[k] >= min_faces)),
                      "waistband_cut": cut_report | {"ring_vertices_after_manifold_cleanup": int(len(cut_ring))}}}








def enforce_authored_cut_clearance(P, faces, authored_face, rings, *,
                                   x_sh, z_top, z_hip,
                                   plane_tolerance_m=0.001,
                                   derived_vertices=()):
    """Keep authored planning rows out of the declared cut-plane band.

    Exact ring vertices and every source-derived vertex are immutable.  The
    authored carrier must leave each cut plane immediately instead of leaving
    a nearly coplanar sub-ring sliver.  Any derived face still inside the band
    is reported for G4 to refuse; source authority is never repaired by moving
    it here.
    """
    P = np.asarray(P, float).copy()
    F = np.asarray(faces, dtype=np.int64)
    authored = np.asarray(authored_face, bool)
    clearance = float(plane_tolerance_m) * 1.1
    upper = set(map(int, rings["upper-girdle"]["loop"]))
    hips = (set(map(int, rings["hip-left"]["loop"])) |
            set(map(int, rings["hip-right"]["loop"])))
    derived = set(map(int, derived_vertices))
    definitions = (
        ("upper-z", upper, lambda q: q[:, 2] - z_top,
         lambda ids: P.__setitem__((ids, 2), z_top - clearance)),
        ("shoulder-left", upper, lambda q: q[:, 0] - x_sh,
         lambda ids: P.__setitem__((ids, 0), x_sh - clearance)),
        ("shoulder-right", upper, lambda q: -q[:, 0] - x_sh,
         lambda ids: P.__setitem__((ids, 0), -x_sh + clearance)),
        ("hip", hips, lambda q: z_hip - q[:, 2],
         lambda ids: P.__setitem__((ids, 2), z_hip + clearance)),
    )
    moved = set()
    derived_faces = set()
    by_plane = {}
    for name, loop, signed_distance, move_inside in definitions:
        authored_vertices = set()
        derived_count = 0
        for fi, face in enumerate(F):
            if float(np.max(np.abs(signed_distance(P[face])))) > plane_tolerance_m:
                continue
            if set(map(int, face)).issubset(loop):
                continue
            if authored[fi]:
                authored_vertices.update(
                    int(v) for v in face
                    if int(v) not in loop and int(v) not in derived)
            else:
                derived_faces.add(int(fi)); derived_count += 1
        if authored_vertices:
            ids = np.asarray(sorted(authored_vertices), dtype=np.int64)
            move_inside(ids)
            moved.update(map(int, ids))
        by_plane[name] = {
            "moved_authored_vertices": int(len(authored_vertices)),
            "remaining_derived_faces": int(derived_count),
        }
    return P, {
        "method": "plan-time authored cut clearance; exact rings and source-derived vertices immutable",
        "plane_tolerance_mm": float(plane_tolerance_m * 1000.0),
        "clearance_mm": float(clearance * 1000.0),
        "moved_authored_vertices": int(len(moved)),
        "remaining_derived_cut_plane_faces": int(len(derived_faces)),
        "planes": by_plane,
    }


def zone_report(P, F, authored_face, *, waistband_z=None,
                tail_center=None, tail_radius=None, tail_socket_vertices=(),
                tail_socket_base_loop=(), tail_root_loop=()):
    """Partition authored faces without inventing garments on the new source.

    Shorts are the only garment in the approved source.  Authored faces below
    their waistband are the sole AUTHORED_UNDER_GARMENT region.  Any narrow
    band needed to meet a component cut is reported as an interface transition
    and may never be described as hidden by a vest, cape, harness or necklace.
    """
    from factory.avatar import c5_torso

    cen = P[F].mean(1)
    area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    if waistband_z is None:
        raise RuntimeError("source-bound waistband_z is required for authored-zone classification")
    if (tail_center is None) != (tail_radius is None):
        raise RuntimeError("tail_center and tail_radius must be supplied together")
    tc = None if tail_center is None else np.asarray(tail_center, float)
    tr = None if tail_radius is None else float(tail_radius)

    socket_vertices = set(map(int, tail_socket_vertices))
    socket_base = set(map(int, tail_socket_base_loop))
    socket_interior = socket_vertices - socket_base
    socket_face = np.array([
        bool(socket_interior) and
        all(int(v) in socket_vertices for v in face) and
        any(int(v) in socket_interior for v in face)
        for face in F], bool)

    def tail_socket(c):
        return (not socket_vertices and tc is not None and
                np.linalg.norm((c - tc)[[0, 2]]) <= tr * 1.55 and
                c[1] >= tc[1] - 0.13)

    rules = (("tail_socket", "AUTHORED_SOCKET", tail_socket),
             ("under_shorts", "AUTHORED_UNDER_GARMENT", lambda c: c[2] < waistband_z),
             ("component_interface_transition", "AUTHORED_INTERFACE_TRANSITION", lambda c: True))
    zones = {n: [] for n, _status, _rule in rules}
    for i in np.where(authored_face)[0]:
        if socket_face[i]:
            zones["tail_socket"].append(i)
            continue
        for n, _status, r in rules:
            if n == "tail_socket" and socket_vertices:
                continue
            if r(cen[i]):
                zones[n].append(i)
                break
    out = []
    statuses = {n: status for n, status, _rule in rules}
    for n, ids in zones.items():
        if ids:
            pts = P[F[ids]].reshape(-1, 3)
            row = {"zone": n, "status": statuses[n], "tris": len(ids), "area_m2": round(float(area[ids].sum()), 5),
                        "bounds_m": {"min": [round(float(x), 4) for x in pts.min(0)], "max": [round(float(x), 4) for x in pts.max(0)]},
                        "method": ("carrier lofted from derived skin; source has shorts here, so hidden anatomy is a declared reference gap"
                                   if statuses[n] == "AUTHORED_UNDER_GARMENT" else
                                   "narrow construction band meeting a component interface; not garment-hidden anatomy")}
            if n == "tail_socket":
                # The approved source has a tail surface, not hidden socket
                # anatomy.  The socket is therefore authored attachment
                # geometry.  Judge the join to its adjoining authored skin by
                # continuity rather than pretending it was shrink-wrapped.
                selected = set(ids)
                edge_faces = {}
                normals = np.cross(P[F[:, 1]] - P[F[:, 0]],
                                   P[F[:, 2]] - P[F[:, 0]])
                normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
                for fi, face in enumerate(F):
                    for a, b in zip(face, np.roll(face, -1)):
                        edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
                angles = []
                for incident in edge_faces.values():
                    if len(incident) != 2:
                        continue
                    inside = [fi in selected for fi in incident]
                    if inside[0] == inside[1]:
                        continue
                    angles.append(float(np.degrees(np.arccos(np.clip(
                        normals[incident[0]] @ normals[incident[1]], -1.0, 1.0)))))
                row["method"] = (
                    "authored tail attachment socket; the source supplies a tail, "
                    "not hidden socket anatomy")
                row["continuity"] = {
                    "boundary_edges": len(angles),
                    "dihedral_p95_deg": (round(float(np.percentile(angles, 95)), 6)
                                          if angles else None),
                    "dihedral_max_deg": (round(float(max(angles)), 6)
                                          if angles else None),
                    "status": "MEASURED_REPORT_ONLY",
                }
                base_loop = set(map(int, tail_socket_base_loop))
                tail_loop = list(map(int, tail_root_loop))
                tail_edges = {tuple(sorted((a, b))) for a, b in
                              zip(tail_loop, tail_loop[1:] + tail_loop[:1])}
                boundary_edges = []
                for edge, incident in edge_faces.items():
                    if len(incident) == 1 and incident[0] in selected:
                        boundary_edges.append(edge)
                non_ring = [edge for edge in boundary_edges
                            if edge not in tail_edges]
                planarity = (c5_torso.planar_dev_mm(P[tail_loop])
                              if tail_loop else None)
                interior = sorted(socket_vertices - base_loop - set(tail_loop))
                pelvis_faces = [face for fi, face in enumerate(F)
                                if fi not in selected and
                                not (set(map(int, face)) & base_loop)]
                clearance = None
                if interior and pelvis_faces:
                    surface = SourceSurface(P, np.asarray(pelvis_faces, np.int64))
                    _closest, distance, _face = surface.closest(
                        P[np.asarray(interior, np.int64)], k=48)
                    clearance = float(distance.min() * 1000.0)
                row["socket_gate"] = {
                    "status": "AUTHORED_SOCKET",
                    "ring_planarity_mm": planarity,
                    "collar_dihedral_p95_deg": row["continuity"]["dihedral_p95_deg"],
                    "non_ring_boundary_edges": len(non_ring),
                    "pelvis_clearance_mm": clearance,
                }
            out.append(row)
    der = np.where(~authored_face)[0]
    derived = {"status": "SOURCE_SURFACE_RETOPOLOGY", "tris": int(len(der)),
               "area_m2": round(float(area[der].sum()), 5), "bounds_m": None}
    if len(der):
        pts = P[F[der]].reshape(-1, 3)
        derived["bounds_m"] = {"min": [round(float(x), 4) for x in pts.min(0)],
                               "max": [round(float(x), 4) for x in pts.max(0)]}
    return {"zones": out, "derived_exposed": derived,
            "total_area_m2": round(float(area.sum()), 5)}
def expand_source_face_ring(vertices, faces, construction_face_ids, rings=1):
    """Return a compact bake-only mesh expanded by exact edge-adjacent rings.

    The construction face ids are retained separately so extending ray support
    cannot silently widen source-derived geometry authority.
    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces, dtype=np.int64)
    construction = np.unique(np.asarray(construction_face_ids, dtype=np.int64))
    if np.any(construction < 0) or np.any(construction >= len(faces)):
        raise ValueError("construction face id outside source mesh")
    edge_faces = {}
    for fi, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
    adjacent = [set() for _ in faces]
    for linked in edge_faces.values():
        if len(linked) == 2:
            a, b = linked
            adjacent[a].add(b); adjacent[b].add(a)
    selected = set(map(int, construction))
    frontier = set(selected)
    for _ in range(int(rings)):
        frontier = {n for fi in frontier for n in adjacent[fi]} - selected
        selected.update(frontier)
    selected = np.asarray(sorted(selected), dtype=np.int64)
    source_faces = faces[selected]
    used = np.unique(source_faces.ravel())
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return {
        "V": vertices[used], "F": remap[source_faces],
        "source_face_ids": selected,
        "construction_face_ids": construction,
        "rings": int(rings),
    }

