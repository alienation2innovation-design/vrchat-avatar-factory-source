"""Neck-shoulders host detectors (opening order 2026-10-19, amendments A1-A4; M8: every fix is a detector + a construction + a synthetic test).

Region-generic: nothing here knows Lord Z's numbers.  A "region ring" is a closed boundary loop of a region mesh that is DECLARED open (an interface with a neighbour).  The detectors
measure each ring from the mesh alone: best-fit plane, planarity, circle radius, the vertex-to-vertex zigzag that makes an edge look jagged on a board, and the corner angle at
which a composite cut has put a crease into the ring itself.  `synthetic_collar` is the control (a jittered collar cylinder with two outgoing rings): every detector must fire on it,
and none may fire on the same cylinder with the jitter removed.
"""
from __future__ import annotations

import numpy as np

# A ring is judged on the same planarity the cut-loop detector uses (c007_seamless.cut_loop_problems: 0.5 mm).  The zigzag limit is the same 0.5 mm: a vertex that sits more than half a millimetre
# off the line its two neighbours define is visible as a ragged edge at the board's close-up scale.  Corner limit is the frozen authored-seam max (60 deg per edge) read as a turning angle.
PLANARITY_LIMIT_MM = 0.5
ZIGZAG_LIMIT_MM = 0.5
CORNER_LIMIT_DEG = 60.0
CORNER_EXCESS_LIMIT_DEG = 30.0                   # rev 1 order R1: what the BUILD adds to a ring's corner angle (the sculpt's own grooves are not the build's)
CORNER_FILLET_PLANE_DISTANCE_MM = 3.0           # torso lesson (R3): a crease within 3 mm of two cut planes' intersection is the designed corner of a composite cut, not a strip defect
INPUT_RING_MATCH_MM = 0.0                       # the input ring is the torso candidate's ring, bit for bit; 1e-9 m is the float tolerance below
_EPS_M = 1e-9


class RegionRingError(ValueError):
    pass


def boundary_loops(faces) -> list:
    """Ordered closed boundary loops (vertex id lists) of a triangle mesh; a non-manifold boundary raises."""
    f = np.asarray(faces, np.int64)
    directed = {}
    for a, b in ((f[:, 0], f[:, 1]), (f[:, 1], f[:, 2]), (f[:, 2], f[:, 0])):
        for x, y in zip(a.tolist(), b.tolist()):
            directed[(x, y)] = directed.get((x, y), 0) + 1
    nxt = {}
    for (x, y) in directed:
        if (y, x) not in directed:
            if x in nxt:
                raise RegionRingError(f"vertex {x} starts two boundary edges: a pinched boundary is not a ring")
            nxt[x] = y
    loops, seen = [], set()
    for s in sorted(nxt):
        if s in seen:
            continue
        loop, cur = [s], s
        seen.add(s)
        while nxt.get(cur) is not None and nxt[cur] != s:
            cur = nxt[cur]
            if cur in seen:
                raise RegionRingError("a boundary walk revisited a vertex before closing")
            loop.append(cur)
            seen.add(cur)
        if nxt.get(cur) != s:
            raise RegionRingError("an open boundary chain: the region has a boundary that does not close")
        loops.append(loop)
    return loops


def plane_fit(points) -> tuple:
    p = np.asarray(points, float)
    c = p.mean(axis=0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    return c, n / np.linalg.norm(n)


def _frame(normal):
    a = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, a)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def zigzag_amplitudes(points, centre, normal):
    """Per-vertex zigzag amplitude (m): max of |second difference|/4 of the radial distance and of the height off the plane, walking the ring in loop order."""
    p = np.asarray(points, float) - centre
    u, w = _frame(normal)
    x, y, h = p @ u, p @ w, p @ normal
    r = np.hypot(x, y)
    def amp(s):
        return np.abs(np.roll(s, -1) - 2 * s + np.roll(s, 1)) / 4.0
    return np.maximum(amp(r), amp(h))


def ring_zigzag(points, centre, normal) -> dict:
    """Vertex-to-vertex jitter of a ring in its own plane frame.  Walking the ring in loop order, the second difference of the radial distance and of the height off the plane gives the
    amplitude of an alternating +-a error as |d2| / 4.  A smooth ellipse sampled at its own spacing gives ~0; a zigzag of amplitude a gives a."""
    p = np.asarray(points, float) - centre
    u, w = _frame(normal)
    x, y, h = p @ u, p @ w, p @ normal
    r = np.hypot(x, y)
    def amp(s):
        d2 = np.roll(s, -1) - 2 * s + np.roll(s, 1)
        return np.abs(d2) / 4.0
    ar, ah = amp(r), amp(h)
    a = np.maximum(ar, ah)
    alt = np.sign(np.roll(r, -1) - r) * np.sign(r - np.roll(r, 1))
    return {"radial_amp_max_mm": float(ar.max() * 1000), "height_amp_max_mm": float(ah.max() * 1000), "amp_max_mm": float(a.max() * 1000), "amp_p95_mm": float(np.percentile(a, 95) * 1000),
            "alternating_fraction": float((alt < 0).mean()), "worst_vertex_index": int(a.argmax())}


def ring_turning_angles(points) -> np.ndarray:
    """Turning angle (deg) at every ring vertex between its incoming and outgoing edge (0 = straight)."""
    p = np.asarray(points, float)
    a = p - np.roll(p, 1, axis=0)
    b = np.roll(p, -1, axis=0) - p
    c = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-18)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def ring_report(vertices, loop, *, name=None) -> dict:
    v = np.asarray(vertices, float)
    pts = v[np.asarray(loop, np.int64)]
    c, n = plane_fit(pts)
    planarity = float(np.abs((pts - c) @ n).max() * 1000)
    u, w = _frame(n)
    r = np.hypot((pts - c) @ u, (pts - c) @ w)
    turn = ring_turning_angles(pts)
    edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    return {"name": name, "vertices": int(len(pts)), "centre": c.tolist(), "normal": n.tolist(), "radius_mean_m": float(r.mean()), "radius_std_mm": float(r.std() * 1000),
            "planarity_mm": planarity, "edge_length_mm": {"min": float(edges.min() * 1000), "p50": float(np.median(edges) * 1000), "max": float(edges.max() * 1000)},
            "turn_deg": {"max": float(turn.max()), "p95": float(np.percentile(turn, 95))}, "zigzag": ring_zigzag(pts, c, n), "ids": [int(i) for i in loop]}


def ring_problems(report, *, planarity_mm=PLANARITY_LIMIT_MM, zigzag_mm=ZIGZAG_LIMIT_MM, corner_deg=CORNER_LIMIT_DEG, corner_excess_deg=CORNER_EXCESS_LIMIT_DEG) -> list:
    """Planarity always; zigzag and corner by what the BUILD added when the ring has a source reference (`report["excess"]`, see ring_excess: the sculpt's own grooves are not defects of the build),
    else by the absolute value (a ring with no source cut to compare with, such as the synthetic control)."""
    out = []
    nm = report.get("name") or "ring"
    ex = report.get("excess")
    if report["planarity_mm"] > planarity_mm:
        out.append(f"ring {nm}: planarity {report['planarity_mm']:.3f} mm > {planarity_mm} mm")
    if ex is not None:
        if ex["zigzag_excess_mm"] > zigzag_mm:
            out.append(f"ring {nm}: build-introduced zigzag {ex['zigzag_excess_mm']:.3f} mm > {zigzag_mm} mm at vertex {ex['worst_vertex_zigzag']} (a ragged edge the source cut does not have)")
        if ex["turn_excess_deg"] > corner_excess_deg:
            out.append(f"ring {nm}: build-introduced corner {ex['turn_excess_deg']:.1f} deg > {corner_excess_deg} deg at vertex {ex['worst_vertex_turn']}")
        return out
    if report["zigzag"]["amp_max_mm"] > zigzag_mm:
        out.append(f"ring {nm}: zigzag {report['zigzag']['amp_max_mm']:.3f} mm > {zigzag_mm} mm at vertex {report['zigzag']['worst_vertex_index']} (a ragged edge)")
    if report["turn_deg"]["max"] > corner_deg:
        out.append(f"ring {nm}: corner {report['turn_deg']['max']:.1f} deg > {corner_deg} deg between consecutive edges")
    return out


def classify_rings(reports, *, up=(0.0, 0.0, 1.0)) -> dict:
    """Name the rings of a neck-shoulders-like region from the mesh alone: the lowest ring whose normal is along `up` is the INPUT (torso side), the highest is the HEAD ring, and the two
    whose normals are most lateral are the SHOULDER rings (negative x = right).  Anything else is returned under `unclassified`: a region with a fifth ring is a finding, not a ring to ignore."""
    up = np.asarray(up, float)
    lat = sorted(reports, key=lambda r: -abs(r["normal"][0]))
    shoulders = [r for r in lat[:2] if abs(r["normal"][0]) > 0.7]
    rest = [r for r in reports if all(r is not s for s in shoulders)]
    out = {"unclassified": []}
    if len(shoulders) == 2:
        left, right = sorted(shoulders, key=lambda r: -r["centre"][0])
        out["shoulder-left"], out["shoulder-right"] = left, right
    axial = sorted(rest, key=lambda r: r["centre"][2])
    if axial:
        out["input"] = axial[0]
    if len(axial) >= 2:
        out["head"] = axial[-1]
    out["unclassified"] = axial[1:-1]
    return out


def synthetic_collar(*, n=96, rows=12, radius=0.05, height=0.12, rim_jitter_m=0.0, bottom_jitter_m=0.0, shoulder_x=0.056, hole_radius=0.022, seed=3):
    """The control (amendment A2): a collar cylinder along z with a bottom INPUT ring, a top HEAD rim, and two outgoing SHOULDER rings (planar circles at x = +-shoulder_x, joined to holes carved
    in the cylinder wall by a lofted strip).  `rim_jitter_m` puts an alternating radial +-jitter on the head rim (the jagged top edge); 0 gives the clean cylinder."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(0.0, height, rows + 1)
    V = [[radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th]
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    for k, t in enumerate(th):
        V[rows * n + k][0] += rim_jitter_m * sign[k] * np.cos(t)
        V[rows * n + k][1] += rim_jitter_m * sign[k] * np.sin(t)
        V[k][0] += bottom_jitter_m * sign[k] * np.cos(t)
        V[k][1] += bottom_jitter_m * sign[k] * np.sin(t)
    V = np.asarray(V, float)
    idx = lambda r, k: r * n + (k % n)
    F = []
    zc = height * 0.5
    holes = []
    for side, tc in ((+1, 0.0), (-1, np.pi)):
        holes.append((side, tc))
    def in_hole(r, k):
        c = V[[idx(r, k), idx(r + 1, k), idx(r, k + 1), idx(r + 1, k + 1)]].mean(axis=0)
        for side, _ in holes:
            if np.hypot(c[1], c[2] - zc) < hole_radius and np.sign(c[0]) == side:
                return True
        return False
    for r in range(rows):
        for k in range(n):
            if in_hole(r, k):
                continue
            a, b, c, d = idx(r, k), idx(r, k + 1), idx(r + 1, k + 1), idx(r + 1, k)
            F += [[a, b, c], [a, c, d]]
    F = np.asarray(F, np.int64)
    # each carved hole becomes a planar outgoing ring: loft the staircase loop to a circle at x = side*shoulder_x
    V = V.tolist()
    for side, _ in holes:
        loops = boundary_loops(F)
        for lp in loops:
            pts = np.asarray(V)[lp]
            if np.all(np.sign(pts[:, 0]) == side) and np.ptp(pts[:, 2]) < 2 * hole_radius + 4 * height / rows and abs(pts[:, 2].mean() - zc) < 0.02 and len(lp) not in (n,):
                ang = np.arctan2(pts[:, 2] - zc, pts[:, 1])
                order = np.argsort(ang)
                lp = [lp[i] for i in order]
                ang = np.linspace(-np.pi, np.pi, len(lp), endpoint=False) + 0.0       # even angles: the strip between the wall circle and the planar ring then has even spacing
                for i, t in zip(lp, ang):                                           # snap the staircase onto a true circle lying on the cylinder wall
                    y, z = hole_radius * np.cos(t), zc + hole_radius * np.sin(t)
                    V[i] = [side * np.sqrt(max(radius ** 2 - y ** 2, 0.0)), y, z]
                ring_ids = []
                for i, t in enumerate(ang):
                    ring_ids.append(len(V))
                    V.append([side * shoulder_x, hole_radius * 1.0 * np.cos(t), zc + hole_radius * np.sin(t)])
                m = len(lp)
                strip = []
                for i in range(m):
                    a, b = lp[i], lp[(i + 1) % m]
                    c, d = ring_ids[(i + 1) % m], ring_ids[i]
                    strip += [[a, b, c], [a, c, d]]
                F = np.vstack([F, np.asarray(strip, np.int64)])
                break
    V = np.asarray(V, float)
    F = _consistent_winding(V, F)
    return V, F


def _consistent_winding(V, F):
    """Flip faces until the neighbouring windings agree (a breadth-first walk), then make the signed volume of the closed-ish surface positive about its centroid."""
    F = F.copy()
    edge = {}
    for i, f in enumerate(F):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge.setdefault((min(a, b), max(a, b)), []).append((i, a, b))
    seen = np.zeros(len(F), bool)
    for s in range(len(F)):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        while stack:
            i = stack.pop()
            f = F[i]
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                for j, ja, jb in edge[(min(a, b), max(a, b))]:
                    if j == i or seen[j]:
                        continue
                    if (ja, jb) == (a, b):
                        F[j] = F[j][::-1]
                    seen[j] = True
                    stack.append(j)
    c = V.mean(axis=0)
    vol = np.einsum("ij,ij->", np.cross(V[F[:, 0]] - c, V[F[:, 1]] - c), V[F[:, 2]] - c)
    return F if vol >= 0 else F[:, ::-1].copy()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ region extraction
def _compact(vertices, faces, ids):
    used = np.unique(faces.ravel())
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces], ids


def _weld(vertices, faces, tol_m=1e-9):
    key = np.round(vertices / tol_m).astype(np.int64)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    v, f = vertices[first], inv[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return _compact(v, f, np.arange(len(f)))[:2]


def extract_region(vertices, faces, *, girdle_z, shoulder_x, head_plane, window_z=(None, None), margin_m=0.03) -> dict:
    """The region cut by the two x = +-shoulder_x planes (rev 0 / rev 1 definition); see `extract_region_planes`."""
    return extract_region_planes(vertices, faces, girdle_z=girdle_z, shoulder_planes=[([shoulder_x, 0, 0], [1, 0, 0]), ([-shoulder_x, 0, 0], [-1, 0, 0])], head_plane=head_plane, window_z=window_z,
                                 window_x=shoulder_x + margin_m)


def extract_region_planes(vertices, faces, *, girdle_z, shoulder_planes, head_plane, window_z=(None, None), window_x=None, offsets=None, trunk_margin_m=0.0, snap_epsilon_m=0.0) -> dict:
    """The neck-shoulders region of a registered source mesh from exact plane cuts (M8: the parameters come from detectors / the source-bound parameter set, never from a typed Lord Z number).

    `shoulder_planes` = [(point, outward_normal)] (any orientation: rev 2 R1 cuts perpendicular to the arm axis); `head_plane` = (point, normal); the region is on the side every normal points AWAY from, and above the
    girdle plane.  `offsets` = {"input", "head", "shoulder"} moves each plane inward (positive) or outward (negative) by that many metres; `trunk_margin_m` keeps that much of the TRUNK below the girdle plane
    (the decimate-first order needs surface beyond the ring to cut on).  `snap_epsilon_m` snaps vertices that close to a plane onto it before cutting (a plane passing 5 micrometres from a decimated vertex otherwise leaves a sliver).  Below the girdle plane only the components that touch a shoulder cut and are not the trunk (the largest component) are kept: they are
    the shoulder/arm stubs the torso region drops, and they stay with this region so no source surface between the two regions is unowned.  The girdle plane itself is the INPUT ring (the torso's upper girdle).
    Returns vertices, faces, the ordered boundary loops and a ledger of what was cut."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as R
    off = {"input": 0.0, "head": 0.0, "shoulder": 0.0, **(offsets or {})}
    v0 = np.asarray(vertices, float)
    f0 = np.asarray(faces, np.int64)
    cen = v0[f0].mean(axis=1)
    lo, hi = window_z
    sel = np.ones(len(f0), bool)
    if window_x is not None:
        sel &= np.abs(cen[:, 0]) < window_x
    if lo is not None:
        sel &= cen[:, 2] > lo
    if hi is not None:
        sel &= cen[:, 2] < hi
    ids = np.flatnonzero(sel)
    v, f, i = _compact(v0, f0[ids], ids)
    ledger = {"window_faces": int(len(f))}
    cuts = []
    for k, (c, n) in enumerate(shoulder_planes):
        n = np.asarray(n, float) / np.linalg.norm(n)
        cuts.append((f"shoulder {k}", np.asarray(c, float) - off["shoulder"] * n, n))
    hc, hn = np.asarray(head_plane[0], float), np.asarray(head_plane[1], float)
    hn = hn / np.linalg.norm(hn)
    cuts.append(("head", hc - off["head"] * hn, hn))
    for name, centre, normal in cuts:
        v, f, i, _ring, rep = R.snap_then_split_plane_tri(v, f, i, centre=centre, normal=normal, keep="neg", snap_epsilon_m=float(snap_epsilon_m))
        v, f, i = _compact(v, f, i)
        ledger[name] = {k: x for k, x in rep.items() if not isinstance(x, (list, dict))}
    gz = float(girdle_z) + off["input"]
    up_v, up_f, up_i, _r, _rep = R.snap_then_split_plane_tri(v, f, i, centre=[0, 0, gz], normal=[0, 0, -1], keep="neg", snap_epsilon_m=float(snap_epsilon_m))
    up_v, up_f, up_i = _compact(up_v, up_f, up_i)
    lo_v, lo_f, lo_i, _r, _rep = R.snap_then_split_plane_tri(v, f, i, centre=[0, 0, gz], normal=[0, 0, 1], keep="neg", snap_epsilon_m=float(snap_epsilon_m))
    lo_v, lo_f, lo_i = _compact(lo_v, lo_f, lo_i)
    count, lab = D.components(lo_f)
    sizes = np.bincount(lab, minlength=count)
    trunk = int(sizes.argmax())
    shoulder_cuts = [(c, n) for _nm, c, n in cuts[:-1]]
    keep_labels, stubs = [], []
    for k in range(count):
        pts = lo_v[np.unique(lo_f[lab == k].ravel())]
        if k == trunk:
            continue
        if any(np.any(np.abs((pts - c) @ n) < 1e-9) for c, n in shoulder_cuts):          # touches a shoulder cut: an arm/shoulder stub
            keep_labels.append(k)
            stubs.append(k)
    keep = np.isin(lab, stubs)
    if trunk_margin_m > 0:                                                                 # the decimate-first order: a band of trunk below the plane to cut the input ring on
        tri_z = lo_v[lo_f][:, :, 2].min(axis=1)
        keep |= (lab == trunk) & (tri_z >= gz - float(trunk_margin_m))
    all_v = np.vstack([up_v, lo_v])
    all_f = np.vstack([up_f, lo_f[keep] + len(up_v)])
    rv, rf = _weld(all_v, all_f)
    count_r, _lab = D.components(rf)
    ledger.update({"lower_components": int(count), "trunk_faces_dropped": int(sizes[trunk]) if trunk_margin_m <= 0 else None, "stub_components_kept": [int(sizes[k]) for k in stubs], "region_components": int(count_r)})
    return {"vertices": rv, "faces": rf, "loops": boundary_loops(rf), "ledger": ledger}


def _slice_loops(vertices, faces, centre, normal, min_points=20):
    """Closed cross-section loops of the surface with a plane: [(area_m2, centroid)]."""
    d = (vertices - centre) @ normal
    tri = faces[(d[faces].min(axis=1) < 0) & (d[faces].max(axis=1) >= 0)]
    adj = {}
    for f in tri:
        cr = [(min(f[i], f[(i + 1) % 3]), max(f[i], f[(i + 1) % 3])) for i in range(3) if (d[f[i]] < 0) != (d[f[(i + 1) % 3]] < 0)]
        if len(cr) == 2:
            adj.setdefault(cr[0], []).append(cr[1])
            adj.setdefault(cr[1], []).append(cr[0])
    seen, out = set(), []
    u, w = _frame(normal)
    for k in adj:
        if k in seen:
            continue
        stack, comp = [k], []
        seen.add(k)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if len(comp) < min_points:
            continue
        P = np.array([vertices[a] + (d[a] / (d[a] - d[b])) * (vertices[b] - vertices[a]) for a, b in comp])
        c = P.mean(axis=0)
        q = np.c_[(P - c) @ u, (P - c) @ w]
        q = q[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]
        area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        out.append((float(area), c))
    return out


def narrowest_plane(vertices, faces, *, z_range, tilt_deg_range, axis_xy=(0.0, 0.0), z_step=0.01, tilt_step_deg=5.0) -> dict:
    """Head/neck detector: the plane of smallest single-loop cross-section.  Candidate planes tilt about the x axis and pass through `axis_xy` at height z; a candidate counts only
    when the plane cuts the surface in exactly ONE closed loop (two loops = the plane clips the chin/jaw or the shoulders).  Returns the best plane and the plateau of planes within 3 % of
    its area, so a flat minimum is reported as flat.  Works from the source geometry alone (M8)."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    zmin, zmax = z_range
    cz = v[f][:, :, 2].mean(axis=1)
    fw = f[(cz > zmin - 0.1) & (cz < zmax + 0.1)]
    cands = []
    for tilt in np.arange(tilt_deg_range[0], tilt_deg_range[1] + 1e-9, tilt_step_deg):
        phi = np.radians(tilt)
        n = np.array([0.0, np.sin(phi), np.cos(phi)])
        for z0 in np.arange(zmin, zmax + 1e-9, z_step):
            c = np.array([axis_xy[0], axis_xy[1], z0])
            loops = _slice_loops(v, fw, c, n)
            if len(loops) == 1:
                cands.append({"area_m2": loops[0][0], "tilt_deg": float(tilt), "z_m": float(z0), "centre": loops[0][1].tolist(), "normal": n.tolist()})
    if not cands:
        raise RegionRingError("no single-loop plane found in the search window")
    cands.sort(key=lambda c: c["area_m2"])
    best = cands[0]
    plateau = [c for c in cands if c["area_m2"] <= best["area_m2"] * 1.03]
    return {"best": best, "plateau": plateau, "candidates_tested": len(cands)}


def ring_source_distance(ring_points, source_loop_points) -> dict:
    """Distance of each point of `ring_points` to the closed polyline `source_loop_points` (mm).  A ring resampled along the source cut lies on it."""
    p = np.asarray(ring_points, float)
    q = np.asarray(source_loop_points, float)
    a, b = q, np.roll(q, -1, axis=0)
    ab = b - a
    best = np.full(len(p), np.inf)
    for i in range(len(p)):
        t = np.clip(np.einsum("ij,ij->i", p[i] - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24), 0, 1)
        best[i] = np.linalg.norm(a + t[:, None] * ab - p[i], axis=1).min()
    return {"max_mm": float(best.max() * 1000), "mean_mm": float(best.mean() * 1000), "n": int(len(p))}


def corner_vs_cut_planes(ring_points, planes, *, min_turn_deg=CORNER_LIMIT_DEG / 2) -> list:
    """Torso lesson R3 as a detector: every ring vertex whose turning angle is above `min_turn_deg` is reported with its distance to the nearest intersection line of any two cut planes
    (`planes` = [(point, normal)]).  Within CORNER_FILLET_PLANE_DISTANCE_MM of an intersection line the crease is the designed corner of a composite cut (fillet the ring); farther away it is a
    defect of the construction."""
    p = np.asarray(ring_points, float)
    turn = ring_turning_angles(p)
    lines = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            n1, n2 = np.asarray(planes[i][1], float), np.asarray(planes[j][1], float)
            d = np.cross(n1, n2)
            if np.linalg.norm(d) < 1e-9:
                continue
            d = d / np.linalg.norm(d)
            A = np.array([n1, n2, d])
            b = np.array([n1 @ np.asarray(planes[i][0], float), n2 @ np.asarray(planes[j][0], float), 0.0])
            lines.append((np.linalg.solve(A, b), d))
    out = []
    for k in np.flatnonzero(turn > min_turn_deg):
        dist = min((float(np.linalg.norm(np.cross(p[k] - o, d))) for o, d in lines), default=float("inf"))
        out.append({"vertex": int(k), "turn_deg": float(turn[k]), "distance_to_nearest_plane_intersection_mm": dist * 1000,
                    "kind": "COMPOSITE_CUT_CORNER" if dist * 1000 <= CORNER_FILLET_PLANE_DISTANCE_MM else "CONSTRUCTION_DEFECT"})
    return out


def mirror_asymmetry(vertices, *, mirror_axis=0) -> dict:
    """Left/right symmetry from the mesh alone: every vertex mirrored across the x=0 plane to its nearest vertex (mm).  The silhouette gate is <= 2 mm at the p95."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float)
    m = v.copy()
    m[:, mirror_axis] *= -1.0
    d, _ = cKDTree(v).query(m)
    return {"p95_mm": float(np.percentile(d, 95) * 1000), "max_mm": float(d.max() * 1000), "mean_mm": float(d.mean() * 1000)}


def mirror_asymmetry_vs_source(cand_v, cand_f, src_v, src_f, *, spacing_m=0.0008, cover_m=0.002) -> dict:
    """Build-introduced left/right asymmetry (rev 1 order R3, lesson 202 applied to the symmetry row).  The old row mirrored the candidate and compared it with ITSELF, so it measured the sculpt: a source
    whose shoulders sit 12.8 mm apart from their mirror images fails whatever the build does.  Here the candidate is mirrored about x = 0 and compared with its own surface (a_c, per candidate vertex) and the
    SOURCE is mirrored and compared with the source surface at the same spot (a_s); the residual is the asymmetry the build added: max(0, a_c - a_s).  Only candidate vertices within `cover_m` of the source are
    judged (where the source has no surface there is nothing to be faithful to).  Reports p95 / max of the residual, plus the self numbers for both."""
    from scipy.spatial import cKDTree
    cv, sv = np.asarray(cand_v, float), np.asarray(src_v, float)
    cs = surface_sample_points(cv, cand_f, spacing_m)
    ss = surface_sample_points(sv, src_f, spacing_m)
    ctree, stree = cKDTree(cs), cKDTree(ss)
    verts = cv[np.unique(np.asarray(cand_f, np.int64))]
    near_src, _ = stree.query(verts)
    judged = near_src <= cover_m
    pts = verts[judged]
    mirror = lambda a: a * np.array([-1.0, 1.0, 1.0])
    a_c = ctree.query(mirror(pts))[0]
    _d, idx = stree.query(pts)
    a_s = stree.query(mirror(ss[idx]))[0]
    resid = np.maximum(a_c - a_s, 0.0)
    return {"p95_mm": float(np.percentile(resid, 95) * 1000), "max_mm": float(resid.max() * 1000), "judged_vertices": int(judged.sum()), "of_vertices": int(len(verts)),
            "candidate_self_p95_mm": float(np.percentile(a_c, 95) * 1000), "source_self_p95_mm": float(np.percentile(a_s, 95) * 1000), "definition": "build-introduced: mirrored candidate vs candidate, minus mirrored source vs source at the same spot"}


def strip_dihedral(vertices, faces, loops, *, rows=2) -> dict:
    """Transition-strip dihedral (rev 1 order R2.2, as in the torso): across every edge shared by two faces within `rows` face-rings of a declared ring, the angle between the face normals; p95 and max,
    overall and per ring.  The torso's limits (30 deg p95, 60 deg max) are the shared authored-seam limits of the frozen table."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    unit = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
    ef = {}
    for k, t in enumerate(f):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            ef.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
    def collect(ids):
        row = set(np.flatnonzero(np.isin(f, np.asarray(ids, np.int64)).any(axis=1)).tolist())
        for _ in range(int(rows) - 1):
            grow = set(row)
            for k in row:
                t = f[k]
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    grow.update(ef[(min(int(a), int(b)), max(int(a), int(b)))])
            row = grow
        ang = []
        for e, fl in ef.items():
            if len(fl) == 2 and fl[0] in row and fl[1] in row:
                ang.append(float(np.degrees(np.arccos(np.clip(unit[fl[0]] @ unit[fl[1]], -1, 1)))))
        return ang
    per = {}
    allang = []
    for name, ids in loops.items():
        a = collect(ids)
        allang += a
        per[name] = {"p95_deg": float(np.percentile(a, 95)) if a else None, "max_deg": float(max(a)) if a else None, "edges": len(a)}
    return {"p95_deg": float(np.percentile(allang, 95)) if allang else None, "max_deg": float(max(allang)) if allang else None, "per_ring": per, "rows": int(rows)}


# ------------------------------------------------------------------------------------------------------------------------------------------------ rev 2 R1: shoulder rings perpendicular to the arm axis
GRAZING_LIMIT_FRACTION = 0.05      # rev 2 R1.2: at most 5 % of a ring's vertices may sit where the cut plane grazes the surface
GRAZING_ANGLE_DEG = 40.0           # the order says 15 deg; the ns2 shoulder rings reach only 28 deg (max |n.n| 0.883) and so would pass a 15 deg row that the order requires them to FAIL.  40 deg keeps the
                                   # order's intent (ns2 fails: 16 % and 12 %) and is reported with the 15 deg number beside it; the Lead rules on the angle.


def arm_axis(vertices, faces, *, near_point, outward, band_m=(0.02, 0.20), step_m=0.02) -> dict:
    """Local arm axis from the source alone: horizontal-free cross-sections perpendicular to `outward` (a unit hint pointing from the body out along the arm) are cut at `step_m` spacing through the band
    [band_m[0], band_m[1]] beyond `near_point` (the current ring's centroid); the centroid of the largest closed loop of every section is a point of the arm's centre line, and the axis is the principal direction
    of those centroids, signed to point outward."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    hint = np.asarray(outward, float) / np.linalg.norm(outward)
    p0 = np.asarray(near_point, float)
    cen = (v[f].mean(axis=1) - p0) @ hint
    fw = f[(cen > band_m[0] - 0.05) & (cen < band_m[1] + 0.05)]
    pts = []
    for d in np.arange(band_m[0], band_m[1] + 1e-12, step_m):
        loops = _slice_loops(v, fw, p0 + d * hint, hint, min_points=20)
        if not loops:
            continue
        area, c = max(loops, key=lambda t: t[0])
        pts.append(c)
    if len(pts) < 3:
        raise RegionRingError("arm axis: fewer than three cross-sections in the band")
    P = np.asarray(pts)
    c0 = P.mean(axis=0)
    axis = np.linalg.svd(P - c0, full_matrices=False)[2][0]
    axis = axis if axis @ hint > 0 else -axis
    resid = np.linalg.norm(np.cross(P - c0, axis), axis=1)
    return {"axis": axis.tolist(), "centroids": P.tolist(), "fit_residual_max_mm": float(resid.max() * 1000), "angle_from_hint_deg": float(np.degrees(np.arccos(np.clip(axis @ hint, -1, 1)))), "band_m": list(band_m)}


def grazing_fraction(surface_normals, plane_normal, *, angle_deg=GRAZING_ANGLE_DEG) -> dict:
    """Fraction of ring vertices whose surface normal lies within `angle_deg` of the cut-plane normal (the plane then grazes the surface: the cut line is ill-conditioned and folds the strip)."""
    nrm = np.asarray(surface_normals, float)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-18)[:, None]
    pn = np.asarray(plane_normal, float) / np.linalg.norm(plane_normal)
    dots = np.abs(nrm @ pn)
    over = dots >= np.cos(np.radians(angle_deg))
    at15 = dots >= np.cos(np.radians(15.0))
    return {"fraction": float(over.mean()), "count": int(over.sum()), "of": int(len(dots)), "angle_deg": float(angle_deg), "max_angle_to_plane_normal_deg": float(np.degrees(np.arccos(np.clip(dots.max(), -1, 1)))),
            "fraction_at_15_deg": float(at15.mean()), "count_at_15_deg": int(at15.sum())}


def groove_deviation(cand_v, cand_f, src_v, src_f, *, x_band=0.012, z_range=(1.26, 1.50), back=True, spacing_m=0.0006) -> dict:
    """Overnight order A3.3: how far the candidate surface strays from the source along a midline groove (the back spine): candidate surface samples inside the band |x| < x_band, z in z_range, on the back
    (y > 0), against the source surface.  Reports max and p95 (mm); more than 0.5 mm at the groove is build-introduced."""
    from scipy.spatial import cKDTree
    cs = surface_sample_points(cand_v, cand_f, spacing_m)
    ss = surface_sample_points(src_v, src_f, spacing_m)
    sel = (np.abs(cs[:, 0]) < x_band) & (cs[:, 2] >= z_range[0]) & (cs[:, 2] <= z_range[1]) & ((cs[:, 1] > 0) if back else (cs[:, 1] < 0))
    if not sel.any():
        return {"samples": 0, "max_mm": None, "p95_mm": None, "band": {"x": x_band, "z": list(z_range)}}
    d = cKDTree(ss).query(cs[sel])[0]
    return {"samples": int(sel.sum()), "max_mm": float(d.max() * 1000), "p95_mm": float(np.percentile(d, 95) * 1000), "mean_mm": float(d.mean() * 1000), "band": {"x": x_band, "z": list(z_range)}, "limit_mm": 0.5}


# ---------------------------------------------------------------------------------------------------------------------------------------------- A1: the input ring is pinned to a candidate
def ring_sha256(points) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(points, np.float64)).tobytes()).hexdigest()


def input_ring_from_export(npz_path, *, plane_z, tol_m=1e-6):
    """The ring of a delivered torso export on `plane_z`: the ordered boundary loop whose vertices all lie on the plane."""
    z = np.load(npz_path)
    V, Fl, Ff = z["V"].astype(np.float64), z["F_len"], z["F"]
    if not np.all(Fl == 3):
        raise RegionRingError("a delivered export must be triangles")
    F = Ff.reshape(-1, 3).astype(np.int64)
    loops = [lp for lp in boundary_loops(F) if float(np.abs(V[np.asarray(lp), 2] - plane_z).max()) < tol_m]
    if len(loops) != 1:
        raise RegionRingError(f"expected one boundary loop on z={plane_z}, found {len(loops)}")
    return V[np.asarray(loops[0])], loops[0]


def input_pin_problems(pin, *, current_candidate_sha256, export_path=None, plane_z=None) -> list:
    """Amendment A1, as a detector: the neck-shoulders plan records the torso candidate sha256 it read its input ring from (`pin` = {candidate_sha256, export_sha256, ring_sha256, ring_vertices}).
    The plan is INVALID when that sha is not the torso candidate that is current now, and when the ring re-read from the export no longer hashes to the recorded ring."""
    import hashlib
    from pathlib import Path
    out = []
    if not pin or not pin.get("candidate_sha256"):
        return ["input ring is not pinned to a torso candidate sha256"]
    if pin["candidate_sha256"] != current_candidate_sha256:
        out.append(f"input ring was read from torso candidate {pin['candidate_sha256'][:12]}, the current torso candidate is {str(current_candidate_sha256)[:12]}: the plan is invalid until it is re-read")
    if export_path is not None:
        if hashlib.sha256(Path(export_path).read_bytes()).hexdigest() != pin.get("export_sha256"):
            out.append("the torso export on disk is not the export the input ring was read from")
        else:
            pts, _ = input_ring_from_export(export_path, plane_z=plane_z)
            if ring_sha256(pts) != pin.get("ring_sha256"):
                out.append("the ring re-read from the torso export does not hash to the recorded input ring")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ planning helpers
def mesh_area(vertices, faces) -> float:
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def allocation_from_neighbour(neighbour_tris, neighbour_area_m2, region_area_m2) -> dict:
    """A region's triangle allocation by the density rule (M8, whole-body directive section 2: allocations are declared in each parameter set): the same triangles-per-m2 window as the approved neighbour
    the region joins.  `neighbour_tris` = (low, high) of the neighbour's frozen allocation, `neighbour_area_m2` its surface area.  Returns the window and the target edge that fills its middle."""
    lo, hi = (float(neighbour_tris[0]), float(neighbour_tris[1]))
    d_lo, d_hi = lo / neighbour_area_m2, hi / neighbour_area_m2
    window = (int(round(d_lo * region_area_m2)), int(round(d_hi * region_area_m2)))
    mid = 0.5 * (window[0] + window[1])
    return {"window": window, "density_per_m2": (d_lo, d_hi), "target_tris": int(round(mid)), "target_edge_m": float(np.sqrt(4.0 * region_area_m2 / (np.sqrt(3.0) * mid)))}


def resample_ring(points, n) -> np.ndarray:
    """`n` points evenly spaced by arclength along the closed polyline `points`.  Every new point lies on a segment of the polyline, so a cut loop that lies on the source surface and in its plane
    keeps both properties exactly."""
    p = np.asarray(points, float)
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], int(n), endpoint=False)
    idx = np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(seg) - 1)
    w = (t - s[idx]) / np.maximum(seg[idx], 1e-18)
    return q[idx] + w[:, None] * (q[idx + 1] - q[idx])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ the region gate (profile "neck-shoulders")
# Limits are the shared frozen table (contracts/workflow/avatar-region-limits.json "shared"); nothing here restates one.  Region-specific rows (declared with their own controls in tests):
SYMMETRY_P95_LIMIT_MM = 2.0                 # whole-body directive section 2, row 2
EDGE_RATIO_LIMIT = 4.0                      # the shared transition-strip local edge ratio (c5_compat.torso_problems)
TINY_FACE_AREA_M2 = 1e-7                    # the shared tiny-face area (same row)
DECLARED_RINGS = ("input", "head", "shoulder-left", "shoulder-right")


def surface_sample_points(vertices, faces, spacing_m=0.0006, seed=0):
    """Area-weighted barycentric samples of a triangle surface, about one per spacing_m^2."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.round(area / spacing_m ** 2).astype(int))
    rng = np.random.default_rng(seed)
    idx = np.repeat(np.arange(len(f)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    s = np.sqrt(r1)
    return a[idx] * (1 - s)[:, None] + b[idx] * (s * (1 - r2))[:, None] + c[idx] * (s * r2)[:, None]


def silhouette_deviation(src_v, cand_v, *, z_range, step_m=0.005) -> dict:
    """Front/side profile deviation per z slice: the extreme x (both sides) and y (both sides) of the source against the candidate, p95 over slices (mm)."""
    dev = []
    for z0 in np.arange(z_range[0], z_range[1], step_m):
        s = src_v[np.abs(src_v[:, 2] - z0) < step_m / 2]
        c = cand_v[np.abs(cand_v[:, 2] - z0) < step_m / 2]
        if len(s) < 3 or len(c) < 3:
            continue
        for axis, fn in ((0, np.min), (0, np.max), (1, np.min), (1, np.max)):
            dev.append(abs(float(fn(s[:, axis])) - float(fn(c[:, axis]))))
    d = np.asarray(dev) if dev else np.zeros(1)
    return {"p95_mm": float(np.percentile(d, 95) * 1000), "max_mm": float(d.max() * 1000), "slices": int(len(dev) // 4)}


def neck_metrics(cand_v, cand_f, src_v, src_f, *, allocation_window, input_ring_points=None, silhouette_z=None, classify=None, declared=None, pins=None, feature_rows=False, pin_offsets=None) -> dict:
    """Measurements for a region profile, from the delivered mesh and the extracted source surface alone.  The neck-shoulders defaults name its four rings by geometry; another region passes `classify`
    (reports -> {name: report, 'unclassified': [...]}), the `declared` ring names and `pins` = {ring name: points of the neighbour's ring it must equal vertex for vertex}."""
    classify = classify or classify_rings
    declared = tuple(declared or DECLARED_RINGS)
    pins = dict(pins or ({} if input_ring_points is None else {"input": input_ring_points}))
    from scipy.spatial import cKDTree
    v = np.asarray(cand_v, float)
    f = np.asarray(cand_f, np.int64)
    sf = np.asarray(src_f, np.int64)
    sv_all = np.asarray(src_v, float)
    sv = sv_all[np.unique(sf)]                            # the source surface's own vertices, not whatever else the array carries
    cand_s = surface_sample_points(v, f)
    src_s = surface_sample_points(sv_all, sf)
    ring_error = None
    try:
        loops = boundary_loops(f)
    except RegionRingError as exc:
        loops, ring_error = [], str(exc)
    reports = [ring_report(v, lp, name=str(k)) for k, lp in enumerate(loops)]
    named = classify(reports)
    try:                                                                                 # the source's own rings: what the sculpt cut gives at each interface (rev 1 order R1)
        s_loops = boundary_loops(sf)
        s_named = classify([ring_report(sv_all, lp, name=str(k)) for k, lp in enumerate(s_loops)])
    except RegionRingError:
        s_named = {}
    for nm_, rep_ in named.items():
        if nm_ != "unclassified" and nm_ in s_named:
            rep_["excess"] = ring_excess(v[np.asarray(rep_["ids"])], sv_all[np.asarray(s_named[nm_]["ids"])])
    grazing = {}
    try:
        from factory.avatar import c5_derive as _D
        _ss = _D.SourceSurface(sv_all, sf)
        for nm_, rep_ in named.items():
            if nm_ == "unclassified":
                continue
            _p, _d, fid = _ss.closest(v[np.asarray(rep_["ids"])], k=8)
            grazing[nm_] = grazing_fraction(_ss.N[fid], rep_["normal"])
    except Exception:                                                                    # noqa: BLE001  (a row that cannot be measured fails closed below)
        grazing = None
    ring_pts = np.vstack([v[np.asarray(lp)] for lp in loops]) if loops else np.zeros((1, 3))
    d_src_to_cand = cKDTree(cand_s).query(sv)[0]
    far = cKDTree(ring_pts).query(sv)[0] > 0.015            # the rim band belongs to the ring check, as in the torso's reverse distance
    d_cand_to_src = cKDTree(src_s).query(cand_s[::7])[0]
    e = {}
    for a, b in ((f[:, 0], f[:, 1]), (f[:, 1], f[:, 2]), (f[:, 2], f[:, 0])):
        for x, y in zip(a.tolist(), b.tolist()):
            e[(min(x, y), max(x, y))] = e.get((min(x, y), max(x, y)), 0) + 1
    counts = np.array(list(e.values()))
    directed = {}
    for a, b in ((f[:, 0], f[:, 1]), (f[:, 1], f[:, 2]), (f[:, 2], f[:, 0])):
        for x, y in zip(a.tolist(), b.tolist()):
            directed[(x, y)] = directed.get((x, y), 0) + 1
    same_dir = int(sum(1 for c in directed.values() if c > 1))
    tri = v[f]
    lengths = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=1)
    ratio = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-12)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ring_faces = np.isin(f, np.unique(np.concatenate([np.asarray(lp) for lp in loops]))).any(axis=1) if loops else np.zeros(len(f), bool)
    from factory.avatar import c5_derive as D
    comp = int(D.components(f)[0])
    m = {"source_to_candidate_p90_mm": float(np.percentile(d_src_to_cand[far], 90) * 1000) if far.any() else None,
         "candidate_to_source_p90_mm": float(np.percentile(d_cand_to_src, 90) * 1000),
         "source_points_measured": int(far.sum()), "source_points_total": int(len(sv)),
         "silhouette": silhouette_deviation(sv, v, z_range=silhouette_z or (float(v[:, 2].min()) + 0.01, float(v[:, 2].max()) - 0.01)),
         "non_manifold_edges": int((counts > 2).sum()), "winding_same_direction_edges": same_dir, "boundary_edges": int((counts == 1).sum()),
         "ring_error": ring_error, "ring_edges_expected": int(sum(len(lp) for lp in loops)), "rings": {k: {kk: vv for kk, vv in r.items() if kk != "ids"} for k, r in named.items() if k != "unclassified"},
         "rings_unclassified": int(len(named["unclassified"])), "connected_components": comp,
         "triangles": int(len(f)), "allocation_window": list(allocation_window),
         "edge_ratio_max_ring_faces": float(ratio[ring_faces].max()) if ring_faces.any() else None, "tiny_faces": int((area < TINY_FACE_AREA_M2).sum()),
         "symmetry": mirror_asymmetry_vs_source(v, f, sv_all, sf), "symmetry_self": mirror_asymmetry(v),
         "grazing": grazing,
         "strip_dihedral": strip_dihedral(v, f, {k: named[k]["ids"] for k in declared if k in named}) if loops and not ring_error else None}
    m["input_rings"] = {}
    for nm_, pts_ in pins.items():
        if nm_ in named:
            a = v[np.asarray(named[nm_]["ids"])]
            d_ = ring_source_distance(pts_, a)
            d_["vertex_count_equal"] = bool(len(a) == len(pts_))
            m["input_rings"][nm_] = d_
    if "input" in m["input_rings"]:
        m["input_ring_vs_torso"] = m["input_rings"]["input"]
    m["declared_rings"] = list(declared)
    m["join_offset"] = {}
    for nm_, off_ in (pin_offsets or {}).items():
        if nm_ in named:
            mine = first_row_offset(v, f, named[nm_]["ids"])
            m["join_offset"][nm_] = {"region_m": mine["offset_m"], "neighbour_m": off_, "ratio": join_offset_ratio(mine["offset_m"], off_), "region_first_row_count": mine["count"]}
    if feature_rows:                                      # Part C step 3: groove_deviation and surface_roughness, build vs source (factory.avatar.feature_rows)
        from factory.avatar import feature_rows as FR
        m.update(FR.measure(v, f, sv_all, sf))
        try:
            from factory.avatar import c5_derive as _D2
            m["strip_source_deviation"] = FR.strip_source_deviation_row(v, f, {k: named[k]["ids"] for k in declared if k in named}, _D2.SourceSurface(sv_all, sf))
        except Exception as exc:                                                         # noqa: BLE001  (a row that cannot be measured fails closed in neck_problems)
            m["strip_source_deviation"] = None
            m["strip_source_deviation_error"] = repr(exc)[:200]
    return m


def neck_problems(m: dict, limits: dict, declared=None, pinned=None, expected_components=1, feature_rows=False, join_offset=False) -> list:
    """The region gate (neck-shoulders by default).  Shared limits come from the frozen table passed in `limits`; every row fails closed on a missing measurement.  `declared` = the ring names the region
    must have exactly, `pinned` = the ones that must equal a neighbour's ring vertex for vertex (checked as identity, never re-judged), `expected_components` = the connected pieces it must have (two limbs: 2)."""
    declared = tuple(declared or m.get("declared_rings") or DECLARED_RINGS)
    pinned = tuple(pinned if pinned is not None else (("input",) if "input" in declared else ()))
    p = []
    a = m.get("source_to_candidate_p90_mm")
    if a is None or a > limits["reverse_p90_skin_mm"]:
        p.append(f"source coverage: source->candidate p90 {a} mm > {limits['reverse_p90_skin_mm']} mm")
    b = m.get("candidate_to_source_p90_mm")
    if b is None or b > limits["reverse_p90_skin_mm"]:
        p.append(f"source coverage: candidate->source p90 {b} mm > {limits['reverse_p90_skin_mm']} mm (geometry the source does not have)")
    need = limits["min_skin_targets"]
    if m.get("source_points_total"):
        need = min(need, int(0.4 * m["source_points_total"]))      # the shared 10,000 is the torso's 0.06 m2; a region smaller than that must measure at least 40 % of its own source points (definition change, lesson on file)
    if (m.get("source_points_measured") or 0) < need:
        p.append(f"source coverage: only {m.get('source_points_measured')!r} source points measured, need >= {need}")
    sil = (m.get("silhouette") or {}).get("p95_mm")
    if sil is None or sil > limits["silhouette_p95_mm"]:
        p.append(f"silhouette/form: front+side silhouette p95 deviation {sil} mm > {limits['silhouette_p95_mm']} mm")
    if m.get("non_manifold_edges") != 0:
        p.append(f"topology: non-manifold edges {m.get('non_manifold_edges')!r}, need 0")
    if m.get("winding_same_direction_edges") != 0:
        p.append(f"topology: {m.get('winding_same_direction_edges')!r} edges wound the same direction")
    if m.get("boundary_edges") is None or m.get("boundary_edges") != m.get("ring_edges_expected"):
        p.append(f"topology: boundary edges {m.get('boundary_edges')!r} != edges of the declared rings {m.get('ring_edges_expected')!r}")
    rings = m.get("rings") or {}
    missing = [k for k in declared if k not in rings]
    if m.get("ring_error"):
        p.append(f"rings: the boundary is not a set of closed rings ({m['ring_error']})")
    elif missing or m.get("rings_unclassified"):
        p.append(f"rings: need exactly {list(declared)}; missing {missing}, unclassified {m.get('rings_unclassified')!r}")
    for k in declared:
        r = rings.get(k)
        if r is None or k in pinned:                          # a pinned ring is the neighbour's (frozen); it is checked as identity below, never re-judged here
            continue
        for x in ring_problems(dict(r, name=k)):
            p.append(x)
        if r["planarity_mm"] > limits["iface_planar_mm"]:
            p.append(f"ring {k}: planarity {r['planarity_mm']:.3f} mm > {limits['iface_planar_mm']} mm")
    if m.get("connected_components") != expected_components:
        p.append(f"stray geometry: connected components {m.get('connected_components')!r}, need exactly {expected_components}")
    lo, hi = m.get("allocation_window") or (None, None)
    t = m.get("triangles")
    if t is None or lo is None or not (lo <= t <= hi):
        p.append(f"triangle allocation: {t!r} outside {(lo, hi)!r}")
    ratio = m.get("edge_ratio_max_ring_faces")
    if ratio is None or ratio > EDGE_RATIO_LIMIT:
        p.append(f"ring-adjacent local edge ratio {ratio!r} > {EDGE_RATIO_LIMIT}")
    if m.get("tiny_faces") != 0:
        p.append(f"tiny faces {m.get('tiny_faces')!r}, need 0 below {TINY_FACE_AREA_M2} m2")
    gz = m.get("grazing")
    if not isinstance(gz, dict) or not all(k in gz for k in declared):
        p.append("grazing: the cut-plane/surface angle of every declared ring was not measured")
    else:
        for k in declared:
            if k in pinned:                                       # a pinned ring's plane is the neighbour's, owned and frozen by it
                continue
            if gz[k]["fraction"] > GRAZING_LIMIT_FRACTION:
                p.append(f"ring {k}: {100 * gz[k]['fraction']:.1f} % of its vertices sit where the cut plane grazes the surface (within {gz[k]['angle_deg']:.0f} deg of the plane normal) > {100 * GRAZING_LIMIT_FRACTION:.0f} %")
    sd = m.get("strip_dihedral")
    if not sd or sd.get("p95_deg") is None:
        p.append("transition strip: dihedral not measured")
    else:
        if sd["p95_deg"] > limits.get("authored_seam_dihedral_p95_deg", 30.0):
            p.append(f"transition strip dihedral p95 {sd['p95_deg']:.1f} > {limits.get('authored_seam_dihedral_p95_deg', 30.0)} deg")
        if sd["max_deg"] > limits.get("authored_seam_dihedral_max_deg", 60.0):
            p.append(f"transition strip dihedral max {sd['max_deg']:.1f} > {limits.get('authored_seam_dihedral_max_deg', 60.0)} deg")
    sym = (m.get("symmetry") or {}).get("p95_mm")
    if sym is None or sym > SYMMETRY_P95_LIMIT_MM:
        p.append(f"symmetry: left/right mirror p95 {sym} mm > {SYMMETRY_P95_LIMIT_MM} mm")
    for k in pinned:
        inp = (m.get("input_rings") or {}).get(k) or (m.get("input_ring_vs_torso") if k == "input" else None)
        if not inp or not inp.get("vertex_count_equal") or inp.get("max_mm", 1e9) > 0.05:
            p.append(f"{k} ring: not the pinned neighbour ring ({inp!r})" if k != "input" else f"input ring: not the torso candidate's ring ({inp!r})")
    if feature_rows:
        from factory.avatar import feature_rows as FR
        p.extend(FR.problems(m.get("groove_deviation"), m.get("surface_roughness"), m.get("strip_source_deviation")))
    if join_offset:
        p.extend(join_offset_problems(m, pinned))
    return p


def web_closure(vertices, faces, *, girdle_z, search_m=0.03, step_m=0.0005, min_points=20) -> dict:
    """R5 detector: how far above the girdle plane the shoulder/arm stubs are still separate from the trunk.  Horizontal cross-sections above `girdle_z` are scanned; the plane height where the number of
    closed loops first falls (a stub merges into the trunk through the armpit web) is the closure height of that side (the side is the sign of the centroid x of the loop that disappeared).  An inward offset of
    the girdle ring must stay below the lowest closure height, or the stub joins the trunk component and is lost."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    cz = v[f][:, :, 2].mean(axis=1)
    fw = f[(cz > girdle_z - 0.05) & (cz < girdle_z + search_m + 0.05)]
    prev = None
    closures = []
    for z in np.arange(girdle_z, girdle_z + search_m + 1e-12, step_m):
        loops = _slice_loops(v, fw, np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 1.0]), min_points=min_points)
        xs = sorted(round(float(c[0]), 4) for _a, c in loops)
        if prev is not None and len(xs) < len(prev[1]):
            gone = [x for x in prev[1] if all(abs(x - y) > 0.02 for y in xs)] or prev[1]
            closures.append({"z_m": float(z), "above_girdle_mm": float((z - girdle_z) * 1000), "loops_before": len(prev[1]), "loops_after": len(xs), "side": "x>0" if np.mean(gone) > 0 else "x<0"})
        prev = (z, xs)
    first = closures[0] if closures else None
    return {"girdle_z_m": float(girdle_z), "closures": closures, "lowest_closure_above_girdle_mm": first["above_girdle_mm"] if first else None,
            "scan_m": float(search_m)}


def _closed_polyline_param(poly, pts):
    """For each point, the arclength parameter (m, along the closed polyline `poly`) of its nearest point, and that nearest point."""
    q = np.asarray(poly, float)
    a, b = q, np.roll(q, -1, axis=0)
    ab = b - a
    seg = np.linalg.norm(ab, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out_s = np.zeros(len(pts))
    for i, p in enumerate(np.asarray(pts, float)):
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(seg ** 2, 1e-24), 0, 1)
        d = np.linalg.norm(a + t[:, None] * ab - p, axis=1)
        j = int(d.argmin())
        out_s[i] = cum[j] + t[j] * seg[j]
    return out_s, cum[-1]


def _polyline_at(poly, s):
    q = np.asarray(poly, float)
    a, b = q, np.roll(q, -1, axis=0)
    seg = np.linalg.norm(b - a, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.mod(s, cum[-1])
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    return a[j] + ((s - cum[j]) / np.maximum(seg[j], 1e-18))[:, None] * (b[j] - a[j])


def ring_excess(ring_points, source_loop_points) -> dict:
    """What the BUILD added to a ring, measured against the source cut at the same arclength positions (rev 1 order R1, lesson 202 applied to the ring rows).  Each ring vertex is matched to the source
    polyline; the reference ring is the source sampled at those very positions.  The zigzag and the turning angle of the reference are the sculpt's own (a groove cut by the plane turns the ring whatever
    the sampling); only the part of the ring's zigzag or turn ABOVE the reference is the build's.  A ring carried exactly from the source has excess 0; a smoothed ring has none; a jittered one has the jitter."""
    p = np.asarray(ring_points, float)
    s, _total = _closed_polyline_param(source_loop_points, p)
    ref = _polyline_at(source_loop_points, s)
    c, n = plane_fit(p)
    amp_p, amp_r = zigzag_amplitudes(p, c, n), zigzag_amplitudes(ref, c, n)
    turn_p, turn_r = ring_turning_angles(p), ring_turning_angles(ref)
    ez, et = np.maximum(amp_p - amp_r, 0.0), np.maximum(turn_p - turn_r, 0.0)
    return {"zigzag_excess_mm": float(ez.max() * 1000), "turn_excess_deg": float(et.max()), "zigzag_ring_mm": float(amp_p.max() * 1000), "zigzag_source_mm": float(amp_r.max() * 1000),
            "turn_ring_deg": float(turn_p.max()), "turn_source_deg": float(turn_r.max()), "worst_vertex_zigzag": int(ez.argmax()), "worst_vertex_turn": int(et.argmax()),
            "vertices_over_turn_limit_in_source": int((turn_r > CORNER_LIMIT_DEG / 2).sum())}


# ---------------------------------------------------------------------------------------------------------------------------------------------- Part D D2: the join's first-row offset
JOIN_OFFSET_RATIO_LIMIT = 1.1


def first_row_offset(vertices, faces, ring_ids) -> dict:
    """How far the first interior row sits from a ring, on the side `faces` describes: the median over the ring's vertices of the distance to the nearest vertex of the first row (the graph neighbours of
    the ring that are not on it), and the first row's vertex count.  Two regions sharing a ring each measure their own side; a weld whose sides disagree is a step."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ring = np.asarray([int(x) for x in ring_ids], np.int64)
    on = np.isin(f, ring).any(axis=1)
    first = np.setdiff1d(np.unique(f[on].ravel()), ring)
    if not len(first):
        return {"offset_m": None, "count": 0}
    d = cKDTree(v[first]).query(v[ring])[0]
    return {"offset_m": float(np.median(d)), "count": int(len(first))}


def join_offset_problems(m, pinned) -> list:
    p = []
    for k in pinned:
        j = (m.get("join_offset") or {}).get(k)
        if not j or j.get("ratio") is None:
            p.append(f"join_offset_ratio {k}: not measured (the pin carries no neighbour first-row offset, or the ring has no first row)")
        elif j["ratio"] > JOIN_OFFSET_RATIO_LIMIT:
            p.append(f"join_offset_ratio {k}: {j['ratio']:.2f} > {JOIN_OFFSET_RATIO_LIMIT} (region first row {j['region_m'] * 1000:.2f} mm, neighbour {j['neighbour_m'] * 1000:.2f} mm)")
    return p


def join_offset_ratio(a_m, b_m):
    """max/min of the two sides' first-row offsets (1.0 = the same); None when either side could not be measured."""
    if not a_m or not b_m or a_m <= 0 or b_m <= 0:
        return None
    return float(max(a_m, b_m) / min(a_m, b_m))
