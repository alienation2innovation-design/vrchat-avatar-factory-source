"""Surface-only arm landmarks: shoulder, elbow, wrist, from the mesh alone (pure numpy).

WHY THIS MODULE EXISTS. The elbow was placed from a chord, from a fit to
ring centroids (`bonemesh.centreline_elbow`, measured +-50-100 mm on this
mesh) and from the girth "waist" of a band whose midpoint was taken for its
minimum. Every one of those either shares an input with the bones under
suspicion or hides its own validity. Gary's eyes said the arm was wrong; this
module measures the SURFACE with no weights and no bone in the MEASUREMENT.
Bones enter in two places only, both labelled: as a SEED for where to look
(`isolate_arm`), and as the ruler the result is compared with
(`polyline_coordinate`).

RULES THIS MODULE HOLDS ITSELF TO, each learned once:

  * A CUE RETURNS `None` WHEN IT CANNOT KNOW. A straight tube has no elbow
    corner and no waist: `corner_two_line` and `waist_minimum` say
    UNDEFINED with a reason, never a number. `Cue.value is None` is the
    only way a cue says "no".
  * THE MINIMUM ITSELF, NOT THE MIDDLE OF A BAND. `waist_minimum` reports
    the station of the smallest valid girth, the band over which the girth
    stays within `band_fraction` of the waist depth, and whether the band is
    ASYMMETRIC about the minimum. The midpoint is never a landmark.
  * NO SILENT AVERAGING OF DISAGREEING CUES. `compare_cues` reports which
    cues lie within a stated tolerance of one another and which do not; it
    returns the groups, never a mean.
  * A GARMENT MAY NOT CREATE THE FEATURE. `Station.excluded` marks stations
    inside a caller-named exclusion (a cuff rim band); cues skip them and
    count what they skipped.
  * A RING IS A SECTION ONLY WHEN IT IS ONE. Rings come from
    `sections.plane_cut` on the arm sub-mesh and are judged by
    `sections.select_section`; an invalid station is kept and marked, never
    dropped silently and never measured through.

Units: whatever the mesh is in (the callers use millimetres).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .frames import SegmentFrame
from .sections import (VALID, MIN_CROSSINGS, StationSection, measure_ring,
                       plane_cut, select_section)

UNDEFINED = "UNDEFINED"
MEASURED = "MEASURED"


class LandmarkError(ValueError):
    """Inputs that cannot be measured at all."""


# --------------------------------------------------------------------------
# small vector helpers
# --------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise LandmarkError("zero-length vector")
    return v / n


def _basis_perp(axis, hint):
    """Orthonormal (flexion, depth) perpendicular to `axis`; `flexion` is
    `hint` with its axial part removed (any hint not parallel to the axis)."""
    axis = _unit(axis)
    h = np.asarray(hint, dtype=np.float64)
    f = h - axis * float(h @ axis)
    if np.linalg.norm(f) < 1e-9:
        alt = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        f = alt - axis * float(alt @ axis)
    f = _unit(f)
    return f, np.cross(axis, f)


# --------------------------------------------------------------------------
# polyline coordinate: ONE arc-length coordinate for the whole arm
# --------------------------------------------------------------------------

def polyline_coordinate(points, polyline):
    """Project points on a polyline (k, 3); return (s, perp_distance).

    `s` is arc length from polyline[0], measured along the polyline; a point
    projects to the nearest segment (closest-point, clamped). Used as THE
    common ruler: polyline = shoulder joint -> elbow joint -> wrist joint,
    so a bone station and a surface station are the same kind of number.
    Points beyond either end clamp to that end (s = 0 or total length):
    callers that need the overshoot use `polyline_overshoot`.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pl = np.asarray(polyline, dtype=np.float64)
    seg = np.diff(pl, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    best_d = np.full(len(P), np.inf)
    best_s = np.zeros(len(P))
    for k in range(len(seg)):
        d = seg[k]
        t = np.clip(((P - pl[k]) @ d) / (d @ d), 0.0, 1.0)
        q = pl[k] + np.outer(t, d)
        dist = np.linalg.norm(P - q, axis=1)
        better = dist < best_d
        best_d = np.where(better, dist, best_d)
        best_s = np.where(better, cum[k] + t * seglen[k], best_s)
    return best_s, best_d


def polyline_overshoot(points, polyline):
    """Signed axial coordinate along the polyline's FIRST and LAST segment
    lines: s for interior points, negative before the start, beyond the end
    total + overshoot. Exact ruler for points that clamp in `polyline_coordinate`."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pl = np.asarray(polyline, dtype=np.float64)
    s, _ = polyline_coordinate(P, pl)
    total = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
    d0 = _unit(pl[1] - pl[0])
    d1 = _unit(pl[-1] - pl[-2])
    s = s.copy()
    before = s <= 1e-9
    after = s >= total - 1e-9
    s[before] = ((P[before] - pl[0]) @ d0)
    s[after] = total + ((P[after] - pl[-1]) @ d1)
    return s


# --------------------------------------------------------------------------
# arm isolation on the mesh graph, no weights
# --------------------------------------------------------------------------

def _csr(faces, n):
    f = np.asarray(faces, dtype=np.int64)
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, a + 1, 1)
    indptr = np.cumsum(indptr)
    return indptr, b


def grow_region(faces, n_vertices, seeds, allowed):
    """Vertices reachable from `seeds` along mesh edges through `allowed`.

    Breadth-first over the CSR adjacency, vectorised per frontier. A seed
    outside `allowed` is refused (LandmarkError): a seed that is not in the
    region it is meant to grow says the region or the seed is wrong.
    """
    allowed = np.asarray(allowed, dtype=bool)
    seeds = np.atleast_1d(np.asarray(seeds, dtype=np.int64))
    if not allowed[seeds].all():
        raise LandmarkError("a seed vertex lies outside the allowed region")
    indptr, nbr = _csr(faces, n_vertices)
    seen = np.zeros(n_vertices, dtype=bool)
    seen[seeds] = True
    frontier = seeds
    while frontier.size:
        starts, ends = indptr[frontier], indptr[frontier + 1]
        counts = ends - starts
        if counts.sum() == 0:
            break
        idx = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) \
            + np.arange(counts.sum())
        cand = np.unique(nbr[idx])
        cand = cand[allowed[cand] & ~seen[cand]]
        seen[cand] = True
        frontier = cand
    return seen


@dataclass
class ArmIsolation:
    mask: np.ndarray                 # vertex mask of the isolated arm
    seed_vertex: int
    seed_how: str
    tube_radius: float
    polyline: np.ndarray             # the SEED polyline (bones may seed)
    proximal_cut_s: float | None     # arm cut at this polyline coordinate
    distal_end_s: float | None
    vertex_count: int = 0
    notes: dict = field(default_factory=dict)


def isolate_arm(vertices, faces, polyline, tube_radius, seed_fraction=0.45,
                proximal_cut_s=None, distal_end_s=None, cut_plane=None):
    """Grow the arm on the mesh graph from a seed, inside a tube.

    `polyline` (k, 3) is the seed axis (bones MAY seed it: it is only a
    search region, not a measurement). The seed is the surface vertex
    nearest the polyline point at `seed_fraction` of its length; the region
    is every vertex within `tube_radius` of the polyline whose polyline
    coordinate lies in [proximal_cut_s, distal_end_s], connected to the seed
    by mesh edges. Connected growth is what keeps a torso vertex that merely
    lies inside the tube out of the arm.
    """
    V = np.asarray(vertices, dtype=np.float64)
    pl = np.asarray(polyline, dtype=np.float64)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pl, axis=0), axis=1) > 1e-6])
    pl = pl[keep]          # a repeated point is a zero-length segment: drop it
    total = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
    s, d = polyline_coordinate(V, pl)
    s_ov = polyline_overshoot(V, pl)
    allowed = d <= tube_radius
    if proximal_cut_s is not None:
        allowed &= s_ov >= proximal_cut_s
    if distal_end_s is not None:
        allowed &= s_ov <= distal_end_s
    if cut_plane is not None:            # e.g. the axilla plane: keep the distal side
        cp, cn = np.asarray(cut_plane[0], float), _unit(cut_plane[1])
        allowed &= (V - cp) @ cn >= 0.0
    s_seed = seed_fraction * total
    seg = np.diff(pl, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
    k = int(np.clip(np.searchsorted(cum, s_seed) - 1, 0, len(seg) - 1))
    p_seed = pl[k] + seg[k] * ((s_seed - cum[k]) / (cum[k + 1] - cum[k]))
    cand = np.flatnonzero(allowed)
    if cand.size == 0:
        raise LandmarkError("no vertex lies inside the tube")
    dd = np.linalg.norm(V[cand] - p_seed, axis=1)
    seed = int(cand[int(np.argmin(dd))])
    mask = grow_region(faces, len(V), [seed], allowed)
    return ArmIsolation(mask, seed,
                        f"surface vertex nearest polyline point at {seed_fraction:.2f} of its length "
                        f"(distance {float(dd.min()):.2f})",
                        float(tube_radius), pl, proximal_cut_s, distal_end_s,
                        int(mask.sum()))


def submesh_faces(faces, vertex_mask):
    """Triangles whose three vertices are all in the mask (indices unchanged)."""
    f = np.asarray(faces)
    return f[vertex_mask[f].all(axis=1)]


# --------------------------------------------------------------------------
# stations: true plane-cut rings perpendicular to the arm's OWN axis
# --------------------------------------------------------------------------

def _ring_polygon_centroid(ring3, e1, e2):
    """Area centroid of a closed ring in the plane spanned by e1, e2 (3D result)."""
    xy = np.stack([(ring3 - ring3[0]) @ e1, (ring3 - ring3[0]) @ e2], axis=1)
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = 0.5 * cr.sum()
    if abs(a) < 1e-12:
        return ring3.mean(axis=0)
    cx = ((x + x1) * cr).sum() / (6 * a)
    cy = ((y + y1) * cr).sum() / (6 * a)
    return ring3[0] + cx * e1 + cy * e2


def _cut_at(vertices, faces, point, axis, hint):
    """Cut at `point` with normal `axis`; returns (StationSection, frame,
    enclosing_ring_or_None). The station's axis point is `point`."""
    from .sections import _point_in_polygon
    f, d = _basis_perp(axis, hint)
    frame = SegmentFrame("arm", "", np.asarray(point, float), _unit(axis), f, d,
                         1.0, "landmarks_hint")
    rings, opens, coplanar = plane_cut(vertices, faces, point, frame.axis)
    sec = select_section(rings, opens, frame, point, 0.0, MIN_CROSSINGS, coplanar)
    enclosing = None
    for r in rings:
        if len(r) >= 3:
            xy = np.stack([(r - point) @ f, (r - point) @ d], axis=1)
            if _point_in_polygon(xy, 0.0, 0.0):
                enclosing = r
                break
    return sec, frame, enclosing


@dataclass
class Station:
    index: int
    centre: np.ndarray              # ring area-centroid (3D), the station's own axis point
    tangent: np.ndarray             # local axis of the arm at this station
    arc: float                      # arc length along the surface centreline
    s_ref: float                    # the same point on the common ruler (polyline coordinate)
    valid: bool
    reasons: tuple
    ring: np.ndarray | None         # the enclosing ring (3D), when valid
    perimeter: float = float("nan")
    area: float = float("nan")
    eq_radius: float = float("nan")
    excluded: str = ""              # non-empty: a named exclusion (e.g. "cuff-rim-band")


def _smooth_curve(P, sigma_stations):
    """Gaussian smoothing of a (n,3) curve with edge renormalisation."""
    n = len(P)
    if sigma_stations <= 0 or n < 3:
        return P.copy()
    half = int(math.ceil(3 * sigma_stations))
    k = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (k / sigma_stations) ** 2)
    out = np.empty_like(P)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        ww = w[(lo - i + half):(hi - i + half)]
        out[i] = (P[lo:hi] * ww[:, None]).sum(axis=0) / ww.sum()
    return out


def census_along_arm(vertices, faces, mask, polyline, s_lo, s_hi, step=3.0,
                     hint=(0.0, 1.0, 0.0), passes=2, smooth_mm=16.0):
    """Stations from s_lo to s_hi (polyline coordinate of the seed point),
    spaced ~`step` along the surface's OWN centreline.

    Pass 0 seeds each station on the polyline with the polyline's smoothed
    direction; each further pass re-centres every station on its ring's AREA
    centroid, smooths the centre curve (`smooth_mm`), takes its tangent, and
    re-cuts perpendicular to THAT tangent. The axis is therefore the arm's
    own, and only its starting guess is the bones'.
    """
    V = np.asarray(vertices, float)
    F = submesh_faces(faces, mask)
    pl = np.asarray(polyline, float)
    n = int(round((s_hi - s_lo) / step)) + 1
    ss = np.linspace(s_lo, s_hi, n)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])

    def poly_pt(s):
        k = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(pl) - 2))
        d = pl[k + 1] - pl[k]
        return pl[k] + d * ((s - cum[k]) / (cum[k + 1] - cum[k]))

    pts = np.array([poly_pt(s) for s in ss])
    tang = np.gradient(_smooth_curve(pts, smooth_mm / step), axis=0)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    return census_from_points(V, F, pl, pts, tang, hint=hint, passes=passes,
                              smooth_mm=smooth_mm, step=step, _faces_are_sub=True)


def census_from_points(vertices, faces, polyline, pts, tang, *, mask=None, hint=(0.0, 1.0, 0.0),
                       passes=2, smooth_mm=16.0, step=3.0, _faces_are_sub=False):
    """The census core: stations start at `pts` with normals `tang` and are
    re-centred `passes` times on their own ring's area centroid (see
    `census_along_arm`). `polyline` is used only to give each station a
    coordinate on the common ruler."""
    V = np.asarray(vertices, float)
    pl = np.asarray(polyline, float)
    F = faces if _faces_are_sub else submesh_faces(faces, mask)
    pts = np.array(pts, float)
    tang = np.array(tang, float)
    n = len(pts)
    hint = np.asarray(hint, float)
    idx = np.arange(n)
    for _ in range(passes):
        centres = np.empty_like(pts)
        okc = np.zeros(n, dtype=bool)
        for i in range(n):
            sec, frame, enc = _cut_at(V, F, pts[i], tang[i], hint)
            if enc is not None and sec.validity.ok:
                centres[i] = _ring_polygon_centroid(enc, frame.flexion, frame.depth)
                okc[i] = True
            else:
                centres[i] = pts[i]
        if okc.sum() < 3:
            raise LandmarkError("fewer than 3 valid stations while finding the arm's axis")
        # an invalid station keeps its start point (no constant back-fill, which
        # would stack every failed station on the first good one)
        cs = _smooth_curve(centres, smooth_mm / step)
        tang = np.gradient(cs, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None]
        pts = centres
    seglen = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seglen)])
    s_ref = polyline_overshoot(pts, pl)
    stations = []
    for i in range(n):
        sec, frame, enc = _cut_at(V, F, pts[i], tang[i], hint)
        m = sec.measure
        ok = bool(sec.validity.ok) and enc is not None
        stations.append(Station(
            index=i, centre=pts[i].copy(), tangent=tang[i].copy(), arc=float(arc[i]),
            s_ref=float(s_ref[i]), valid=ok, reasons=tuple(sec.validity.reasons),
            ring=enc if ok else None,
            perimeter=float(m.perimeter) if (m and ok) else float("nan"),
            area=float(m.area) if (m and ok) else float("nan"),
            eq_radius=float(m.eq_radius) if (m and ok) else float("nan")))
    return stations


# --------------------------------------------------------------------------
# welding, hulls, the axilla
# --------------------------------------------------------------------------

def weld_by_position(vertices, faces, tol=1e-9, scale=1.0):
    """Merge vertices that coincide (UV-seam / split-normal duplicates).

    A mesh exported with split vertices is many OPEN shells to `plane_cut`
    (OPEN_CHAIN everywhere): the Meshy source, 1,018,750 vertices, welds to
    979,737 and then has 0 boundary and 0 non-manifold edges. Positions are
    keyed at `tol` (in the mesh's own units); returns (V', F', old_to_new).
    Degenerate faces created by the weld are dropped.
    """
    V = np.asarray(vertices, dtype=np.float64)
    q = np.round(V / max(tol * scale, 1e-12)).astype(np.int64)
    uniq, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    Vn = V[first]
    Fn = inv[np.asarray(faces)]
    ok = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])
    return Vn, Fn[ok], inv


def convex_hull_2d(xy):
    """Indices-free convex hull (monotone chain), counter-clockwise (m, 2)."""
    pts = sorted(map(tuple, np.asarray(xy, float)))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def ring_concavity(xy):
    """(perimeter / hull perimeter, index of the ring point deepest inside its
    hull, that depth, per-point depth array). 1.0 = convex; a crotch between two
    bodies raises it. Depth is the distance INSIDE the hull edge line (>= 0)."""
    xy = np.asarray(xy, float)
    h = convex_hull_2d(xy)
    hp = float(np.linalg.norm(np.diff(np.vstack([h, h[:1]]), axis=0), axis=1).sum())
    per = float(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1).sum())
    depth = np.full(len(xy), np.inf)
    a, b = h, np.roll(h, -1, axis=0)
    e = b - a
    el = np.linalg.norm(e, axis=1)
    for k in range(len(h)):
        if el[k] < 1e-12:
            continue
        n = np.array([-e[k, 1], e[k, 0]]) / el[k]     # inward for a CCW hull
        depth = np.minimum(depth, (xy - a[k]) @ n)
    i = int(np.argmax(depth))
    return per / hp, i, float(depth[i]), depth


@dataclass
class Axilla:
    status: str
    apex: np.ndarray | None = None      # 3D point of the deepest crotch at the first merged station
    last_separate_k: float | None = None
    first_merged_k: float | None = None
    baseline_ratio: float | None = None
    ratios: list = field(default_factory=list)
    reason: str = ""
    plane_point: np.ndarray | None = None
    plane_normal: np.ndarray | None = None   # unit, pointing DISTAL along the arm


def find_axilla(vertices, faces, start_centre, axis_distal, *, down=(0.0, 0.0, -1.0),
                k_max=110.0, step=2.0, jump_mm=4.0, baseline_n=5, max_angle_deg=60.0):
    """Walk PROXIMALLY from a station where the arm is a free tube and find where
    the UNDERSIDE of its section first acquires a crotch with the torso.

    At each plane (normal = the arm's distal axis, through the extrapolated axis
    point) the enclosing ring's hull-concavity depth is taken over the ring
    points whose outward direction lies within `max_angle_deg` of `down`
    (gravity, the underside of an arm hanging from the shoulder). A free limb has
    ~0 there; the station where that depth first exceeds the mean of the first
    `baseline_n` stations by `jump_mm` is the FIRST MERGED station, the previous
    the LAST SEPARATE. The apex is the underside ring point deepest inside its
    hull at the first merged station. The top of the shoulder (deltoid to
    trapezius) also forms a crotch; it is deliberately not the axilla.
    Independent of bones and weights; the starting centre and axis come from
    the surface census.

    DIAGNOSTIC ONLY. On the Lord Z arm this sweep is triggered by a garment band
    lip (a 6-14 mm underside concavity ~60-110 mm short of the real notch), so its
    apex is NOT the axilla there; `silhouette_gap_apex` is the axilla cue and this
    is kept as a second reading whose disagreement is reported, not averaged.
    """
    from .sections import _point_in_polygon
    V = np.asarray(vertices, float)
    ax = _unit(axis_distal)
    c0 = np.asarray(start_centre, float)
    dn = np.asarray(down, float)
    f, d = _basis_perp(ax, (0.0, 1.0, 0.0))
    dn_xy = np.array([dn @ f, dn @ d])
    dn_xy = dn_xy / np.linalg.norm(dn_xy)
    rows = []
    for k in np.arange(0.0, k_max + 1e-9, step):
        p = c0 - ax * k
        rings, _opens, _cop = plane_cut(V, faces, p, ax)
        enc = None
        for r in rings:
            if len(r) >= 3:
                xy = np.stack([(r - p) @ f, (r - p) @ d], axis=1)
                if _point_in_polygon(xy, 0.0, 0.0):
                    enc = (r, xy)
                    break
        if enc is None:
            rows.append((float(k), None, None))
            continue
        _ratio, _i, _depth, depth_arr = ring_concavity(enc[1])
        out_dir = enc[1] / np.maximum(np.linalg.norm(enc[1], axis=1), 1e-9)[:, None]
        under = (out_dir @ dn_xy) >= math.cos(math.radians(max_angle_deg))
        j = int(np.argmax(np.where(under, depth_arr, -np.inf)))
        rows.append((float(k), float(depth_arr[j]), enc[0][j]))
    good = [r for r in rows if r[1] is not None]
    ratios = [(r[0], r[1]) for r in rows]
    if len(good) < baseline_n + 3:
        return Axilla("UNDEFINED", reason="too few closed rings to establish a baseline", ratios=ratios)
    base = float(np.mean([r[1] for r in good[:baseline_n]]))
    first = next((j for j, r in enumerate(good) if r[1] > base + jump_mm), None)
    if first is None or first == 0:
        return Axilla("UNDEFINED", baseline_ratio=base, ratios=ratios,
                      reason="the underside never acquires a crotch within k_max"
                      if first is None else "already merged at the start station")
    apex = np.asarray(good[first][2], float)
    return Axilla("MEASURED", apex, good[first - 1][0], good[first][0], base, ratios, "",
                  plane_point=apex, plane_normal=ax)


# --------------------------------------------------------------------------
# bend plane, silhouettes, breadth: all from the surface's own stations
# --------------------------------------------------------------------------

@dataclass
class BendPlane:
    status: str
    chord: np.ndarray | None = None      # unit, distal along the fitted arm line
    in_plane: np.ndarray | None = None   # unit, perpendicular to chord, in the bend plane
    normal: np.ndarray | None = None     # unit = the hinge direction (cross-plane axis)
    origin: np.ndarray | None = None
    bend_deg: float | None = None        # angle between the two half-fits
    max_deviation: float | None = None   # max distance of the centres from their best line
    planarity: float | None = None       # 2nd / 3rd singular value of the centre scatter
    reason: str = ""


def bend_plane(centres, min_deviation=3.0, min_planarity=2.0):
    """Plane of the arm's own centreline, fitted from the surface.

    PCA of the station centres: chord = 1st axis; the in-plane direction is the
    2nd axis (the direction the centres deviate from a straight line), the normal
    the 3rd. When the centres deviate from their best straight line by less than
    `min_deviation` (a straight tube), the plane is UNDEFINED: the 2nd axis is
    then noise, and a normal drawn from noise is not a hinge.
    """
    C = np.asarray(centres, float)
    o = C.mean(axis=0)
    _, sv, vt = np.linalg.svd(C - o, full_matrices=False)
    chord = vt[0] if (C[-1] - C[0]) @ vt[0] >= 0 else -vt[0]
    dev = np.linalg.norm((C - o) - np.outer((C - o) @ vt[0], vt[0]), axis=1)
    if float(dev.max()) < min_deviation:
        return BendPlane("UNDEFINED", chord=chord, origin=o, max_deviation=float(dev.max()),
                         reason=f"centreline deviates {dev.max():.2f} < {min_deviation} from a straight line")
    planarity = float(sv[1] / max(sv[2], 1e-12))
    if planarity < min_planarity:
        return BendPlane("UNDEFINED", chord=chord, origin=o, max_deviation=float(dev.max()),
                         planarity=planarity,
                         reason=f"centre scatter is not planar enough to name a bend plane "
                                f"(2nd/3rd singular value {planarity:.2f} < {min_planarity})")
    in_plane = vt[1]
    normal = np.cross(chord, in_plane)
    n = len(C) // 3
    d1 = _fit_dir(C[:n])
    d2 = _fit_dir(C[-n:])
    bend = math.degrees(math.acos(float(np.clip(d1 @ d2, -1, 1))))
    return BendPlane("MEASURED", chord, in_plane, _unit(normal), o, bend, float(dev.max()), planarity)


def _fit_dir(X):
    c = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - c)
    d = vt[0]
    return d if (X[-1] - X[0]) @ d >= 0 else -d


def silhouette_curves(rings, plane: BendPlane, bin_mm=3.0):
    """Outer/inner silhouette of ring points projected into the bend plane.

    u = along the fitted chord, v = along the in-plane direction; per u-bin the
    max and min v over all ring points. Returns (u, v_max, v_min) for bins that
    hold points from a ring on BOTH sides (a one-sided bin is skipped).
    """
    if plane.chord is None or plane.in_plane is None:
        raise LandmarkError("silhouettes need a measured bend plane")
    pts = np.vstack([r for r in rings if r is not None])
    u = (pts - plane.origin) @ plane.chord
    v = (pts - plane.origin) @ plane.in_plane
    edges = np.arange(u.min(), u.max() + bin_mm, bin_mm)
    idx = np.digitize(u, edges) - 1
    uu, vmx, vmn = [], [], []
    for b in range(1, len(edges) - 2):        # the first and last bins hold end-of-run rings only
        m = idx == b
        if m.sum() >= 4:
            uu.append(u[m].mean()); vmx.append(v[m].max()); vmn.append(v[m].min())
    return np.array(uu), np.array(vmx), np.array(vmn)


def breadth_along(stations, direction):
    """Per-station extent of the ring along `direction` (made perpendicular to
    that station's tangent). NaN where the station is invalid."""
    d = _unit(direction)
    out = np.full(len(stations), np.nan)
    for i, s in enumerate(stations):
        if not s.valid or s.ring is None:
            continue
        dd = d - s.tangent * float(d @ s.tangent)
        nn = np.linalg.norm(dd)
        if nn < 0.3:
            continue
        dd = dd / nn
        p = (s.ring - s.centre) @ dd
        out[i] = float(p.max() - p.min())
    return out


def sphere_fit(points):
    """Algebraic least-squares sphere: (centre, radius, rms residual)."""
    P = np.asarray(points, float)
    A = np.hstack([2 * P, np.ones((len(P), 1))])
    b = (P ** 2).sum(axis=1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = math.sqrt(max(x[3] + c @ c, 0.0))
    res = np.linalg.norm(P - c, axis=1) - r
    return c, float(r), float(np.sqrt((res ** 2).mean()))


def outer_envelope_stations(vertices, faces, stations, hint=(0.0, 1.0, 0.0)):
    """Re-cut `stations` (same centres and tangents) through a mesh that has
    NESTED shells (a garment over the skin) and keep the OUTERMOST ring around
    the station centre: the visible outline, not a sum and not a nested pair.

    A station is valid when at least one ring encloses the centre and every
    ring that encloses it is closed. `Station.reasons` records
    `NESTED_SHELLS:<n>` (informational) when more than one ring encloses.
    """
    from .sections import _point_in_polygon
    out = []
    V = np.asarray(vertices, float)
    for s in stations:
        f, d = _basis_perp(s.tangent, hint)
        rings, opens, _cop = plane_cut(V, faces, s.centre, s.tangent)
        enc = []
        for r in rings:
            if len(r) >= 3:
                xy = np.stack([(r - s.centre) @ f, (r - s.centre) @ d], axis=1)
                if _point_in_polygon(xy, 0.0, 0.0):
                    x, y = xy[:, 0], xy[:, 1]
                    area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
                    enc.append((area, r, xy))
        if not enc:
            out.append(Station(s.index, s.centre, s.tangent, s.arc, s.s_ref, False,
                               ("NO_ENCLOSING_RING",), None))
            continue
        enc.sort(key=lambda e: -e[0])
        area, r, xy = enc[0]
        per = float(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1).sum())
        reasons = (f"NESTED_SHELLS:{len(enc)}",) if len(enc) > 1 else ()
        out.append(Station(s.index, s.centre, s.tangent, s.arc, s.s_ref, len(r) >= MIN_CROSSINGS,
                           reasons, r, per, area, math.sqrt(area / math.pi)))
    return out


# --------------------------------------------------------------------------
# axilla from the FRONT SILHOUETTE GAP (independent of ring sweeps)
# --------------------------------------------------------------------------

def silhouette_gap_apex(vertices, seed_xz, *, slab_axis=1, slab_centre=0.0, slab_half=60.0,
                        cell=3.0, dilate=1, x_range=None, z_range=None):
    """Top of the empty region under an arm, seen along `slab_axis`.

    Vertices inside the slab `|v[slab_axis] - slab_centre| <= slab_half` are
    projected on the (x, z) plane and marked in a `cell` grid (mesh spacing must
    be well below `cell`; `dilate` closes single-cell holes). The empty cells
    connected to `seed_xz` (a point known to be in the gap between the arm and
    the torso, e.g. below the elbow) form the gap; its HIGHEST cell (largest z)
    is the axilla apex in that view. Returns (apex_xz, gap_cells, ok, reason);
    `ok` False when the flood escapes the analysis window on the side that
    closes the gap (the gap is open to the top: no apex).
    """
    V = np.asarray(vertices, float)
    m = np.abs(V[:, slab_axis] - slab_centre) <= slab_half
    P = V[m][:, [0, 2]]
    x0, z0 = P.min(axis=0) - 2 * cell
    if x_range is not None:
        x0 = x_range[0]
    if z_range is not None:
        z0 = z_range[0]
    nx = int(((x_range[1] if x_range else P[:, 0].max()) - x0) / cell) + 3
    nz = int(((z_range[1] if z_range else P[:, 1].max()) - z0) / cell) + 3
    occ = np.zeros((nx, nz), bool)
    ix = ((P[:, 0] - x0) / cell).astype(int)
    iz = ((P[:, 1] - z0) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    occ[ix[ok], iz[ok]] = True
    for _ in range(dilate):
        o = occ.copy()
        o[1:, :] |= occ[:-1, :]; o[:-1, :] |= occ[1:, :]
        o[:, 1:] |= occ[:, :-1]; o[:, :-1] |= occ[:, 1:]
        occ = o
    sx = int((seed_xz[0] - x0) / cell)
    sz = int((seed_xz[1] - z0) / cell)
    if occ[sx, sz]:
        return None, 0, False, "the seed cell is occupied"
    seen = np.zeros_like(occ)
    stack = [(sx, sz)]
    seen[sx, sz] = True
    while stack:
        i, j = stack.pop()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < nx and 0 <= b < nz and not seen[a, b] and not occ[a, b]:
                seen[a, b] = True
                stack.append((a, b))
    cells = np.argwhere(seen)
    top = cells[np.argmax(cells[:, 1])]
    escaped = bool(seen[:, nz - 1].any())
    apex = (x0 + (top[0] + 0.5) * cell, z0 + (top[1] + 0.5) * cell)
    return apex, int(len(cells)), (not escaped), ("" if not escaped else
                                                  "the gap is open to the top of the window")
